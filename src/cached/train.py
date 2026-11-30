"""Training and evaluation for the CachED reproduction and its three upgrades.

Systems (all share the backbone, data, seed, optimizer, schedule and step budget):
  trunc      BART-base on the first 1024 tokens only (the paper's SFT baseline)
  cached     CachED: non-overlapping 1024-token chunks, gradient-cached, whole document
  naive      the same chunked-encoder model trained with one full forward/backward (no caching).
             Mathematically identical to `cached`; it exists to measure the memory/time the cache saves,
             and it runs out of memory on long inputs, which is the result.
  overlap    U1: cached with stride < window
  fusion     U2: cached plus a learned layer over mean-pooled chunk vectors
  cached_mn  CachED on Multi-News with fixed windows: the baseline U3 must be compared against, since
             comparing a Multi-News system with a GovReport one would compare different test sets
  docid      U3: cached with article-aligned chunk boundaries and document-id embeddings (Multi-News)

Checkpoints and metrics are written per system so a run can resume after interruption.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

from .chunking import plan_chunks
from .data import Example, article_boundaries
from .model import ChunkedEncoderDecoder, CrossChunkFusion

SYSTEMS = ["trunc", "cached", "naive", "overlap", "fusion", "cached_mn", "docid"]

# Which dataset each system trains and is evaluated on. Systems on different datasets must never be
# compared to each other: their test sets and reference summaries differ.
SYSTEM_DATASET = {"trunc": "main", "cached": "main", "naive": "main", "overlap": "main", "fusion": "main",
                  "cached_mn": "multinews", "docid": "multinews"}


@dataclass
class TrainConfig:
    system: str = "cached"
    model_name: str = "facebook/bart-base"
    window: int = 1024
    stride: int | None = None          # U1 sets this below window - 2
    fusion_layers: int = 1
    fusion_heads: int = 8
    max_doc_ids: int = 16              # U3
    lr: float = 1e-5
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    warmup_steps: int = 100
    grad_accum: int = 2                # the paper's effective batch size of 2
    max_steps: int = 500
    max_grad_norm: float = 1.0
    seed: int = 13
    max_input_tokens: int | None = 8192
    label_smoothing: float = 0.0
    device: str = "cuda"


def build_system(cfg: TrainConfig):
    """Return (wrapper, uses_cache). `trunc` is the plain HF model with a 1024-token cap."""
    from transformers import AutoModelForSeq2SeqLM
    torch.manual_seed(cfg.seed)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)
    if cfg.system == "trunc":
        return model, False
    stride = cfg.stride if cfg.system == "overlap" else None
    fusion = None
    if cfg.system == "fusion":
        fusion = CrossChunkFusion(model.config.d_model, n_layers=cfg.fusion_layers, n_heads=cfg.fusion_heads)
    n_doc_ids = cfg.max_doc_ids if cfg.system == "docid" else 0
    wrapper = ChunkedEncoderDecoder(model, window=cfg.window, stride=stride, fusion=fusion, n_doc_ids=n_doc_ids)
    return wrapper, cfg.system != "naive"


def _doc_ids_for(cfg: TrainConfig, ex: Example) -> list[int] | None:
    if cfg.system != "docid" or ex.doc_ids is None:
        return None
    return [min(int(d), cfg.max_doc_ids - 1) for d in ex.doc_ids]


def aligned_plan(cfg: TrainConfig, ex: Example):
    """U3: chunk boundaries that never straddle two source articles.

    Each article is chunked independently, so a chunk holds text from one article only. Returned as a
    flat chunk list over the concatenated document, which the model consumes unchanged.
    """
    bounds = article_boundaries(ex.doc_ids) + [len(ex.input_ids)]
    chunks, out_cursor = [], 0
    for a in range(len(bounds) - 1):
        lo, hi = bounds[a], bounds[a + 1]
        if hi <= lo:
            continue
        sub = plan_chunks(hi - lo, cfg.window, cfg.stride, n_special=2)
        for c in sub:
            from .chunking import Chunk
            n_keep = c.n_keep
            chunks.append(Chunk(index=len(chunks), start=lo + c.start, end=lo + c.end,
                                keep_start=c.keep_start, keep_end=c.keep_end,
                                out_start=out_cursor, out_end=out_cursor + n_keep,
                                doc_id=min(a, cfg.max_doc_ids - 1)))
            out_cursor += n_keep
    return chunks


def train(cfg: TrainConfig, train_examples: list[Example], out_dir: Path,
          log_every: int = 25) -> dict:
    """Train one system for `cfg.max_steps` optimizer steps. Returns a metrics dict; writes it to out_dir."""
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    model, use_cache = build_system(cfg)
    model.to(device).train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))

    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(train_examples))
    losses, step_times, peak_mems = [], [], []
    history = []
    cursor = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pbar = tqdm(range(cfg.max_steps), desc=f"train {cfg.system}", mininterval=30)
    for step in pbar:
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            if cursor >= len(order):
                order = rng.permutation(len(train_examples))
                cursor = 0
            ex = train_examples[order[cursor]]
            cursor += 1
            step_loss += _one_example(cfg, model, ex, device, use_cache)
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        losses.append(step_loss / cfg.grad_accum)
        step_times.append(time.time() - t0)
        if device.type == "cuda":
            peak_mems.append(torch.cuda.max_memory_allocated(device) / 2 ** 20)
        if (step + 1) % log_every == 0:
            history.append({"step": step + 1, "loss": float(np.mean(losses[-log_every:])),
                            "sec_per_step": round(float(np.mean(step_times[-log_every:])), 3)})
            pbar.set_postfix(loss=f"{history[-1]['loss']:.3f}")

    metrics = {
        "config": asdict(cfg),
        "final_loss_last_50_steps": float(np.mean(losses[-50:])),
        "mean_sec_per_step": round(float(np.mean(step_times)), 4),
        "median_sec_per_step": round(float(np.median(step_times)), 4),
        "peak_gpu_mib": round(float(max(peak_mems)), 1) if peak_mems else None,
        "n_steps": cfg.max_steps,
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, out_dir / "model.pt")
    return metrics


def _one_example(cfg: TrainConfig, model, ex: Example, device, use_cache: bool) -> float:
    """One example's forward/backward, scaled for gradient accumulation."""
    labels = torch.as_tensor(ex.labels, dtype=torch.long, device=device).unsqueeze(0)
    scale = 1.0 / cfg.grad_accum

    if cfg.system == "trunc":
        ids = torch.as_tensor(ex.input_ids[: cfg.window - 2], dtype=torch.long, device=device).unsqueeze(0)
        bos = torch.full((1, 1), model.config.bos_token_id, dtype=torch.long, device=device)
        eos = torch.full((1, 1), model.config.eos_token_id, dtype=torch.long, device=device)
        ids = torch.cat([bos, ids, eos], dim=1)
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss * scale
        loss.backward()
        return float(loss.detach()) / scale

    input_ids = torch.as_tensor(ex.input_ids, dtype=torch.long, device=device).unsqueeze(0)
    doc_ids = _doc_ids_for(cfg, ex)
    if use_cache:
        stats = model.cached_backward(input_ids, labels, doc_ids=doc_ids, loss_scale=scale)
        return stats.loss
    out = model.forward(input_ids, labels, doc_ids=doc_ids)
    (out.loss * scale).backward()
    return float(out.loss.detach())


@torch.no_grad()
def generate_summaries(model, examples: list[Example], tokenizer, device, cfg: TrainConfig,
                       num_beams: int = 4, max_new_tokens: int = 512, desc: str = "generate") -> list[str]:
    model.eval()
    outputs = []
    for ex in tqdm(examples, desc=desc, mininterval=30):
        if cfg.system == "trunc":
            ids = torch.as_tensor(ex.input_ids[: cfg.window - 2], dtype=torch.long, device=device).unsqueeze(0)
            bos = torch.full((1, 1), model.config.bos_token_id, dtype=torch.long, device=device)
            eos = torch.full((1, 1), model.config.eos_token_id, dtype=torch.long, device=device)
            ids = torch.cat([bos, ids, eos], dim=1)
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), num_beams=num_beams,
                                 max_new_tokens=max_new_tokens, length_penalty=2.0, no_repeat_ngram_size=3)
        else:
            input_ids = torch.as_tensor(ex.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            gen = model.generate(input_ids, doc_ids=_doc_ids_for(cfg, ex), num_beams=num_beams,
                                 max_new_tokens=max_new_tokens, length_penalty=2.0, no_repeat_ngram_size=3)
        outputs.append(tokenizer.decode(gen[0], skip_special_tokens=True))
    model.train()
    return outputs
