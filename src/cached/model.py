"""CachED: gradient-cached chunked encoding for a HuggingFace encoder-decoder.

The point of the method is that the encoder's activations for a very long input never all exist at once.
A training step is:

  pass 1  encode each chunk under no_grad, keep only the output states          (peak memory: one chunk)
  pass 2  concatenate those states, run the decoder, backprop to the states     (peak memory: decoder only)
  pass 3  re-encode each chunk with grad and inject its slice of the cached
          gradient, accumulating parameter gradients                            (peak memory: one chunk)

After pass 3 the parameter gradients equal those of a single forward/backward over the same chunked-encoder
model. `tests/test_gradient_equivalence.py` asserts that numerically, which is the correctness property the
paper derives but does not test.

Two details decide whether that equality actually holds, and the released implementation handles neither
(see literature/official_code_notes.md):

**Dropout.** Pass 1 and pass 3 both run the encoder. With dropout active they draw different masks unless
the RNG is controlled, so pass 3 would differentiate a *different* function than pass 2 saw. We capture the
RNG state before each chunk's pass-1 encode and restore it before that chunk's pass-3 encode, so both see
identical masks. Without this the gradient is merely approximate.

**The shared embedding.** In BART `model.shared` is used by the encoder, the decoder and the output head.
The decoder backward in pass 2 already deposits gradient there; pass 3 adds the encoder's contribution.
Both are part of the true gradient, so nothing may be zeroed between the passes.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from .chunking import Chunk, fused_length, plan_chunks


@contextmanager
def _rng_state(device: torch.device | None = None):
    """Capture CPU (and CUDA) RNG state on entry; restore it on exit."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(device) if (device is not None and device.type == "cuda") else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)


@dataclass
class StepStats:
    loss: float
    n_chunks: int
    n_input_tokens: int
    fused_length: int


class ChunkedEncoderDecoder(nn.Module):
    """Wraps a HF encoder-decoder so it can train on inputs far longer than its position limit.

    `window`/`stride` control the chunk plan (see chunking.py). `fusion` is the optional cross-chunk layer
    (upgrade U2); when None the chunks never interact inside the encoder, which is plain CachED.
    `n_doc_ids` > 0 adds a learned document-id embedding to each chunk's states (upgrade U3).
    """

    def __init__(self, model, window: int = 1024, stride: int | None = None, fusion: nn.Module | None = None,
                 n_doc_ids: int = 0):
        super().__init__()
        self.model = model
        self.window = window
        self.stride = stride
        self.fusion = fusion
        self.doc_embedding = nn.Embedding(n_doc_ids, model.config.d_model) if n_doc_ids > 0 else None
        if self.doc_embedding is not None:
            nn.init.zeros_(self.doc_embedding.weight)  # starts as a no-op so it is a strict addition

    # ------------------------------------------------------------------ plumbing
    @property
    def encoder(self):
        return self.model.get_encoder()

    @property
    def config(self):
        return self.model.config

    def plan(self, n_tokens: int, doc_ids: list[int] | None = None) -> list[Chunk]:
        return plan_chunks(n_tokens, self.window, self.stride, n_special=2, doc_ids=doc_ids)

    def _chunk_input(self, input_ids: torch.Tensor, c: Chunk) -> tuple[torch.Tensor, torch.Tensor]:
        """[BOS] + body + [EOS] for one chunk, with its attention mask."""
        bos, eos = self.config.bos_token_id, self.config.eos_token_id
        body = input_ids[0, c.start:c.end]
        ids = torch.cat([body.new_tensor([bos]), body, body.new_tensor([eos])]).unsqueeze(0)
        return ids, torch.ones_like(ids)

    def _encode_chunk(self, input_ids: torch.Tensor, c: Chunk) -> torch.Tensor:
        """Encoder states this chunk contributes to the fused sequence: (1, n_keep, d)."""
        ids, mask = self._chunk_input(input_ids, c)
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        states = out[:, c.keep_start:c.keep_end, :]
        if self.doc_embedding is not None:
            states = states + self.doc_embedding(torch.tensor(c.doc_id, device=states.device))
        return states

    def _apply_fusion(self, states: torch.Tensor, chunks: list[Chunk]) -> torch.Tensor:
        """Upgrade U2: let chunks see each other, after the encoder so caching still applies.

        Mean-pools each chunk's states, runs the small fusion module over the sequence of chunk vectors,
        and adds each chunk's output vector back to all of its own token states. The pooling makes the
        cross-chunk path cheap (K vectors, not L tokens); adding the result back keeps it a residual, so
        with a zero-initialised output projection the model starts exactly at the CachED baseline.
        """
        if self.fusion is None:
            return states
        pooled = torch.stack([states[:, c.out_start:c.out_end, :].mean(dim=1) for c in chunks], dim=1)
        delta = self.fusion(pooled)  # (1, K, d)
        out = states.clone()
        for i, c in enumerate(chunks):
            out[:, c.out_start:c.out_end, :] = states[:, c.out_start:c.out_end, :] + delta[:, i:i + 1, :]
        return out

    # ------------------------------------------------------------------ forward paths
    def encode_all(self, input_ids: torch.Tensor, doc_ids: list[int] | None = None) -> torch.Tensor:
        """Naive path: encode every chunk with the graph retained. Used by tests and the naive baseline.

        Memory grows with the number of chunks, which is exactly what gradient caching avoids.
        """
        chunks = self.plan(input_ids.shape[1], doc_ids)
        states = torch.cat([self._encode_chunk(input_ids, c) for c in chunks], dim=1)
        return self._apply_fusion(states, chunks)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor, doc_ids: list[int] | None = None):
        """Naive forward: full graph over all chunks, then the decoder. Differentiable end to end."""
        states = self.encode_all(input_ids, doc_ids)
        return self.model(encoder_outputs=(states,), labels=labels)

    # ------------------------------------------------------------------ gradient caching
    def cached_backward(self, input_ids: torch.Tensor, labels: torch.Tensor,
                        doc_ids: list[int] | None = None, loss_scale: float = 1.0) -> StepStats:
        """One training step's backward pass, with the encoder activations never all in memory.

        Accumulates into `.grad` of every parameter, exactly as `loss.backward()` on `forward()` would.
        Does not touch the optimizer and does not zero any gradient.
        """
        device = input_ids.device
        chunks = self.plan(input_ids.shape[1], doc_ids)

        # pass 1: encode each chunk, keep only its output states, remember the RNG it used
        pieces, rng_states = [], []
        for c in chunks:
            rng_states.append((torch.get_rng_state(),
                               torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            with torch.no_grad():
                pieces.append(self._encode_chunk(input_ids, c))
        states = torch.cat(pieces, dim=1).detach().requires_grad_(True)
        del pieces

        # pass 2: the cross-chunk layer (if any) and the decoder, backprop down to `states`
        fused = self._apply_fusion(states, chunks)
        out = self.model(encoder_outputs=(fused,), labels=labels)
        (out.loss * loss_scale).backward()
        cached_grad = states.grad
        if cached_grad is None:
            raise RuntimeError("no gradient reached the cached encoder states")

        # pass 3: re-encode each chunk under its original RNG and inject its slice of the cached gradient
        for c, (cpu_rng, cuda_rng) in zip(chunks, rng_states):
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
            piece = self._encode_chunk(input_ids, c)
            piece.backward(cached_grad[:, c.out_start:c.out_end, :])

        return StepStats(loss=float(out.loss.detach()), n_chunks=len(chunks),
                         n_input_tokens=int(input_ids.shape[1]), fused_length=fused_length(chunks))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, doc_ids: list[int] | None = None, **kwargs):
        """Generation over the full input: chunks encoded one at a time, so inference is cheap."""
        chunks = self.plan(input_ids.shape[1], doc_ids)
        states = torch.cat([self._encode_chunk(input_ids, c) for c in chunks], dim=1)
        states = self._apply_fusion(states, chunks)
        from transformers.modeling_outputs import BaseModelOutput
        return self.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=states), **kwargs)


class CrossChunkFusion(nn.Module):
    """Upgrade U2: a small transformer over mean-pooled chunk vectors.

    Zero-initialised output projection, so an untrained fusion layer leaves the model's predictions
    bit-identical to the CachED baseline. Any measured change is therefore attributable to what the layer
    learns, not to perturbing the pretrained encoder at initialisation.
    """

    def __init__(self, d_model: int, n_layers: int = 1, n_heads: int = 8, dim_feedforward: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                           dim_feedforward=dim_feedforward or 4 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, chunk_vectors: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder(chunk_vectors))
