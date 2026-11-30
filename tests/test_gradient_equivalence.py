"""The mandatory correctness test: gradient caching must give the exact gradient.

Every test here runs on CPU in fp32 on a tiny randomly-initialised BART, so it is fast and needs no GPU
and no downloads. The claim under test is that for the *same chunked-encoder model*,

    cached_backward(input, labels)      and      forward(input, labels).loss.backward()

leave identical `.grad` on every parameter. fp32 is required: the comparison is meaningless in fp16,
where the two different summation orders alone would exceed any sensible tolerance.

The dropout test is the one that matters most. With dropout active the two encoder passes inside
cached_backward would otherwise draw different masks, and the resulting gradient would be subtly wrong in
a way no loss curve would reveal. The released CachED code does not control this.
"""
from __future__ import annotations

import pytest
import torch
from transformers import BartConfig, BartForConditionalGeneration

from cached.chunking import plan_chunks, validate
from cached.model import ChunkedEncoderDecoder, CrossChunkFusion

WINDOW = 16  # tiny window so a short input still spans several chunks
BODY = WINDOW - 2


def tiny_bart(dropout: float = 0.0, seed: int = 0) -> BartForConditionalGeneration:
    torch.manual_seed(seed)
    cfg = BartConfig(
        vocab_size=71, d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=37, decoder_ffn_dim=37,
        max_position_embeddings=WINDOW + 4, dropout=dropout, attention_dropout=dropout,
        activation_dropout=dropout, bos_token_id=0, eos_token_id=1, pad_token_id=2,
        decoder_start_token_id=0, forced_eos_token_id=None,
    )
    return BartForConditionalGeneration(cfg).to(torch.float32)


def make_batch(n_tokens: int, n_label: int = 7, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(3, 70, (1, n_tokens), generator=g)
    labels = torch.randint(3, 70, (1, n_label), generator=g)
    return input_ids, labels


def grads(module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}


def run_both(wrapper_factory, input_ids, labels, train_mode: bool, seed: int = 7):
    """Return (naive grads, cached grads) for the same weights and the same dropout draw."""
    naive = wrapper_factory()
    naive.train(train_mode)
    torch.manual_seed(seed)
    naive.forward(input_ids, labels).loss.backward()
    g_naive = grads(naive)

    cached = wrapper_factory()
    cached.load_state_dict(naive.state_dict())
    cached.train(train_mode)
    torch.manual_seed(seed)
    cached.cached_backward(input_ids, labels)
    g_cached = grads(cached)
    return g_naive, g_cached


def assert_close(g_naive, g_cached, atol=1e-9, rtol=1e-6):
    assert set(g_naive) == set(g_cached), set(g_naive) ^ set(g_cached)
    assert g_naive, "no parameter received a gradient"
    worst, worst_name = 0.0, None
    for name, a in g_naive.items():
        b = g_cached[name]
        diff = (a - b).abs().max().item()
        scale = max(a.abs().max().item(), 1.0)
        if diff / scale > worst:
            worst, worst_name = diff / scale, name
        torch.testing.assert_close(b, a, atol=atol, rtol=rtol, msg=lambda m, n=name: f"{n}: {m}")
    return worst, worst_name


# --------------------------------------------------------------------------- chunk plan


@pytest.mark.parametrize("n_tokens", [1, 5, BODY - 1, BODY, BODY + 1, 3 * BODY, 3 * BODY + 4])
def test_plan_tiles_the_sequence_exactly(n_tokens):
    chunks = plan_chunks(n_tokens, WINDOW)
    validate(chunks, n_tokens)
    # every body token is carried by exactly one chunk's kept slice
    assert sum(c.n_keep for c in chunks) == n_tokens + 2


@pytest.mark.parametrize("stride", [BODY, BODY - 1, BODY // 2, 1])
def test_plan_tiles_with_overlap(stride):
    """Whatever the stride, the fused sequence still contains each token exactly once.

    Overlap re-encodes body tokens (that is its cost), but the states handed to the decoder must never
    duplicate a token, or the decoder would see the same text twice.
    """
    n_tokens = 3 * BODY + 3
    chunks = plan_chunks(n_tokens, WINDOW, stride=stride)
    validate(chunks, n_tokens)
    encoded = sum(c.n_body for c in chunks)
    if stride < BODY:
        assert encoded > n_tokens  # tokens are encoded more than once: the price of overlap
    else:
        assert encoded == n_tokens


def test_plan_rejects_bad_stride():
    with pytest.raises(ValueError):
        plan_chunks(100, WINDOW, stride=0)
    with pytest.raises(ValueError):
        plan_chunks(100, WINDOW, stride=BODY + 1)


# --------------------------------------------------------------------------- the core claim


@pytest.mark.parametrize("n_tokens", [BODY, 2 * BODY, 3 * BODY + 5])
def test_cached_gradient_equals_naive_eval_mode(n_tokens):
    """No dropout: the cached gradient must match to near machine precision."""
    input_ids, labels = make_batch(n_tokens)
    g_naive, g_cached = run_both(lambda: ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW),
                                 input_ids, labels, train_mode=False)
    worst, name = assert_close(g_naive, g_cached)
    assert worst < 1e-6, f"worst relative deviation {worst:.2e} on {name}"


def test_cached_gradient_equals_naive_with_dropout_in_training_mode():
    """Dropout active. This passes only because the RNG state is restored per chunk."""
    input_ids, labels = make_batch(3 * BODY + 5)
    g_naive, g_cached = run_both(lambda: ChunkedEncoderDecoder(tiny_bart(0.25), window=WINDOW),
                                 input_ids, labels, train_mode=True)
    assert_close(g_naive, g_cached)


def test_dropout_rng_restore_is_what_makes_it_exact(monkeypatch):
    """Sanity check on the test itself: break the RNG restore and the gradients must diverge.

    Without this, `test_..._with_dropout...` could be passing for the wrong reason (e.g. dropout silently
    inactive), and we would wrongly claim to have verified the hard case.
    """
    import cached.model as m
    input_ids, labels = make_batch(3 * BODY + 5)

    def no_restore(state, *a, **k):  # pretend the RNG restore does nothing
        return None

    naive = ChunkedEncoderDecoder(tiny_bart(0.25), window=WINDOW)
    naive.train(True)
    torch.manual_seed(7)
    naive.forward(input_ids, labels).loss.backward()
    g_naive = grads(naive)

    cached = ChunkedEncoderDecoder(tiny_bart(0.25), window=WINDOW)
    cached.load_state_dict(naive.state_dict())
    cached.train(True)
    monkeypatch.setattr(m.torch, "set_rng_state", no_restore)
    torch.manual_seed(7)
    cached.cached_backward(input_ids, labels)
    g_cached = grads(cached)

    diffs = [(g_naive[n] - g_cached[n]).abs().max().item() for n in g_naive]
    assert max(diffs) > 1e-6, "gradients matched even without the RNG restore: dropout is not active"


def test_shared_embedding_receives_both_contributions():
    """BART ties the embedding across encoder, decoder and output head.

    The released code calls encoder.zero_grad() after the decoder backward, which also discards the
    decoder's gradient to that shared matrix. This test pins down that we keep both contributions: the
    cached total must equal the naive total, and must be strictly larger than the encoder-only part.
    """
    input_ids, labels = make_batch(2 * BODY)
    naive = ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW)
    naive.train(False)
    naive.forward(input_ids, labels).loss.backward()
    shared_naive = dict(naive.named_parameters())["model.model.shared.weight"].grad.detach().clone()

    cached = ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW)
    cached.load_state_dict(naive.state_dict())
    cached.train(False)
    cached.cached_backward(input_ids, labels)
    shared_cached = dict(cached.named_parameters())["model.model.shared.weight"].grad.detach().clone()

    torch.testing.assert_close(shared_cached, shared_naive, atol=1e-9, rtol=1e-6)
    # the decoder-only contribution (pass 2 alone) is strictly smaller than the total
    decoder_only = ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW)
    decoder_only.load_state_dict(naive.state_dict())
    decoder_only.train(False)
    states = decoder_only.encode_all(input_ids).detach().requires_grad_(True)
    decoder_only.model(encoder_outputs=(states,), labels=labels).loss.backward()
    partial = dict(decoder_only.named_parameters())["model.model.shared.weight"].grad
    assert (partial - shared_naive).abs().max().item() > 1e-6, \
        "the encoder contributes nothing to the shared embedding gradient; the test proves nothing"


@pytest.mark.parametrize("stride", [BODY, BODY // 2])
def test_cached_gradient_matches_with_overlapping_chunks(stride):
    """Upgrade U1 must not break the correctness property."""
    input_ids, labels = make_batch(3 * BODY + 5)
    g_naive, g_cached = run_both(
        lambda: ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW, stride=stride),
        input_ids, labels, train_mode=False)
    assert_close(g_naive, g_cached)


def test_cached_gradient_matches_with_cross_chunk_fusion():
    """Upgrade U2 sits between the cached states and the decoder, so it must stay differentiable."""
    input_ids, labels = make_batch(3 * BODY + 5)

    def factory():
        model = tiny_bart(0.0)
        fusion = CrossChunkFusion(model.config.d_model, n_layers=1, n_heads=2, dropout=0.0)
        return ChunkedEncoderDecoder(model, window=WINDOW, fusion=fusion)

    g_naive, g_cached = run_both(factory, input_ids, labels, train_mode=False)
    assert_close(g_naive, g_cached)
    assert any(n.startswith("fusion.") for n in g_naive), "the fusion layer got no gradient"


def test_cached_gradient_matches_with_doc_embeddings():
    """Upgrade U3 adds a per-chunk embedding inside the cached region."""
    input_ids, labels = make_batch(3 * BODY + 5)
    doc_ids = [0] * (BODY + 2) + [1] * (2 * BODY + 3)

    def factory():
        return ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW, n_doc_ids=4)

    naive = factory()
    naive.train(False)
    naive.forward(input_ids, labels, doc_ids=doc_ids).loss.backward()
    g_naive = grads(naive)
    cached = factory()
    cached.load_state_dict(naive.state_dict())
    cached.train(False)
    cached.cached_backward(input_ids, labels, doc_ids=doc_ids)
    assert_close(g_naive, grads(cached))


def test_fusion_is_a_no_op_at_initialisation():
    """Zero-initialised output projection: an untrained U2 must not change the loss at all."""
    input_ids, labels = make_batch(2 * BODY)
    base = tiny_bart(0.0)
    plain = ChunkedEncoderDecoder(base, window=WINDOW)
    plain.train(False)
    with torch.no_grad():
        loss_plain = plain.forward(input_ids, labels).loss.item()
    fused = ChunkedEncoderDecoder(base, window=WINDOW,
                                  fusion=CrossChunkFusion(base.config.d_model, n_heads=2, dropout=0.0))
    fused.train(False)
    with torch.no_grad():
        loss_fused = fused.forward(input_ids, labels).loss.item()
    assert abs(loss_plain - loss_fused) < 1e-6


def test_loss_scale_scales_the_gradient():
    """Gradient accumulation divides the loss; the cached path must honour that."""
    input_ids, labels = make_batch(2 * BODY)
    a = ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW)
    a.train(False)
    a.cached_backward(input_ids, labels, loss_scale=1.0)
    b = ChunkedEncoderDecoder(tiny_bart(0.0), window=WINDOW)
    b.load_state_dict(a.state_dict())
    b.train(False)
    b.cached_backward(input_ids, labels, loss_scale=0.5)
    ga, gb = grads(a), grads(b)
    for n in ga:
        torch.testing.assert_close(gb[n], ga[n] * 0.5, atol=1e-9, rtol=1e-6)
