"""Splitting a long input into encoder chunks, and reassembling the encoder states for the decoder.

One module owns both directions, because the forward concatenation and the backward gradient scatter must
use *exactly* the same slices. In the released CachED code these are written out twice and disagree for the
final chunk (see literature/official_code_notes.md); here `plan_chunks` is the single source of truth and
both passes consume it.

Layout. BART has 1,024 learned positions, so a chunk holds at most `window` tokens including the BOS and
EOS that frame it. Positions restart at 0 inside every chunk: that is the paper's deliberate choice
("we do not modify the positional encoding of the underlying model"), which is what makes the method
backbone-agnostic. The decoder therefore sees a sequence whose position information is local to each chunk;
the decoder's cross-attention has no position bias over the source, so it is order-aware only through
content.

What the decoder receives: BOS of the first chunk, then every body state of every chunk in order, then one
final EOS. Intermediate BOS/EOS states are dropped so the fused sequence looks like one document rather
than K concatenated ones.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """One encoder call.

    index:      position of this chunk in the document
    body:       slice [start, end) of the document's token ids carried by this chunk
    keep:       slice [k0, k1) of *this chunk's encoder output* that is handed to the decoder
    out:        slice [o0, o1) of the fused sequence that `keep` lands on
    doc_id:     index of the source document this chunk came from (0 unless article-aligned chunking is on)
    """
    index: int
    start: int
    end: int
    keep_start: int
    keep_end: int
    out_start: int
    out_end: int
    doc_id: int = 0

    @property
    def n_body(self) -> int:
        return self.end - self.start

    @property
    def n_keep(self) -> int:
        return self.keep_end - self.keep_start


def plan_chunks(n_tokens: int, window: int = 1024, stride: int | None = None, n_special: int = 2,
                doc_ids: list[int] | None = None) -> list[Chunk]:
    """Plan the chunking of a document of `n_tokens` body tokens.

    window:    encoder input length including special tokens (1024 for BART).
    stride:    step between chunk starts. None or == body size means non-overlapping (the CachED default).
               A smaller stride overlaps chunks; overlapping body tokens are encoded more than once, and
               only the *non-duplicated* part of each later chunk is passed to the decoder, so the fused
               sequence still contains each token exactly once.
    n_special: how many framing tokens a chunk carries (2 = BOS + EOS).
    doc_ids:   optional per-token document id, used by article-aligned chunking to label each chunk.

    Returns chunks whose `out` slices tile [0, n_kept) exactly, with no gaps and no duplicates.
    """
    body = window - n_special
    if body <= 0:
        raise ValueError("window must exceed the number of special tokens")
    step = body if stride is None else stride
    if not 0 < step <= body:
        raise ValueError(f"stride must be in (0, {body}], got {stride}")
    if n_tokens <= 0:
        raise ValueError("a document needs at least one token")

    chunks: list[Chunk] = []
    start = 0
    out_cursor = 0
    covered = 0  # body tokens already handed to the decoder
    while True:
        end = min(start + body, n_tokens)
        is_first = not chunks
        is_last = end >= n_tokens
        # keep, inside this chunk's encoder output (index 0 is BOS, index 1 + n_body is EOS):
        #   first chunk: BOS + all body
        #   later chunks: only body tokens not already covered by an earlier chunk
        #   last chunk: also its EOS, so the fused sequence ends with exactly one EOS
        new_from = max(start, covered)
        k0 = 0 if is_first else 1 + (new_from - start)
        k1 = 1 + (end - start) + (1 if is_last else 0)
        if k1 > k0:
            chunks.append(Chunk(index=len(chunks), start=start, end=end, keep_start=k0, keep_end=k1,
                                out_start=out_cursor, out_end=out_cursor + (k1 - k0),
                                doc_id=doc_ids[start] if doc_ids else 0))
            out_cursor += k1 - k0
        covered = max(covered, end)
        if is_last:
            break
        start += step
    return chunks


def fused_length(chunks: list[Chunk]) -> int:
    return chunks[-1].out_end if chunks else 0


def validate(chunks: list[Chunk], n_tokens: int) -> None:
    """Assert the plan tiles the fused sequence and covers every body token exactly once."""
    cursor = 0
    for c in chunks:
        if c.out_start != cursor:
            raise AssertionError(f"chunk {c.index} starts at {c.out_start}, expected {cursor}")
        if c.n_keep != c.out_end - c.out_start:
            raise AssertionError(f"chunk {c.index} keeps {c.n_keep} states for {c.out_end - c.out_start} slots")
        cursor = c.out_end
    # BOS + every body token once + EOS
    if cursor != n_tokens + 2:
        raise AssertionError(f"fused length {cursor} != {n_tokens} body tokens + BOS + EOS")
