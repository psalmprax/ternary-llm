"""Decoding: plain greedy with a key-value cache, and self-speculative greedy with the extra heads.

``speculative`` uses the model's own multi-token heads to propose the next few tokens,
checks them all in one forward pass, keeps the longest prefix the main head agrees with,
and rolls the cache back to it. Every token it emits is the main head's greedy choice
given the tokens before it, so its output equals ``greedy``'s (with dense attention);
it only does fewer sequential steps when the proposals are right.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ternary_llm.model import SparseSettings, TernaryLM


@dataclass
class DecodeStats:
    tokens: int = 0
    forward_calls: int = 0
    proposed: int = 0
    accepted: int = 0

    @property
    def tokens_per_call(self) -> float:
        return self.tokens / max(1, self.forward_calls)


@torch.no_grad()
def greedy(model: TernaryLM, prompt: list[int], n_new: int,
           sparse: SparseSettings | None = None) -> tuple[list[int], DecodeStats]:
    model.eval()
    device = model.embed.weight.device
    caches = model.new_cache(sparse)
    stats = DecodeStats()
    h = model.hidden(torch.tensor([prompt], device=device), caches, sparse)
    stats.forward_calls += 1
    out: list[int] = []
    nxt = int(model.logits(h[:, -1]).argmax(-1))
    for _ in range(n_new):
        out.append(nxt)
        stats.tokens += 1
        if len(out) == n_new:
            break
        h = model.hidden(torch.tensor([[nxt]], device=device), caches, sparse)
        stats.forward_calls += 1
        nxt = int(model.logits(h[:, -1]).argmax(-1))
    return out, stats


@torch.no_grad()
def speculative(model: TernaryLM, prompt: list[int], n_new: int,
                sparse: SparseSettings | None = None) -> tuple[list[int], DecodeStats]:
    """Greedy decoding that proposes ``mtp_heads`` extra tokens per step and verifies them together."""
    if not model.mtp:
        return greedy(model, prompt, n_new, sparse)
    model.eval()
    device = model.embed.weight.device
    caches = model.new_cache(sparse)
    stats = DecodeStats()
    h = model.hidden(torch.tensor([prompt], device=device), caches, sparse)
    stats.forward_calls += 1
    last = h[:, -1]
    nxt = int(model.logits(last).argmax(-1))
    proposals = [int(lg.argmax(-1)) for lg in model.mtp_logits(last)]
    out: list[int] = []
    while len(out) < n_new:
        n_before = len(caches[0])
        seq = [nxt, *proposals]
        h = model.hidden(torch.tensor([seq], device=device), caches, sparse)
        stats.forward_calls += 1
        preds = model.logits(h[0]).argmax(-1).tolist()          # preds[j]: next token after seq[j]
        accepted = 0
        while accepted < len(proposals) and preds[accepted] == proposals[accepted]:
            accepted += 1
        stats.proposed += len(proposals)
        stats.accepted += accepted
        emitted = seq[: accepted + 1]
        out.extend(emitted)
        stats.tokens += len(emitted)
        for c in caches:
            c.truncate(n_before + accepted + 1)
        last = h[:, accepted]
        nxt = preds[accepted]
        proposals = [int(lg.argmax(-1)) for lg in model.mtp_logits(last)]
    return out[:n_new], stats
