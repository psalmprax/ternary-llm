"""Measurements: held-out loss, loss with the surprise memory, stored size, decoding speed."""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from ternary_llm.bitlinear import BitLinear, PackedTernaryLinear, bits_per_weight
from ternary_llm.decoding import greedy, speculative
from ternary_llm.memory import SurpriseMemory
from ternary_llm.model import SparseSettings, TernaryLM, block_bytes, other_bytes


@torch.no_grad()
def stream_loss(model: TernaryLM, tokens: torch.Tensor, seq_len: int, memory: SurpriseMemory | None = None,
                max_windows: int | None = None) -> float:
    """Mean next-token loss over consecutive windows; with a memory, read before writing (no peeking)."""
    model.eval()
    device = model.embed.weight.device
    total, count = 0.0, 0
    n = (len(tokens) - 1) // seq_len
    for w in range(n if max_windows is None else min(n, max_windows)):
        x = tokens[w * seq_len:(w + 1) * seq_len].to(device)[None]
        y = tokens[w * seq_len + 1:(w + 1) * seq_len + 1].to(device)
        h = model.hidden(x)[0]
        logp = F.log_softmax(model.logits(h).float(), dim=-1)
        if memory is not None:
            logp = memory.mix_log_probs(logp, h)
        losses = -logp.gather(1, y[:, None]).squeeze(1)
        total += float(losses.sum())
        count += len(y)
        if memory is not None:
            model_losses = -F.log_softmax(model.logits(h).float(), dim=-1).gather(1, y[:, None]).squeeze(1)
            memory.write(h, y, model_losses)
    return total / max(1, count)


def stored_size(model: TernaryLM, code: str = "2bit") -> dict[str, float]:
    """Bytes as stored: ternary block weights packed, everything else fp16."""
    cfg = model.cfg
    has_packed = any(isinstance(m, PackedTernaryLinear) for m in model.modules())
    has_bit = any(isinstance(m, BitLinear) for m in model.modules())
    blocks = block_bytes(cfg, bits_per_weight(code)) if (has_bit or has_packed) else block_bytes(cfg)
    other = other_bytes(cfg)
    return {"block_bytes": blocks, "other_bytes": other, "total_bytes": blocks + other}


def decode_speed(model: TernaryLM, prompt: list[int], n_new: int, sparse: SparseSettings | None = None,
                 use_speculative: bool = False) -> dict[str, Any]:
    run = speculative if use_speculative else greedy
    start = time.perf_counter()
    out, stats = run(model, prompt, n_new, sparse)
    seconds = time.perf_counter() - start
    return {"tokens": len(out), "seconds": seconds, "tokens_per_second": len(out) / max(seconds, 1e-9),
            "forward_calls": stats.forward_calls, "tokens_per_call": stats.tokens_per_call,
            "accepted": stats.accepted, "proposed": stats.proposed}
