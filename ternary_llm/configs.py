"""Named configurations, and the equal-bytes comparison set for the real-text run.

``comparison_set(budget_mb)`` widens each layout until its block weights fill the same
number of stored bytes: separate ternary blocks, neighbour-tied ternary blocks (AABB),
one looped ternary block, a 16-bit stack, and a 16-bit stack meant to be rounded to
4 bits after training (``ptq.quantize_model``). Heads are 64 wide.
"""
from __future__ import annotations

from collections.abc import Callable

from ternary_llm.model import TernaryConfig, block_bytes, block_weight_count

HEAD_DIM = 64


def _cfg(**kw: object) -> TernaryConfig:
    return TernaryConfig(**kw)  # type: ignore[arg-type]


PRESETS: dict[str, Callable[[], TernaryConfig]] = {
    "tiny-fp16": lambda: _cfg(d_model=128, n_heads=2, n_passes=4, ternary=False, max_seq_len=256),
    "tiny-ternary": lambda: _cfg(d_model=128, n_heads=2, n_passes=4, max_seq_len=256),
    "tiny-ternary-tied": lambda: _cfg(d_model=192, n_heads=3, n_passes=4, n_blocks=2, pattern="tied",
                                      max_seq_len=256),
    "tiny-ternary-loop": lambda: _cfg(d_model=256, n_heads=4, n_passes=4, n_blocks=1, pattern="loop",
                                      max_seq_len=256),
    "tiny-ternary-mtp": lambda: _cfg(d_model=128, n_heads=2, n_passes=4, mtp_heads=2, max_seq_len=256),
}


def fp_bytes_at(cfg: TernaryConfig, bits: int, group: int = 128) -> float:
    """Block bytes of a 16-bit model rounded to ``bits`` bits with an fp16 scale per group."""
    weights = block_weight_count(cfg)
    return weights * bits / 8 + 2 * weights / group


def fit_width(template: TernaryConfig, budget_bytes: float, cost: Callable[[TernaryConfig], float],
              max_width: int = 4096) -> TernaryConfig:
    """The widest model (d_model a multiple of 64, 64-wide heads) whose cost fits the budget."""
    best = None
    for d in range(HEAD_DIM, max_width + 1, HEAD_DIM):
        cfg = TernaryConfig(**{**template.to_dict(), "d_model": d, "n_heads": d // HEAD_DIM, "d_ff": None})
        if cost(cfg) > budget_bytes:
            break
        best = cfg
    if best is None:
        raise ValueError("budget too small")
    return best


def comparison_set(budget_mb: float, vocab_size: int = 50257, n_passes: int = 12, max_seq_len: int = 1024,
                   mtp_heads: int = 0) -> dict[str, TernaryConfig]:
    budget = budget_mb * 2 ** 20
    base = {"vocab_size": vocab_size, "n_passes": n_passes, "max_seq_len": max_seq_len, "mtp_heads": mtp_heads}
    tern = lambda c: block_bytes(c, 2.0)                                     # noqa: E731
    return {
        "ternary-stack": fit_width(_cfg(**base, pattern="separate"), budget, tern),
        "ternary-tied": fit_width(_cfg(**base, pattern="tied", n_blocks=n_passes // 2), budget, tern),
        "ternary-loop": fit_width(_cfg(**base, pattern="loop", n_blocks=1), budget, tern),
        "fp16-stack": fit_width(_cfg(**base, pattern="separate", ternary=False), budget, lambda c: block_bytes(c)),
        "fp16-to-4bit": fit_width(_cfg(**base, pattern="separate", ternary=False), budget,
                                  lambda c: fp_bytes_at(c, 4)),
    }
