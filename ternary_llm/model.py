"""A decoder-only language model with ternary weights and a choice of how blocks are shared.

Depth is counted in *passes*: each pass applies one transformer block. ``n_blocks``
blocks are stored; ``pattern`` says which block each pass uses:

* ``separate``: one block per pass (an ordinary stack; ``n_blocks == n_passes``);
* ``tied``: neighbouring passes share a block, ``AABBCC...``. In the toy study this was
  the only sharing that beat separate blocks at equal stored bits (by 7 %, on a teacher
  whose neighbouring layers were alike);
* ``rotation``: blocks used in turn, ``ABCABC...`` (36 % worse than separate blocks there);
* ``loop``: one block for every pass. With ternary weights the loop repeated its own
  rounding error and needed 5 to 6 times the width to match separate blocks.

Shared blocks get a learned vector per pass added to their input (``pass_embedding``).
The residual stream is never rounded; ``BitLinear`` rounds only each layer's input.

Embeddings, norms, pass vectors and the output head stay in full precision. Extra
heads (``mtp_heads``) predict the tokens two, three, ... places ahead; decoding uses
them to propose several tokens per step (``decoding.speculative``).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ternary_llm.bitlinear import BitLinear
from ternary_llm.sparse_attention import BitIndex, sparse_decode_attention

PATTERNS = ("separate", "tied", "rotation", "loop")


@dataclass
class TernaryConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 4
    n_passes: int = 8
    n_blocks: int | None = None          # None: one per pass for "separate", 1 for "loop"
    pattern: str = "separate"
    d_ff: int | None = None              # None: about 8/3 * d_model, a multiple of 64
    max_seq_len: int = 512
    ternary: bool = True
    act_bits: int | None = 8
    pass_embedding: bool = True          # only used when blocks are shared
    mtp_heads: int = 0
    mtp_weight: float = 0.3
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    dropout: float = 0.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}")
        if self.n_blocks is None:
            self.n_blocks = {"separate": self.n_passes, "loop": 1}.get(self.pattern, max(1, self.n_passes // 2))
        if self.pattern == "separate" and self.n_blocks != self.n_passes:
            raise ValueError("pattern 'separate' needs n_blocks == n_passes")
        if self.pattern == "loop" and self.n_blocks != 1:
            raise ValueError("pattern 'loop' needs n_blocks == 1")
        if not 1 <= self.n_blocks <= self.n_passes:
            raise ValueError("need 1 <= n_blocks <= n_passes")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_ff is None:
            self.d_ff = max(64, int(round(self.d_model * 8 / 3 / 64)) * 64)

    def to_dict(self) -> dict:
        return asdict(self)


def block_index(cfg: TernaryConfig, p: int) -> int:
    """Which stored block pass ``p`` uses."""
    k = cfg.n_blocks or 1
    if cfg.pattern == "separate":
        return p
    if cfg.pattern == "loop":
        return 0
    if cfg.pattern == "tied":
        return (p * k) // cfg.n_passes
    return p % k                                          # rotation


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()                  # in fp32 under fp16 autocast: a square above 65504 would overflow
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_tables(head_dim: int, max_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv)            # [L, D/2]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, D]; cos/sin [T, D/2]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class PassCache:
    """Keys and values one pass has seen, for decoding; optionally with a bit index over the keys."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None                 # [B, H, T, D]
        self.v: torch.Tensor | None = None
        self.index: BitIndex | None = None

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        if self.index is not None:
            self.index.add(k[0])
        return self.k, self.v

    def __len__(self) -> int:
        return 0 if self.k is None else int(self.k.shape[2])

    def truncate(self, length: int) -> None:
        if self.k is not None and self.v is not None:
            self.k, self.v = self.k[:, :, :length], self.v[:, :, :length]
        if self.index is not None:
            self.index.truncate(length)


@dataclass
class SparseSettings:
    """Decode-time bit-index attention: used for one new token when the cache is longer than ``min_len``."""
    top_k: int = 64
    window: int = 32
    nbits: int = 64
    min_len: int = 256


class Attention(nn.Module):
    def __init__(self, cfg: TernaryConfig, linear: type[nn.Linear]) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = linear(cfg.d_model, 3 * cfg.d_model)
        self.out = linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: PassCache | None = None, sparse: SparseSettings | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        start = 0
        if cache is not None:
            start = len(cache)
            k, v = cache.append(k, v)
        if (sparse is not None and cache is not None and cache.index is not None and t == 1 and b == 1
                and len(cache) > sparse.min_len):
            y = sparse_decode_attention(q[0, :, 0], k[0], v[0], cache.index, sparse.top_k, sparse.window)
            y = y[None, :, None, :]
        elif start == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        else:
            total = k.shape[2]
            mask = torch.arange(total, device=x.device)[None, :] <= (start + torch.arange(t, device=x.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class SwiGLU(nn.Module):
    def __init__(self, cfg: TernaryConfig, linear: type[nn.Linear]) -> None:
        super().__init__()
        assert cfg.d_ff is not None
        self.w1 = linear(cfg.d_model, cfg.d_ff)
        self.w3 = linear(cfg.d_model, cfg.d_ff)
        self.w2 = linear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def _linear_factory(cfg: TernaryConfig) -> type[nn.Linear]:
    if not cfg.ternary:
        return lambda i, o: nn.Linear(i, o, bias=False)       # type: ignore[return-value]
    return lambda i, o: BitLinear(i, o, bias=False, act_bits=cfg.act_bits)   # type: ignore[return-value]


class Block(nn.Module):
    def __init__(self, cfg: TernaryConfig) -> None:
        super().__init__()
        linear = _linear_factory(cfg)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, linear)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg, linear)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pass_vec: torch.Tensor | None,
                cache: PassCache | None, sparse: SparseSettings | None) -> torch.Tensor:
        x = h if pass_vec is None else h + pass_vec
        h = h + self.attn(self.norm1(x), cos, sin, cache, sparse)
        x = h if pass_vec is None else h + pass_vec
        return h + self.mlp(self.norm2(x))


class MTPHead(nn.Module):
    """Predicts a token further ahead from the final hidden state (uses the shared output head)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.proj(self.norm(h))


class TernaryLM(nn.Module):
    def __init__(self, cfg: TernaryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks or 1)])
        shared = (cfg.n_blocks or 1) < cfg.n_passes
        use_vecs = shared and cfg.pass_embedding
        self.pass_vecs = nn.Parameter(torch.zeros(cfg.n_passes, cfg.d_model)) if use_vecs else None
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self.mtp = nn.ModuleList([MTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)])
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def new_cache(self, sparse: SparseSettings | None = None, seed: int = 0) -> list[PassCache]:
        caches = [PassCache() for _ in range(self.cfg.n_passes)]
        if sparse is not None:
            for p, c in enumerate(caches):
                c.index = BitIndex(self.cfg.n_heads, self.cfg.d_model // self.cfg.n_heads, sparse.nbits,
                                   seed=seed + p, device=self.embed.weight.device)
        return caches

    def hidden(self, idx: torch.Tensor, caches: list[PassCache] | None = None,
               sparse: SparseSettings | None = None) -> torch.Tensor:
        """Final hidden states [B, T, d] (before the last norm)."""
        t = idx.shape[1]
        start = len(caches[0]) if caches else 0
        if start + t > self.cfg.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        cos, sin = self.rope_cos[start:start + t], self.rope_sin[start:start + t]
        h = self.embed(idx)
        for p in range(self.cfg.n_passes):
            block = self.blocks[block_index(self.cfg, p)]
            vec = self.pass_vecs[p] if self.pass_vecs is not None else None
            h = block(h, cos, sin, vec, caches[p] if caches else None, sparse)
        return h

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h))

    def mtp_logits(self, h: torch.Tensor) -> list[torch.Tensor]:
        return [self.head(self.norm(m(h))) for m in self.mtp]

    def forward(self, idx: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Logits [B, T, V]; with ``targets`` (``targets[:, t]`` is the token after ``idx[:, t]``), the loss."""
        h = self.hidden(idx)
        logits = self.logits(h)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if self.mtp:
            extra = []
            for i, lg in enumerate(self.mtp_logits(h), start=1):
                if lg.shape[1] > i:
                    extra.append(F.cross_entropy(lg[:, :-i].reshape(-1, lg.shape[-1]), targets[:, i:].reshape(-1)))
            if extra:
                loss = loss + self.cfg.mtp_weight * torch.stack(extra).mean()
        return logits, loss


# ---------------------------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------------------------

def block_weight_count(cfg: TernaryConfig) -> int:
    """Weights in the stored blocks' linear layers (the part that is ternary)."""
    assert cfg.d_ff is not None
    per_block = 4 * cfg.d_model * cfg.d_model + 3 * cfg.d_model * cfg.d_ff
    return per_block * (cfg.n_blocks or 1)


def block_bytes(cfg: TernaryConfig, ternary_bits: float = 2.0) -> float:
    """Stored bytes of the block linear layers: ternary at ``ternary_bits`` (+ fp16 row scales), else fp16."""
    weights = block_weight_count(cfg)
    if not cfg.ternary:
        return 2.0 * weights
    assert cfg.d_ff is not None
    rows_per_block = 4 * cfg.d_model + 2 * cfg.d_ff + cfg.d_model   # qkv (3d) + out (d) + w1, w3 (2 ff) + w2 (d)
    return weights * ternary_bits / 8 + 2.0 * rows_per_block * (cfg.n_blocks or 1)


def other_bytes(cfg: TernaryConfig) -> float:
    """fp16 bytes of everything outside the block linear layers."""
    n = cfg.vocab_size * cfg.d_model * (1 if cfg.tie_embeddings else 2)
    n += cfg.d_model * (2 * (cfg.n_blocks or 1) + 1)                       # norms
    if (cfg.n_blocks or 1) < cfg.n_passes and cfg.pass_embedding:
        n += cfg.n_passes * cfg.d_model
    n += cfg.mtp_heads * (cfg.d_model * cfg.d_model + cfg.d_model)
    return 2.0 * n


def width_for_budget(template: TernaryConfig, budget_bytes: float, ternary_bits: float = 2.0,
                     multiple: int = 64) -> TernaryConfig:
    """The widest ``d_model`` (a multiple of ``multiple`` and of n_heads) whose block bytes fit the budget."""
    best = None
    d = multiple
    while True:
        cfg = TernaryConfig(**{**template.to_dict(), "d_model": d, "d_ff": None})
        if block_bytes(cfg, ternary_bits) > budget_bytes:
            break
        best = cfg
        d += multiple
    if best is None:
        raise ValueError("budget too small for the narrowest width")
    return best


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def describe(cfg: TernaryConfig) -> str:
    kind = "ternary" if cfg.ternary else "fp16"
    return (f"{kind} {cfg.pattern} d={cfg.d_model} passes={cfg.n_passes} blocks={cfg.n_blocks} "
            f"block MB={block_bytes(cfg) / 2**20:.2f} other MB={other_bytes(cfg) / 2**20:.2f}")


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 50.0))
