"""Bit-signature index over the key cache: find the keys that matter with XOR and popcount.

During decoding, exact attention reads every cached key and value for every new token,
so its memory traffic grows with the context. Here each key gets a short binary code
(``nbits`` bits) when it enters the cache. For a new query, the codes of all cached keys
are compared with the query's code by XOR and popcount, which reads ``nbits / 8`` bytes
per key instead of ``2 * head_dim`` (fp16), and only the ``top_k`` closest keys plus a
window of the most recent ones are read in full for exact attention.

The code is SimHash (signs of random projections), which estimates the angle between
vectors. Attention ranks keys by dot product, not angle, so keys are first mapped by the
standard asymmetric transform for maximum inner product search: ``k -> [k / M,
sqrt(1 - |k / M|^2)]`` and ``q -> [q / |q|, 0]``, with ``M`` fixed from the first keys
indexed (later keys longer than ``M`` are shortened to it). Learned codes, as in
HashAttention (Desai et al., 2025), rank better; this random version needs no training.
"""
from __future__ import annotations

import torch

#: number of set bits in every byte value
_POPCOUNT = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.uint8)
_BIT_WEIGHTS = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)


def pack_bits(bits: torch.Tensor) -> torch.Tensor:
    """Boolean [..., nbits] (nbits a multiple of 8) to uint8 [..., nbits / 8]."""
    shape = bits.shape
    grouped = bits.reshape(*shape[:-1], shape[-1] // 8, 8).to(torch.uint8)
    return (grouped * _BIT_WEIGHTS.to(bits.device)).sum(dim=-1).to(torch.uint8)


def hamming(query_code: torch.Tensor, key_codes: torch.Tensor) -> torch.Tensor:
    """Hamming distances: query_code [..., B] against key_codes [..., T, B] -> [..., T]."""
    x = torch.bitwise_xor(key_codes, query_code.unsqueeze(-2))
    return _POPCOUNT.to(x.device)[x.long()].sum(dim=-1, dtype=torch.int32)


class BitIndex:
    """Binary codes for the keys of one attention layer (all heads), grown as the cache grows."""

    def __init__(self, n_heads: int, head_dim: int, nbits: int = 64, seed: int = 0,
                 mips: bool = True, device: torch.device | str = "cpu") -> None:
        if nbits % 8:
            raise ValueError("nbits must be a multiple of 8")
        gen = torch.Generator().manual_seed(seed)
        extra = 1 if mips else 0
        self.planes = torch.randn(n_heads, head_dim + extra, nbits, generator=gen).to(device)
        self.mips = mips
        self.max_norm: torch.Tensor | None = None            # [heads], fixed at the first insert
        self.codes: torch.Tensor | None = None               # [heads, T, nbits / 8]

    def _key_vectors(self, keys: torch.Tensor) -> torch.Tensor:
        if not self.mips:
            return keys
        norms = keys.norm(dim=-1, keepdim=True)              # [H, T, 1]
        if self.max_norm is None:
            self.max_norm = norms.amax(dim=1).squeeze(-1).clamp_min(1e-6) * 1.5
        m = self.max_norm[:, None, None]
        scaled = keys * torch.clamp(m / norms.clamp_min(1e-12), max=1.0) / m
        tail = torch.sqrt(torch.clamp(1 - (scaled * scaled).sum(-1, keepdim=True), min=0.0))
        return torch.cat([scaled, tail], dim=-1)

    def _query_vectors(self, queries: torch.Tensor) -> torch.Tensor:
        if not self.mips:
            return queries
        unit = queries / queries.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.cat([unit, torch.zeros_like(unit[..., :1])], dim=-1)

    def add(self, keys: torch.Tensor) -> None:
        """Index new keys [heads, T_new, head_dim]."""
        projected = torch.einsum("htd,hdb->htb", self._key_vectors(keys.float()), self.planes)
        new = pack_bits(projected > 0)
        self.codes = new if self.codes is None else torch.cat([self.codes, new], dim=1)

    def truncate(self, length: int) -> None:
        if self.codes is not None:
            self.codes = self.codes[:, :length]

    def __len__(self) -> int:
        return 0 if self.codes is None else int(self.codes.shape[1])

    def select(self, query: torch.Tensor, top_k: int, window: int) -> torch.Tensor:
        """Positions to attend for one query per head [heads, head_dim]: [heads, <= top_k + window]."""
        assert self.codes is not None
        total = self.codes.shape[1]
        projected = torch.einsum("hd,hdb->hb", self._query_vectors(query.float()), self.planes)
        distances = hamming(pack_bits(projected > 0), self.codes)          # [H, T]
        recent_start = max(0, total - window)
        distances[:, recent_start:] = -1                                   # the window is always read
        k = min(total, top_k + (total - recent_start))
        return torch.topk(distances, k, dim=-1, largest=False).indices.sort(dim=-1).values


def sparse_decode_attention(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                            index: BitIndex, top_k: int, window: int) -> torch.Tensor:
    """Attention of one new token per head over the selected cached positions.

    query [H, D], keys/values [H, T, D] -> [H, D]. Exact softmax over the selected keys.
    """
    chosen = index.select(query, top_k, window)                            # [H, k]
    gather = chosen.unsqueeze(-1).expand(-1, -1, keys.shape[-1])
    k_sel = torch.gather(keys, 1, gather)
    v_sel = torch.gather(values, 1, gather)
    scores = torch.einsum("hd,hkd->hk", query, k_sel) / keys.shape[-1] ** 0.5
    weights = torch.softmax(scores.float(), dim=-1).to(values.dtype)
    return torch.einsum("hk,hkd->hd", weights, v_sel)


def recall_of_top(query: torch.Tensor, keys: torch.Tensor, index: BitIndex, top_k: int,
                  candidates: int) -> float:
    """Share of the exact top_k keys (by dot product, mean over heads) among ``candidates`` picked by the index."""
    exact = torch.topk(torch.einsum("hd,htd->ht", query, keys), top_k, dim=-1).indices
    picked = index.select(query, candidates, window=0)
    hits = [len(set(exact[h].tolist()) & set(picked[h].tolist())) for h in range(exact.shape[0])]
    return sum(hits) / (top_k * exact.shape[0])
