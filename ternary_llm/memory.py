"""A memory written only on surprise: what the model got badly wrong, looked up by bit code next time.

When the model's loss on the true next token exceeds ``threshold`` nats, the memory
stores the binary code of the final hidden state with that token. At prediction time
the nearest stored codes (Hamming distance, XOR and popcount) give a distribution over
the tokens they stored, mixed into the model's distribution (as in kNN-LM, Khandelwal
et al., 2020). Writing only on surprise keeps the memory small: tokens the model
already predicts are never stored.

It learns without changing a weight. What it cannot do: generalise beyond near-copies
of contexts it has seen, or know whether what it stored was true; a caller that needs
that (a referee) should decide what ``write`` is allowed to see.
"""
from __future__ import annotations

import torch

from ternary_llm.sparse_attention import hamming, pack_bits


class SurpriseMemory:
    def __init__(self, dim: int, vocab_size: int, nbits: int = 128, threshold: float = 3.0,
                 neighbours: int = 8, temperature: float = 2.0, mix: float = 0.3,
                 max_distance: int | None = None, capacity: int = 100_000, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.planes = torch.randn(dim, nbits, generator=gen)
        self.vocab_size = vocab_size
        self.threshold = threshold
        self.neighbours = neighbours
        self.temperature = temperature
        self.mix = mix
        self.max_distance = nbits // 8 if max_distance is None else max_distance
        self.capacity = capacity
        self.codes = torch.empty(0, nbits // 8, dtype=torch.uint8)
        self.tokens = torch.empty(0, dtype=torch.long)

    def code(self, hidden: torch.Tensor) -> torch.Tensor:
        """Binary codes [N, nbits/8] of hidden states [N, dim]."""
        return pack_bits((hidden.float() @ self.planes.to(hidden.device)) > 0).cpu()

    def __len__(self) -> int:
        return int(self.tokens.numel())

    def write(self, hidden: torch.Tensor, next_tokens: torch.Tensor, losses: torch.Tensor) -> int:
        """Store the positions whose loss exceeds the threshold; returns how many were stored."""
        surprise = losses.detach().cpu() > self.threshold
        if not bool(surprise.any()):
            return 0
        new_codes = self.code(hidden.detach()[surprise.to(hidden.device)])
        self.codes = torch.cat([self.codes, new_codes])[-self.capacity:]
        self.tokens = torch.cat([self.tokens, next_tokens.detach().cpu()[surprise]])[-self.capacity:]
        return int(surprise.sum())

    def distribution(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory distributions [N, V] for hidden states [N, dim], and which rows had a near neighbour."""
        n = hidden.shape[0]
        probs = torch.zeros(n, self.vocab_size)
        found = torch.zeros(n, dtype=torch.bool)
        if len(self) == 0:
            return probs, found
        dist = hamming(self.code(hidden), self.codes.unsqueeze(0).expand(n, -1, -1))    # [N, M]
        k = min(self.neighbours, dist.shape[1])
        d, idx = torch.topk(dist, k, dim=1, largest=False)
        weights = torch.softmax(-d.float() / self.temperature, dim=1)
        probs.scatter_add_(1, self.tokens[idx], weights)
        found = d[:, 0] <= self.max_distance
        return probs, found

    def mix_log_probs(self, log_probs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """log((1 - mix) * p_model + mix * p_memory) where a near neighbour exists, else unchanged."""
        mem, found = self.distribution(hidden)
        mem = mem.to(log_probs.device)
        mixed = torch.logaddexp(log_probs + torch.log1p(torch.tensor(-self.mix)),
                                torch.log(mem.clamp_min(1e-12)) + torch.log(torch.tensor(self.mix)))
        return torch.where(found.to(log_probs.device)[:, None], mixed, log_probs)
