"""Token streams: a small synthetic corpus for tests on a CPU, and FineWeb-Edu for the real runs.

The synthetic corpus is generated from a small grammar with a fixed seed, so tests need
no download and nothing copyrighted. ``fineweb_tokens`` streams FineWeb-Edu with the
GPT-2 tokenizer; it imports ``datasets`` and ``tiktoken`` only when called.
"""
from __future__ import annotations

import random

import torch

_SUBJECTS = ["the river", "a small engine", "the old clock", "every student", "the red planet", "a quiet city",
             "the wind", "my neighbour", "the second law", "a cold star", "the market", "this protein"]
_VERBS = ["moves", "measures", "changes", "slows", "returns", "grows", "turns", "falls", "holds", "breaks"]
_OBJECTS = ["the light", "its heat", "a simple rule", "the long night", "every number", "the flow of water",
            "a narrow path", "the energy it stores", "what it was given", "a curve of points"]
_ENDINGS = ["before dawn", "after the rain", "when it is cold", "in small steps", "without a sound",
            "as the data show", "at a constant rate", "for a reason", "until it stops", "twice a day"]


def synthetic_text(n_sentences: int = 4000, seed: int = 0) -> str:
    rng = random.Random(seed)
    lines = []
    for i in range(n_sentences):
        s = f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} {rng.choice(_ENDINGS)}."
        if i % 7 == 0:
            s += f" it was {rng.randint(2, 99)} units, then {rng.randint(2, 99)}."
        lines.append(s.capitalize())
    return " ".join(lines)


def byte_tokens(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def split(tokens: torch.Tensor, held_out: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    cut = int(len(tokens) * (1 - held_out))
    return tokens[:cut], tokens[cut:]


def batch(tokens: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator,
          device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows: inputs [B, T] and next-token targets [B, T]."""
    starts = torch.randint(0, len(tokens) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([tokens[s:s + seq_len] for s in starts.tolist()])
    y = torch.stack([tokens[s + 1:s + seq_len + 1] for s in starts.tolist()])
    return x.to(device), y.to(device)


def fineweb_tokens(n_tokens: int, dataset: str = "HuggingFaceFW/fineweb-edu", subset: str = "sample-10BT",
                   skip_documents: int = 0) -> torch.Tensor:
    """About ``n_tokens`` GPT-2 tokens streamed from FineWeb-Edu (needs network, ``datasets``, ``tiktoken``)."""
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    stream = load_dataset(dataset, name=subset, split="train", streaming=True)
    out: list[int] = []
    for i, row in enumerate(stream):
        if i < skip_documents:
            continue
        out.extend(enc.encode_ordinary(row["text"]))
        out.append(enc.eot_token)
        if len(out) >= n_tokens:
            break
    return torch.tensor(out[:n_tokens], dtype=torch.long)
