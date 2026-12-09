"""Token streams: a small synthetic corpus for tests on a CPU, and FineWeb-Edu for the real runs.

The synthetic corpus is generated from a small grammar with a fixed seed, so tests need
no download and nothing copyrighted. ``fineweb_split`` streams FineWeb-Edu once with the
GPT-2 tokenizer: held-out tokens from the first documents, training tokens from the
documents after them. It imports ``datasets`` and ``tiktoken`` only when called, and keeps
tokens as 16-bit numbers while it reads (300 million tokens as Python integers would need
about 11 GB of memory).
"""
from __future__ import annotations

import random
from array import array
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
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
    x = torch.stack([tokens[s:s + seq_len] for s in starts.tolist()]).long()
    y = torch.stack([tokens[s + 1:s + seq_len + 1] for s in starts.tolist()]).long()
    return x.to(device), y.to(device)


def fineweb_split(val_tokens: int, train_tokens: int, dataset: str = "HuggingFaceFW/fineweb-edu",
                  subset: str = "sample-10BT", stream: Iterable[dict[str, Any]] | None = None,
                  encode: Callable[[str], list[int]] | None = None, end_token: int | None = None,
                  report_every: int = 25_000_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Training and held-out tokens (int32) from one pass over the stream, with no document in both.

    The first documents fill the held-out set; the documents after them fill the training set.
    Nothing is skipped and no document is read twice. ``stream``, ``encode`` and ``end_token``
    default to FineWeb-Edu and the GPT-2 tokenizer (network, ``datasets``, ``tiktoken``). Token ids
    must be below 65,536 (GPT-2's are below 50,257).
    """
    if encode is None:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        encode, end_token = enc.encode_ordinary, enc.eot_token
    if stream is None:
        from datasets import load_dataset

        stream = load_dataset(dataset, name=subset, split="train", streaming=True)
    held, kept = array("H"), array("H")
    target, goal, next_report = held, val_tokens, report_every
    for row in stream:
        ids = encode(row["text"])
        if end_token is not None:
            ids.append(end_token)
        target.extend(ids)
        if target is kept and len(kept) >= next_report:
            print(f"  read {len(kept) / 1e6:.0f}M training tokens", flush=True)
            next_report += report_every
        if len(target) >= goal:
            if target is kept:
                break
            target, goal = kept, train_tokens
    if len(held) < val_tokens or len(kept) < train_tokens:
        raise ValueError(f"the stream ran out: {len(held)} held-out and {len(kept)} training tokens")

    def as_tensor(tokens: array, n: int) -> torch.Tensor:
        return torch.from_numpy(np.frombuffer(tokens, dtype=np.uint16)[:n].astype(np.int32))

    return as_tensor(kept, train_tokens), as_tensor(held, val_tokens)


def fineweb_tokens(n_tokens: int, dataset: str = "HuggingFaceFW/fineweb-edu", subset: str = "sample-10BT",
                   skip_documents: int = 0) -> torch.Tensor:
    """About ``n_tokens`` GPT-2 tokens from FineWeb-Edu. Prefer ``fineweb_split``: skipping documents here
    still downloads and reads every one of them."""
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    stream = load_dataset(dataset, name=subset, split="train", streaming=True)
    out = array("H")
    for i, row in enumerate(stream):
        if i < skip_documents:
            continue
        out.extend(enc.encode_ordinary(row["text"]))
        out.append(enc.eot_token)
        if len(out) >= n_tokens:
            break
    return torch.from_numpy(np.frombuffer(out, dtype=np.uint16)[:n_tokens].astype(np.int32))
