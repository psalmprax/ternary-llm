"""Training loop: AdamW, warmup then cosine decay, mixed precision on a GPU, periodic held-out loss.

On a GPU with native bf16 (compute capability 8 or more: A100, L4, H100) the forward pass runs
in bf16. Older GPUs (the T4 of Colab's free tier, a V100) run it in fp16 with a gradient
scaler, since bf16 there is emulated and slow.

    python -m ternary_llm.train --preset tiny-ternary-tied --steps 300          # CPU, synthetic text
    python -m ternary_llm.train --preset tiny-fp16 --steps 300 --out run.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from ternary_llm import configs
from ternary_llm.data import batch, byte_tokens, split, synthetic_text
from ternary_llm.model import TernaryConfig, TernaryLM, describe


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def held_out_loss(model: TernaryLM, tokens: torch.Tensor, seq_len: int, batches: int, batch_size: int,
                  device: torch.device, seed: int = 1234) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = batch(tokens, batch_size, seq_len, gen, device)
        with _autocast(device):
            _, loss = model(x, y)
        assert loss is not None
        losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """The forward pass's number format: bf16 where the GPU has it natively, else fp16; none on a CPU."""
    if device.type != "cuda":
        return None
    major, _minor = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _autocast(device: torch.device) -> Any:
    dtype = amp_dtype(device)
    return torch.autocast("cuda", dtype=dtype) if dtype is not None else nullcontext()


def learning_rate(step: int, steps: int, peak: float, warmup: int, floor: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def train(cfg: TernaryConfig, train_tokens: torch.Tensor, val_tokens: torch.Tensor, *, steps: int = 1000,
          batch_size: int = 32, seq_len: int = 256, lr: float = 1e-3, warmup: int = 100,
          weight_decay: float = 0.1, grad_clip: float = 1.0, eval_every: int = 200, eval_batches: int = 20,
          device: torch.device | None = None, seed: int = 0, log: bool = True,
          time_limit: float | None = None) -> tuple[TernaryLM, dict[str, Any]]:
    """Train a model from scratch; returns it with a record of losses and timing."""
    device = device or pick_device()
    torch.manual_seed(seed)
    model = TernaryLM(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "embed" not in n]
    keep = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": keep, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    record: dict[str, Any] = {"config": cfg.to_dict(), "described": describe(cfg), "history": [],
                              "amp_dtype": str(dtype).replace("torch.", "") if dtype is not None else "float32"}
    start = time.time()
    model.train()
    step = 0
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, steps, lr, warmup)
        x, y = batch(train_tokens, batch_size, seq_len, gen, device)
        with _autocast(device):
            _, loss = model(x, y)
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        last = step == steps - 1 or (time_limit is not None and time.time() - start > time_limit)
        if (step + 1) % eval_every == 0 or last:
            val = held_out_loss(model, val_tokens, seq_len, eval_batches, batch_size, device)
            entry = {"step": step + 1, "train_loss": float(loss.detach()), "val_loss": val,
                     "seconds": round(time.time() - start, 1)}
            record["history"].append(entry)
            if log:
                print(json.dumps(entry), flush=True)
        if last:
            break
    record["steps_done"] = step + 1
    record["tokens_seen"] = (step + 1) * batch_size * seq_len
    record["val_loss"] = record["history"][-1]["val_loss"]
    record["seconds"] = round(time.time() - start, 1)
    return model, record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="tiny-ternary-tied", choices=sorted(configs.PRESETS))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    tokens = byte_tokens(synthetic_text())
    train_tokens, val_tokens = split(tokens)
    cfg = configs.PRESETS[args.preset]()
    model, record = train(cfg, train_tokens, val_tokens, steps=args.steps, batch_size=args.batch,
                          seq_len=args.seq, lr=args.lr, warmup=max(1, args.steps // 10),
                          eval_every=max(1, args.steps // 5), device=pick_device(args.device))
    print(json.dumps({k: v for k, v in record.items() if k != "history"}, indent=1))
    if args.out:
        torch.save({"config": cfg.to_dict(), "state": model.state_dict(), "record": record}, args.out)


if __name__ == "__main__":
    main()
