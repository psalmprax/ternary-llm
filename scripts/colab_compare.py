"""The real-text comparison of ``notebooks/colab_compare.ipynb`` as one script, for a Colab worker or any GPU.

    python scripts/colab_compare.py                                   # the full run: 300M tokens per arm
    python scripts/colab_compare.py --budget-mb 4 --tokens-per-arm 10_000_000   # a short first look
    python scripts/colab_compare.py --synthetic --tokens-per-arm 20_000 --budget-mb 0.05 --passes 2 --seq 64

Five arms whose block weights take the same stored bytes (``configs.comparison_set``) are trained on
the same FineWeb-Edu tokens and scored on held-out documents: ternary blocks stacked, tied in
neighbouring pairs and looped, 16-bit blocks stacked, and 16-bit blocks rounded to 4 bits after
training. Every arm is also scored with its embedding rounded to 8 bits. The results are written
after every arm, so a runtime that ends early leaves what was finished. ``--synthetic`` trains on
the package's small synthetic corpus, for checking the script on a CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ternary_llm import configs  # noqa: E402
from ternary_llm.data import byte_tokens, fineweb_split, split, synthetic_text  # noqa: E402
from ternary_llm.evaluate import stored_size  # noqa: E402
from ternary_llm.model import describe, perplexity  # noqa: E402
from ternary_llm.ptq import quantize_embedding, quantize_model  # noqa: E402
from ternary_llm.train import amp_dtype, held_out_loss, train  # noqa: E402

ARMS = ("ternary-stack", "ternary-tied", "ternary-loop", "fp16-stack", "fp16-to-4bit")


def default_out() -> Path:
    return Path(os.environ.get("BRIDGE_OUTPUTS", ".")) / "colab_results.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget-mb", type=float, default=12.0, help="stored bytes of the block weights")
    parser.add_argument("--passes", type=int, default=12, help="transformer passes per token")
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tokens-per-arm", type=float, default=300e6)
    parser.add_argument("--val-tokens", type=float, default=2e6)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--lr-ternary", type=float, default=1.5e-3)
    parser.add_argument("--lr-fp16", type=float, default=6e-4)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated, from: " + ", ".join(ARMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true", help="the small synthetic corpus, for a CPU check")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        parser.error(f"unknown arms: {unknown}")
    out = args.out or default_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    tokens_per_arm, val_tokens = int(args.tokens_per_arm), int(args.val_tokens)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"device {device} ({gpu}), forward pass in {amp_dtype(device) or torch.float32}", flush=True)

    started = time.time()
    if args.synthetic:
        train_tokens, held = split(byte_tokens(synthetic_text()))
        vocab = 256
    else:
        train_tokens, held = fineweb_split(val_tokens, tokens_per_arm + args.seq + 1)
        vocab = 50257
    print(f"data: {len(train_tokens):,} training and {len(held):,} held-out tokens in {time.time() - started:.0f} s",
          flush=True)

    sets = configs.comparison_set(args.budget_mb, vocab_size=vocab, n_passes=args.passes, max_seq_len=args.seq)
    for name in arms:
        print(f"{name:14s} {describe(sets[name])}", flush=True)
    steps = max(1, tokens_per_arm // (args.batch * args.seq))
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    results: dict[str, object] = {"settings": settings, "device": gpu, "steps_per_arm": steps, "arms": {}}

    for name in arms:
        cfg = sets[name]
        kind = "ternary" if cfg.ternary else "fp16"
        print(f"=== {name}: {describe(cfg)}, {steps} steps", flush=True)
        model, record = train(cfg, train_tokens, held, steps=steps, batch_size=args.batch, seq_len=args.seq,
                              lr=args.lr_ternary if kind == "ternary" else args.lr_fp16,
                              warmup=max(1, min(2000, steps // 20)), eval_every=max(1, steps // 10),
                              eval_batches=args.eval_batches, device=device, seed=args.seed)
        row: dict[str, object] = {"config": describe(cfg), "val_loss": record["val_loss"],
                                  "seconds": record["seconds"], "amp_dtype": record["amp_dtype"],
                                  "history": record["history"], **stored_size(model)}
        if name == "fp16-to-4bit":
            quantized, q_bytes = quantize_model(model, bits=4, group=128)
            row["val_loss_16bit"] = row["val_loss"]
            row["val_loss"] = held_out_loss(quantized, held, args.seq, args.eval_batches, args.batch, device)
            row["block_bytes"] = q_bytes
            row["total_bytes"] = q_bytes + float(row["other_bytes"])  # type: ignore[arg-type]
            model = quantized
        embed8, embed8_bytes = quantize_embedding(model, 8)
        row["val_loss_embed8"] = held_out_loss(embed8, held, args.seq, args.eval_batches, args.batch, device)
        row["embed8_bytes"] = embed8_bytes
        row["perplexity"] = perplexity(float(row["val_loss"]))  # type: ignore[arg-type]
        if device.type == "cuda":
            row["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            torch.cuda.reset_peak_memory_stats()
        results["arms"][name] = row  # type: ignore[index]
        out.write_text(json.dumps(results, indent=1))
        print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
        del model, embed8
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'arm':14s} {'val loss':>9s} {'ppl':>9s} {'embed 8-bit':>12s} {'block MB':>9s}")
    rows = results["arms"]
    assert isinstance(rows, dict)
    for name, r in sorted(rows.items(), key=lambda kv: kv[1]["val_loss"]):
        print(f"{name:14s} {r['val_loss']:9.4f} {r['perplexity']:9.2f} {r['val_loss_embed8']:12.4f} "
              f"{r['block_bytes'] / 2**20:9.2f}")
    print(f"total {time.time() - started:.0f} s; results in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
