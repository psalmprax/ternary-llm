"""The practical competitor: a 16-bit model rounded to 4 bits after training (round-to-nearest, per group).

Local models are usually run this way. A fair test of ternary training compares it with
this at the same stored bytes, not with the 16-bit model. Symmetric 4-bit codes
(-8..7) with one fp16 scale per group of ``group`` weights along each row.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from ternary_llm.bitlinear import BitLinear


def quantize_rtn(weight: torch.Tensor, bits: int = 4, group: int = 128) -> torch.Tensor:
    """Round-to-nearest with a scale per group of ``group`` columns; returns the dequantized weight."""
    out_f, in_f = weight.shape
    pad = (-in_f) % group
    w = torch.nn.functional.pad(weight, (0, pad)) if pad else weight
    w = w.reshape(out_f, -1, group)
    levels = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / levels
    q = torch.clamp(torch.round(w / scale), -levels - 1, levels) * scale
    return q.reshape(out_f, -1)[:, :in_f]


def quantize_model(model: nn.Module, bits: int = 4, group: int = 128) -> tuple[nn.Module, float]:
    """A copy of ``model`` with every block linear layer rounded; and those layers' stored bytes."""
    quantized = copy.deepcopy(model)
    total = 0.0
    for name, module in quantized.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, BitLinear) and name.startswith("blocks"):
            with torch.no_grad():
                module.weight.copy_(quantize_rtn(module.weight, bits, group))
            n = module.weight.numel()
            groups = module.weight.shape[0] * -(-module.weight.shape[1] // group)
            total += n * bits / 8 + 2 * groups
    return quantized, total


def quantize_embedding(model: nn.Module, bits: int = 8) -> tuple[nn.Module, float]:
    """A copy with the token embedding (and the output head, when tied) rounded per row; and its stored bytes.

    The head reads the whole embedding matrix for every generated token, so in decoding it
    costs as much bandwidth as the blocks; every arm of a comparison should store it alike.
    """
    quantized = copy.deepcopy(model)
    emb = quantized.embed.weight
    with torch.no_grad():
        levels = 2 ** (bits - 1) - 1
        scale = emb.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / levels
        emb.copy_(torch.clamp(torch.round(emb / scale), -levels - 1, levels) * scale)
    return quantized, emb.numel() * bits / 8 + 2 * emb.shape[0]
