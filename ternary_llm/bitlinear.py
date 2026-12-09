"""Ternary linear layers: training with straight-through rounding, and packed storage for inference.

Training (``BitLinear``)
    The layer keeps full-precision latent weights. Every forward pass rounds them to
    {-1, 0, +1} times one scale per output row (the mean absolute value, as in BitNet
    b1.58), and the gradient flows to the latent weights as if no rounding happened
    (straight-through estimator). Optionally the inputs are rounded too, to ``act_bits``
    bits per token (absmax scaling).

    Only the *input* of the layer is rounded. The residual stream of the model is never
    rounded: in the toy loop study a rounded state written back on every pass multiplied
    the error 2.3x at 3 bits, and keeping the full-precision state ("the carry") removed
    most of that. In a transformer the residual stream is exactly that carried state.

Storage (``pack_2bit`` / ``pack_base3`` and ``PackedTernaryLinear``)
    2 bits per weight (4 weights per byte, fast to unpack) or base 3 (5 weights per byte,
    1.6 bits per weight, the closest byte-aligned code to log2(3) = 1.585 bits).
    ``PackedTernaryLinear`` is the inference form: packed codes plus scales. Its matmul
    unpacks to int8 and is a correctness reference, not a fast kernel.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-8


def ternary_scale(weight: torch.Tensor) -> torch.Tensor:
    """One scale per output row: the mean absolute weight of that row."""
    return weight.abs().mean(dim=1, keepdim=True).clamp_min(EPS)


def ternary_codes(weight: torch.Tensor) -> torch.Tensor:
    """The weights rounded to -1, 0, +1 after dividing each row by its scale (int8)."""
    return torch.clamp(torch.round(weight / ternary_scale(weight)), -1, 1).to(torch.int8)


def ternary_weight_ste(weight: torch.Tensor) -> torch.Tensor:
    """Ternary weights in the forward pass, identity gradient in the backward pass."""
    scale = ternary_scale(weight)
    quantized = torch.clamp(torch.round(weight / scale), -1, 1) * scale
    return weight + (quantized - weight).detach()


def quantize_activations_ste(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Round each token's vector to ``bits`` bits (symmetric absmax), straight-through."""
    levels = 2 ** (bits - 1) - 1
    scale = levels / x.abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
    quantized = torch.clamp(torch.round(x * scale), -levels - 1, levels) / scale
    return x + (quantized - x).detach()


class BitLinear(nn.Linear):
    """A linear layer whose weights are ternary in every forward pass.

    ``act_bits=None`` leaves the inputs in full precision; ``act_bits=8`` is BitNet's
    setting. The bias, if any, stays in full precision.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 act_bits: int | None = 8) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits is not None:
            x = quantize_activations_ste(x, self.act_bits)
        return F.linear(x, ternary_weight_ste(self.weight), self.bias)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, act_bits={self.act_bits}"


# ---------------------------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------------------------

def pack_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack ternary codes (-1, 0, 1) four to a byte; the last byte is zero-padded."""
    flat = (codes.reshape(-1).to(torch.int16) + 1).to(torch.uint8)       # 0, 1, 2
    pad = (-flat.numel()) % 4
    if pad:
        flat = torch.cat([flat, torch.ones(pad, dtype=torch.uint8)])      # pad with code for 0
    groups = flat.reshape(-1, 4)
    return (groups[:, 0] | (groups[:, 1] << 2) | (groups[:, 2] << 4) | (groups[:, 3] << 6)).to(torch.uint8)


def unpack_2bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Inverse of ``pack_2bit``: int8 codes, ``numel`` of them."""
    p = packed.to(torch.int16)
    parts = torch.stack([(p >> s) & 3 for s in (0, 2, 4, 6)], dim=1).reshape(-1)
    return (parts[:numel] - 1).to(torch.int8)


_POW3 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16)


def pack_base3(codes: torch.Tensor) -> torch.Tensor:
    """Pack ternary codes five to a byte (3**5 = 243 <= 256): 1.6 bits per weight."""
    flat = codes.reshape(-1).to(torch.int16) + 1                          # 0, 1, 2
    pad = (-flat.numel()) % 5
    if pad:
        flat = torch.cat([flat, torch.ones(pad, dtype=torch.int16)])
    return (flat.reshape(-1, 5) * _POW3).sum(dim=1).to(torch.uint8)


def unpack_base3(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Inverse of ``pack_base3``."""
    value = packed.to(torch.int16)
    digits = []
    for _ in range(5):
        digits.append(value % 3)
        value = torch.div(value, 3, rounding_mode="floor")
    flat = torch.stack(digits, dim=1).reshape(-1)
    return (flat[:numel] - 1).to(torch.int8)


PACKERS = {"2bit": (pack_2bit, unpack_2bit, 2.0), "base3": (pack_base3, unpack_base3, 1.6)}


class PackedTernaryLinear(nn.Module):
    """Inference form of a trained ``BitLinear``: packed ternary codes and one scale per row."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int],
                 bias: torch.Tensor | None, act_bits: int | None, code: str) -> None:
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias_", bias if bias is not None else torch.empty(0))
        self.shape = shape
        self.act_bits = act_bits
        self.code = code
        self._cache: torch.Tensor | None = None

    @classmethod
    def from_bitlinear(cls, layer: BitLinear, code: str = "2bit") -> PackedTernaryLinear:
        pack = PACKERS[code][0]
        with torch.no_grad():
            codes = ternary_codes(layer.weight)
            scale = ternary_scale(layer.weight).squeeze(1).float()
            bias = layer.bias.detach().clone() if layer.bias is not None else None
        return cls(pack(codes), scale, (layer.out_features, layer.in_features), bias, layer.act_bits, code)

    def codes(self) -> torch.Tensor:
        unpack = PACKERS[self.code][1]
        return unpack(self.packed, self.shape[0] * self.shape[1]).reshape(self.shape)

    def stored_bytes(self) -> int:
        """Bytes of the packed codes plus 2 bytes per row for the scale (as fp16)."""
        return int(self.packed.numel()) + 2 * self.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits is not None:
            x = quantize_activations_ste(x, self.act_bits)
        if self._cache is None:
            self._cache = self.codes().to(x.dtype)
        y = F.linear(x, self._cache) * self.scale.to(x.dtype)
        return y + self.bias_.to(x.dtype) if self.bias_.numel() else y


def pack_model(model: nn.Module, code: str = "2bit") -> nn.Module:
    """Replace every ``BitLinear`` in ``model`` (in place) by its packed inference form."""
    for name, child in list(model.named_children()):
        if isinstance(child, BitLinear):
            setattr(model, name, PackedTernaryLinear.from_bitlinear(child, code))
        else:
            pack_model(child, code)
    return model


def bits_per_weight(code: str) -> float:
    return PACKERS[code][2]


def entropy_bits_per_weight(codes: torch.Tensor) -> float:
    """Empirical entropy of the code distribution: the floor for an entropy coder (zeros are common)."""
    counts = torch.bincount((codes.reshape(-1).to(torch.int64) + 1), minlength=3).double()
    probs = counts / counts.sum()
    return float(-sum(p * math.log2(p) for p in probs.tolist() if p > 0))
