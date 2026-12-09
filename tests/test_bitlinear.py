import torch
import torch.nn.functional as F

from ternary_llm.bitlinear import (
    BitLinear,
    PackedTernaryLinear,
    entropy_bits_per_weight,
    pack_2bit,
    pack_base3,
    pack_model,
    quantize_activations_ste,
    ternary_codes,
    ternary_scale,
    ternary_weight_ste,
    unpack_2bit,
    unpack_base3,
)
from ternary_llm.model import TernaryConfig, TernaryLM


def test_weights_are_ternary_times_a_row_scale():
    torch.manual_seed(0)
    w = torch.randn(7, 13)
    q = ternary_weight_ste(w)
    scale = ternary_scale(w)
    ratio = q / scale
    assert torch.allclose(ratio, ratio.round(), atol=1e-6)
    assert set(ratio.round().unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_straight_through_gradient_reaches_latent_weights():
    torch.manual_seed(0)
    layer = BitLinear(6, 4, act_bits=None)
    x = torch.randn(5, 6)
    layer(x).pow(2).sum().backward()
    # the same loss with the rounded weight as a leaf gives the gradient STE passes through
    leaf = ternary_weight_ste(layer.weight.detach()).clone().requires_grad_(True)
    F.linear(x, leaf).pow(2).sum().backward()
    assert layer.weight.grad is not None
    assert torch.allclose(layer.weight.grad, leaf.grad, atol=1e-6)


def test_activation_rounding_is_close_and_straight_through():
    torch.manual_seed(0)
    x = torch.randn(3, 64, requires_grad=True)
    y = quantize_activations_ste(x, 8)
    assert float((y - x).detach().abs().max()) <= float(x.detach().abs().max()) / 127 * 0.5 + 1e-6
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_packing_round_trips_for_any_length():
    gen = torch.Generator().manual_seed(1)
    for n in (1, 4, 5, 37, 1000, 1003):
        codes = torch.randint(-1, 2, (n,), generator=gen).to(torch.int8)
        assert torch.equal(unpack_2bit(pack_2bit(codes), n), codes)
        assert torch.equal(unpack_base3(pack_base3(codes), n), codes)
        assert pack_2bit(codes).numel() == -(-n // 4)
        assert pack_base3(codes).numel() == -(-n // 5)


def test_packed_layer_matches_training_layer():
    torch.manual_seed(0)
    layer = BitLinear(32, 16, act_bits=8)
    x = torch.randn(4, 32)
    for code in ("2bit", "base3"):
        packed = PackedTernaryLinear.from_bitlinear(layer, code)
        assert torch.allclose(packed(x), layer(x), atol=1e-5)
        assert torch.equal(packed.codes(), ternary_codes(layer.weight))
    assert PackedTernaryLinear.from_bitlinear(layer, "base3").stored_bytes() < \
        PackedTernaryLinear.from_bitlinear(layer, "2bit").stored_bytes()


def test_packing_a_whole_model_keeps_its_outputs():
    torch.manual_seed(0)
    model = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=2, max_seq_len=32)).eval()
    x = torch.randint(0, 256, (1, 12))
    before = model(x)[0]
    pack_model(model)
    assert not any(isinstance(m, BitLinear) for m in model.modules())
    assert torch.allclose(model(x)[0], before, atol=1e-4)


def test_code_entropy_is_at_most_log2_3():
    codes = torch.tensor([-1, 0, 1, 0, 0, 0, 1, -1], dtype=torch.int8)
    assert 0 < entropy_bits_per_weight(codes) <= 1.585
