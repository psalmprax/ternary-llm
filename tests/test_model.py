import pytest
import torch

from ternary_llm import configs
from ternary_llm.model import (
    TernaryConfig,
    TernaryLM,
    block_bytes,
    block_index,
    width_for_budget,
)


def _schedule(cfg: TernaryConfig) -> list[int]:
    return [block_index(cfg, p) for p in range(cfg.n_passes)]


def test_block_schedules():
    assert _schedule(TernaryConfig(n_passes=6)) == [0, 1, 2, 3, 4, 5]
    assert _schedule(TernaryConfig(n_passes=6, n_blocks=3, pattern="tied")) == [0, 0, 1, 1, 2, 2]
    assert _schedule(TernaryConfig(n_passes=6, n_blocks=3, pattern="rotation")) == [0, 1, 2, 0, 1, 2]
    assert _schedule(TernaryConfig(n_passes=6, pattern="loop")) == [0] * 6
    with pytest.raises(ValueError):
        TernaryConfig(n_passes=4, n_blocks=2, pattern="separate")


def test_shared_models_store_fewer_blocks_and_pass_vectors():
    tied = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=4, n_blocks=2, pattern="tied"))
    stack = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=4))
    assert len(tied.blocks) == 2 and len(stack.blocks) == 4
    assert tied.pass_vecs is not None and stack.pass_vecs is None


@pytest.mark.parametrize("pattern,blocks", [("separate", 3), ("tied", 3), ("rotation", 2), ("loop", 1)])
def test_forward_loss_and_causality(pattern, blocks):
    torch.manual_seed(0)
    cfg = TernaryConfig(d_model=64, n_heads=2, n_passes=3 if pattern != "tied" else 3,
                        n_blocks=blocks, pattern=pattern, mtp_heads=2, max_seq_len=64)
    model = TernaryLM(cfg).eval()
    x = torch.randint(0, 256, (2, 20))
    logits, loss = model(x, torch.randint(0, 256, (2, 20)))
    assert logits.shape == (2, 20, 256) and loss is not None and torch.isfinite(loss)
    x2 = x.clone()
    x2[:, 15:] = (x2[:, 15:] + 1) % 256                     # change only the future
    assert torch.allclose(model(x2)[0][:, :15], logits[:, :15], atol=1e-5)


@pytest.mark.parametrize("pattern,blocks", [("separate", 3), ("tied", 3), ("loop", 1)])
def test_cache_gives_the_same_states_as_a_full_pass(pattern, blocks):
    torch.manual_seed(0)
    cfg = TernaryConfig(d_model=64, n_heads=2, n_passes=3, n_blocks=blocks, pattern=pattern, max_seq_len=64)
    model = TernaryLM(cfg).eval()
    x = torch.randint(0, 256, (1, 24))
    with torch.no_grad():
        full = model.hidden(x)
        caches = model.new_cache()
        parts = [model.hidden(x[:, :10], caches), model.hidden(x[:, 10:17], caches)]
        parts += [model.hidden(x[:, t:t + 1], caches) for t in range(17, 24)]
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-4)


def test_equal_budget_widths():
    sets = configs.comparison_set(4.0, vocab_size=1000, n_passes=8, max_seq_len=128)
    budget = 4.0 * 2 ** 20
    for name, cfg in sets.items():
        cost = configs.fp_bytes_at(cfg, 4) if name == "fp16-to-4bit" else block_bytes(cfg)
        assert cost <= budget
    assert sets["ternary-stack"].d_model > sets["fp16-to-4bit"].d_model > sets["fp16-stack"].d_model
    assert sets["ternary-loop"].d_model > sets["ternary-tied"].d_model > sets["ternary-stack"].d_model


def test_width_for_budget_fills_the_budget():
    cfg = width_for_budget(TernaryConfig(n_heads=1, n_passes=4), 2 * 2 ** 20)
    bigger = TernaryConfig(**{**cfg.to_dict(), "d_model": cfg.d_model + 64, "d_ff": None})
    assert block_bytes(cfg) <= 2 * 2 ** 20 < block_bytes(bigger)
