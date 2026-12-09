import torch

from ternary_llm import configs
from ternary_llm.data import byte_tokens, split, synthetic_text
from ternary_llm.evaluate import stored_size
from ternary_llm.model import TernaryConfig, block_weight_count
from ternary_llm.train import train


def _tokens():
    return split(byte_tokens(synthetic_text(1500)))


def test_ternary_and_tied_models_learn_on_a_cpu():
    tr, va = _tokens()
    for cfg in (configs.PRESETS["tiny-ternary"](), configs.PRESETS["tiny-ternary-tied"]()):
        model, record = train(cfg, tr, va, steps=80, batch_size=16, seq_len=64, lr=3e-3, warmup=8,
                              eval_every=80, eval_batches=4, device=torch.device("cpu"), log=False)
        assert record["val_loss"] < 3.2, record["val_loss"]          # uniform over bytes would be 5.55
        size = stored_size(model)
        assert size["block_bytes"] < 2 * block_weight_count(cfg) / 6     # well under a third of 16-bit storage


def test_time_limit_stops_training():
    tr, va = _tokens()
    cfg = TernaryConfig(d_model=64, n_heads=2, n_passes=2, max_seq_len=64)
    _, record = train(cfg, tr, va, steps=10_000, batch_size=8, seq_len=32, eval_every=10_000,
                      eval_batches=1, device=torch.device("cpu"), log=False, time_limit=0.5)
    assert record["steps_done"] < 10_000
