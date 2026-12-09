import torch

from ternary_llm.data import byte_tokens
from ternary_llm.decoding import greedy, speculative
from ternary_llm.evaluate import stream_loss
from ternary_llm.memory import SurpriseMemory
from ternary_llm.model import TernaryConfig, TernaryLM
from ternary_llm.ptq import quantize_model, quantize_rtn
from ternary_llm.train import train


def test_speculative_decoding_equals_greedy_on_an_untrained_model():
    torch.manual_seed(0)
    model = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=2, mtp_heads=3, max_seq_len=128)).eval()
    prompt = torch.randint(0, 256, (12,)).tolist()
    assert speculative(model, prompt, 40)[0] == greedy(model, prompt, 40)[0]


def test_speculative_decoding_accepts_proposals_on_learnable_text():
    period = byte_tokens("abcdefghij" * 400)
    cfg = TernaryConfig(d_model=96, n_heads=2, n_passes=2, mtp_heads=3, max_seq_len=128)
    model, _ = train(cfg, period, period, steps=150, batch_size=16, seq_len=64, lr=3e-3, warmup=10,
                     eval_every=150, eval_batches=2, device=torch.device("cpu"), log=False)
    prompt = byte_tokens("abcdefghijabcdef").tolist()
    spec, stats = speculative(model, prompt, 60)
    assert spec == greedy(model, prompt, 60)[0]
    assert stats.tokens_per_call > 1.5


def test_surprise_memory_writes_only_surprises_and_lowers_loss_on_a_repeat():
    torch.manual_seed(0)
    model = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=2, max_seq_len=64)).eval()
    block = torch.randint(0, 256, (64 * 4,))
    tokens = torch.cat([block, block, block[:1]])
    memory = SurpriseMemory(64, 256, nbits=128, threshold=3.0)
    assert memory.write(torch.randn(3, 64), torch.tensor([1, 2, 3]), torch.tensor([0.5, 4.0, 1.0])) == 1
    memory = SurpriseMemory(64, 256, nbits=128, threshold=3.0)
    plain = stream_loss(model, tokens, 64)
    with_memory = stream_loss(model, tokens, 64, memory)
    assert with_memory < 0.8 * plain
    assert len(memory) > 0


def test_four_bit_rounding_is_close_and_counted():
    torch.manual_seed(0)
    w = torch.randn(64, 300)
    q = quantize_rtn(w, 4, 128)
    assert float((q - w).abs().max()) <= float(w.abs().max()) / 7 * 0.51 + 1e-6
    model = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=2, ternary=False))
    _, stored = quantize_model(model, 4, 64)
    weights = sum(m.weight.numel() for n, m in model.named_modules() if n.startswith("blocks") and hasattr(m, "weight")
                  and m.weight.dim() == 2)
    assert abs(stored - (weights / 2 + 2 * weights / 64)) < 1e-6
