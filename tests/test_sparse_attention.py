import torch

from ternary_llm.decoding import greedy
from ternary_llm.model import SparseSettings, TernaryConfig, TernaryLM
from ternary_llm.sparse_attention import BitIndex, hamming, pack_bits, recall_of_top, sparse_decode_attention


def test_pack_bits_and_hamming():
    bits = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    packed = pack_bits(bits)
    assert packed.tolist() == [[1 + 128, 1 + 2]]
    other = pack_bits(torch.zeros_like(bits))
    assert int(hamming(packed[0], other)[0]) == 4


def test_index_finds_the_keys_a_query_points_at():
    torch.manual_seed(0)
    heads, dim, total = 2, 32, 2000
    keys = torch.randn(heads, total, dim)
    query = torch.randn(heads, dim)
    planted = torch.randint(0, total, (heads, 16))
    for h in range(heads):
        keys[h, planted[h]] = query[h] * 3 + 0.3 * torch.randn(16, dim)      # strongly aligned keys
    index = BitIndex(heads, dim, nbits=128, seed=0)
    index.add(keys)
    assert recall_of_top(query, keys, index, top_k=16, candidates=64) >= 0.9


def test_sparse_attention_is_exact_when_everything_is_selected():
    torch.manual_seed(0)
    keys, values, query = torch.randn(2, 50, 16), torch.randn(2, 50, 16), torch.randn(2, 16)
    index = BitIndex(2, 16, nbits=64)
    index.add(keys)
    out = sparse_decode_attention(query, keys, values, index, top_k=50, window=0)
    weights = torch.softmax(torch.einsum("hd,htd->ht", query, keys) / 4.0, dim=-1)
    assert torch.allclose(out, torch.einsum("ht,htd->hd", weights, values), atol=1e-5)


def test_model_decoding_with_a_full_index_equals_dense_decoding():
    torch.manual_seed(0)
    model = TernaryLM(TernaryConfig(d_model=64, n_heads=2, n_passes=2, max_seq_len=128)).eval()
    prompt = torch.randint(0, 256, (40,)).tolist()
    dense, _ = greedy(model, prompt, 20)
    sparse, _ = greedy(model, prompt, 20, SparseSettings(top_k=128, window=8, nbits=64, min_len=10))
    assert sparse == dense
