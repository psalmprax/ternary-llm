"""ternary-llm: a bandwidth-first language model with ternary weights.

Parts (each tested on a CPU; the real-text comparison runs in ``notebooks/colab_compare.ipynb``):

* ``bitlinear``: ternary layers trained with straight-through rounding; 2-bit and base-3 packing.
* ``model``: a decoder whose depth is a schedule of passes over stored blocks
  (separate, neighbour-tied AABB, rotation, loop), full-precision residual stream.
* ``sparse_attention``: bit codes over cached keys, XOR + popcount to choose what to read.
* ``decoding``: greedy and self-speculative decoding with multi-token heads.
* ``memory``: a memory written only on surprise, looked up by bit code.
* ``ptq``: the 4-bit round-to-nearest baseline.
"""
from ternary_llm.bitlinear import BitLinear, PackedTernaryLinear, pack_model
from ternary_llm.model import SparseSettings, TernaryConfig, TernaryLM

__all__ = ["BitLinear", "PackedTernaryLinear", "SparseSettings", "TernaryConfig", "TernaryLM", "pack_model"]
__version__ = "0.1.0"
