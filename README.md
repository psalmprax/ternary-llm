# ternary-llm

A small language model built for **bytes read per token**, the limit on decoding speed for one user on a local machine. Every part is implemented and tested on a CPU. **Nothing has been trained on real text yet:** that is what `notebooks/colab_compare.ipynb` is for.

| Part | Module | What it does |
|---|---|---|
| Ternary weights | `bitlinear.py` | Weights rounded to {-1, 0, +1} × a row scale in every forward pass, trained straight-through (BitNet b1.58 style); inputs to each layer optionally 8-bit. Packing at 2 bits or 1.6 bits (base 3) per weight, and a packed inference layer. |
| Block sharing | `model.py` | Depth is a schedule of passes over stored blocks: `separate`, `tied` (AABB), `rotation` (ABAB) or `loop`. Shared blocks get a learned vector per pass. The residual stream is never rounded. |
| Bit-index attention | `sparse_attention.py` | Each cached key gets a 64-bit code; a new query compares codes by XOR + popcount and reads only the closest keys plus a recent window in full. |
| Multi-token decoding | `model.py`, `decoding.py` | Extra heads predict 2, 3, … tokens ahead; self-speculative decoding verifies them in one pass and gives exactly the greedy output. |
| Surprise memory | `memory.py` | Stores (bit code of the hidden state → next token) only where the model's loss was high; mixes the nearest entries into later predictions (kNN-LM style). |
| 4-bit baseline | `ptq.py` | A 16-bit model rounded to 4 bits per group after training: the practical rival at equal bytes. |
| Equal-bytes configs | `configs.py` | Widens each layout until its block weights take the same stored bytes. |

## Why these choices: the toy study

`research/` holds the study that shaped the design (`REPORT.md`, scripts and the 103-configuration results table). Toy scale: a 32-number state, 8 passes, a random teacher network. Findings:

* **Ternary wins at equal stored bits**, including inside a loop, while the budget is below what 16-bit weights need to copy the task exactly.
* **One looped ternary block is a bad deal.** At the same width it had 2.0–2.5× the error of separate ternary blocks on a pure loop task and needed 5–6× the width to catch up; it repeats its own rounding error. Hence no `loop` by default.
* **Sharing pays only where layers are alike, and then for neighbours.** At equal bits, separate blocks won until about half of the layers' weights were shared. On a teacher whose neighbouring layers were alike, 4 blocks tied as AABBCCDD beat 8 separate blocks by 7 %, and the same 4 blocks in rotation were 36 % worse. Hence the `tied` pattern.
* **Never round the carried state.** With 3-bit activations, rounding the state written back after every pass gave 2.3× the error of keeping it in full precision; here only each layer's input is rounded.
* **Rounding a 16-bit model to ternary after training fails** (error 0.54–0.69 where doing nothing scores 1.22): ternary must be trained in.

## Run

```bash
pip install -e ".[dev]"
pytest -q                                   # 28 tests, about 20 s on 2 CPU cores
python -m ternary_llm.train --preset tiny-ternary-tied --steps 300     # synthetic text, CPU
```

The real comparison (FineWeb-Edu, five arms at equal block bytes, needs a GPU): open `notebooks/colab_compare.ipynb` in Colab, or run `python scripts/colab_compare.py` on any GPU (`--budget-mb 4 --tokens-per-arm 10_000_000` for a short first look; results go to `$BRIDGE_OUTPUTS` or the current folder, written after every arm). On a GPU without native bf16, such as Colab's free T4, training runs in fp16 with a gradient scaler.

## What is not done

* No real-text training: the claim that ternary + tied sharing beats a 16-bit or 4-bit model at equal bytes on language is untested.
* The packed inference layer unpacks to int8 and multiplies; it is a correctness reference, not a fast kernel (bitnet.cpp has fast CPU kernels).
* Bit codes for attention are random (SimHash with the usual transform for inner products); learned codes (HashAttention) rank better.
* Embeddings and the output head stay 16-bit in training. The head is read for every generated token, so for decoding it should be stored at 8 bits or less; the notebook scores every arm with an 8-bit embedding as well.
* The surprise memory has no gate on what it stores. In a system with a referee, only verified results should be written.

Related work: BitNet b1.58 and BitNet b1.58 2B4T (ternary training), Ouro (looped LMs), HashAttention and DeepSeek Sparse Attention (choosing keys cheaply), kNN-LM (memory), multi-token prediction and speculative decoding.
