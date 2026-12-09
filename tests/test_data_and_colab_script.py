"""One-pass FineWeb split (with a stand-in stream), batching from int32 tokens, the number format, the Colab script."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from ternary_llm.data import batch, fineweb_split
from ternary_llm.train import amp_dtype

ROOT = Path(__file__).resolve().parents[1]


def _stream(n_docs: int) -> list[dict[str, str]]:
    return [{"text": str(i)} for i in range(n_docs)]


def _encode(text: str) -> list[int]:
    return [int(text)] * 3          # every token of a document carries the document's number


def test_split_holds_out_the_first_documents_and_trains_on_later_ones() -> None:
    train, val = fineweb_split(10, 40, stream=_stream(100), encode=_encode, end_token=None)
    assert len(val) == 10 and len(train) == 40
    assert train.dtype == torch.int32 and val.dtype == torch.int32
    assert int(val.max()) < int(train.min())                  # no document in both, nothing skipped
    assert int(train.min()) == int(val.max()) + 1


def test_split_marks_document_ends_and_says_when_the_stream_runs_out() -> None:
    train, val = fineweb_split(4, 8, stream=_stream(10), encode=_encode, end_token=60000)
    assert 60000 in val.tolist() and 60000 in train.tolist()
    with pytest.raises(ValueError):
        fineweb_split(10, 10_000, stream=_stream(20), encode=_encode)


def test_batches_are_long_even_from_int32_tokens() -> None:
    tokens = torch.arange(1000, dtype=torch.int32)
    x, y = batch(tokens, 4, 16, torch.Generator().manual_seed(0))
    assert x.dtype == torch.long and y.dtype == torch.long and torch.equal(x[:, 1:], y[:, :-1])


def test_the_number_format_is_full_precision_on_a_cpu() -> None:
    assert amp_dtype(torch.device("cpu")) is None


def test_the_colab_script_runs_every_arm_on_the_synthetic_corpus(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import colab_compare

    out = tmp_path / "results.json"
    assert colab_compare.main(["--synthetic", "--tokens-per-arm", "3000", "--budget-mb", "0.25", "--passes", "2",
                               "--seq", "32", "--batch", "8", "--eval-batches", "1", "--out", str(out)]) == 0
    results = json.loads(out.read_text())
    assert set(results["arms"]) == set(colab_compare.ARMS)
    four_bit = results["arms"]["fp16-to-4bit"]
    assert four_bit["total_bytes"] == pytest.approx(four_bit["block_bytes"] + four_bit["other_bytes"])
    assert all(torch.isfinite(torch.tensor(r["val_loss"])) for r in results["arms"].values())
