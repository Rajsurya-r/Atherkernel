"""Tests for FIM dataset preparation, label masking, and DoRA vs LoRA smoke training."""

from __future__ import annotations

from pathlib import Path

from train.prepare_fim_data import (
    builtin_seed_samples,
    encode_fim_with_completion_mask,
    extract_fim_from_code,
    partition_fim,
    split_train_val,
)
from train.train_dora_fim import _TinyByteTokenizer, parse_args, train_adapter


def test_fim_partition_and_zero_leakage_split() -> None:
    code = "def demo(x):\n    a = x + 1\n    b = a * 2\n    c = b - 3\n    return c\n"
    part = partition_fim(code)
    assert part["prefix"] + part["middle"] + part["suffix"] == code
    assert part["middle"].strip() != ""

    extracted = extract_fim_from_code(code, source_id="mod.py", min_lines=4)
    assert len(extracted) == 1

    samples = builtin_seed_samples()
    train_a, val_a = split_train_val(samples, val_ratio=0.25, seed=42)
    train_b, val_b = split_train_val(samples, val_ratio=0.25, seed=42)
    assert [s["source_id"] for s in train_a] == [s["source_id"] for s in train_b]
    assert [s["source_id"] for s in val_a] == [s["source_id"] for s in val_b]
    assert {s["source_id"] for s in train_a}.isdisjoint({s["source_id"] for s in val_a})


def test_completion_only_label_masking() -> None:
    tok = _TinyByteTokenizer()
    enc = encode_fim_with_completion_mask(
        tok,
        prefix="def f(x):\n",
        suffix="    return y\n",
        middle="    y = x + 1\n",
        max_length=256,
    )
    assert enc["labels"][0] == -100
    assert -100 in enc["labels"]
    # Completion tail must be unmasked and match input_ids
    unmasked = [(i, lbl) for i, lbl in zip(enc["input_ids"], enc["labels"], strict=True) if lbl != -100]
    assert len(unmasked) > 0
    assert all(i == lbl for i, lbl in unmasked)


def test_dora_vs_lora_smoke_training(tmp_path: Path) -> None:
    lora_manifest = train_adapter(
        parse_args(
            [
                "--method",
                "lora",
                "--output-dir",
                str(tmp_path / "lora_out"),
                "--max-samples",
                "8",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--max-length",
                "128",
                "--device",
                "cpu",
                "--seed",
                "7",
                "--smoke-tiny",
            ]
        )
    )
    dora_manifest = train_adapter(
        parse_args(
            [
                "--method",
                "dora",
                "--output-dir",
                str(tmp_path / "dora_out"),
                "--max-samples",
                "8",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--max-length",
                "128",
                "--device",
                "cpu",
                "--seed",
                "7",
                "--smoke-tiny",
            ]
        )
    )
    assert lora_manifest["parameters"]["magnitude_params"] == 0
    assert dora_manifest["parameters"]["magnitude_params"] > 0
    assert dora_manifest["parameters"]["trainable"] > lora_manifest["parameters"]["trainable"]
    assert dora_manifest["metrics"]["reload_verified"] is True
    assert (tmp_path / "dora_out" / "training_manifest.json").is_file()
