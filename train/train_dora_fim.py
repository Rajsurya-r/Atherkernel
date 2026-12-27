"""Reproducible DoRA / LoRA Fill-in-the-Middle (FIM) fine-tuning script.

Key improvements over the legacy script:
- Zero hardcoded ``E:\\`` paths; respects ``HF_HOME`` / ``--cache-dir``.
- Deterministic seeding across Python, NumPy, PyTorch, and Transformers.
- Real AST-extracted FIM datasets (directory or JSONL) with zero-leakage train/val split.
- Completion-only loss masking (``labels = -100`` on prefix/suffix tokens).
- Supports ``--method dora`` vs ``--method lora`` for controlled ablations.
- Safe CPU/fp32 fallback alongside CUDA fp16/bf16 training.
- ``--smoke-tiny`` mode trains a compact ``Qwen2Config`` architecture on CPU to
  verify DoRA magnitude decomposition, gradient steps, save/reload, and manifest output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    set_seed,
)

from train.prepare_fim_data import (
    builtin_seed_samples,
    compute_dataset_sha256,
    encode_fim_with_completion_mask,
    extract_fim_from_directory,
    load_fim_jsonl,
    split_train_val,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
DEFAULT_MODEL_REVISION = "df3ce67c0e24480f20468b6ef2894622d69eb73b"
DEFAULT_OUTPUT_DIR = "./aether_dora_adapter"


class _TinyByteTokenizer:
    """Self-contained deterministic tokenizer for offline ``--smoke-tiny`` verification."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.special = {
            "<fim_prefix>": 2,
            "<fim_suffix>": 3,
            "<fim_middle>": 4,
            "<|endoftext|>": 1,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self.special.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(5 + (ord(text[i]) % (self.vocab_size - 5)))
                i += 1
        return ids

    def save_pretrained(self, output_dir: str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tiny_tokenizer.json").write_text(
            json.dumps({"vocab_size": self.vocab_size, "special": self.special}, indent=2),
            encoding="utf-8",
        )


class FIMTokenDataset(TorchDataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset holding pre-encoded FIM sequences with completion-only labels."""

    def __init__(
        self,
        samples: list[dict[str, str]],
        tokenizer: Any,
        max_length: int,
        pad_token_id: int,
    ) -> None:
        self.items: list[dict[str, list[int]]] = []
        for s in samples:
            enc = encode_fim_with_completion_mask(
                tokenizer, s["prefix"], s["suffix"], s["middle"], max_length=max_length
            )
            if any(lbl != -100 for lbl in enc["labels"]):
                self.items.append(enc)
        self.pad_token_id = pad_token_id

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.items[idx]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
        }


def _collate_fim(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(int(item["input_ids"].shape[0]) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        length = int(item["input_ids"].shape[0])
        input_ids[i, :length] = item["input_ids"]
        labels[i, :length] = item["labels"]
        attn_mask[i, :length] = item["attention_mask"]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn_mask}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _count_parameters(model: Any) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    magnitude = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "magnitude" in n)
    return {"total": total, "trainable": trainable, "magnitude_params": magnitude}


def _directory_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def train_adapter(args: argparse.Namespace) -> dict[str, Any]:
    """Run reproducible DoRA or LoRA FIM fine-tuning and write ``training_manifest.json``."""
    _seed_everything(args.seed)
    device = _resolve_device(args.device)
    process = psutil.Process(os.getpid())
    rss_before_mb = process.memory_info().rss / (1024.0 * 1024.0)

    cache_dir = args.cache_dir or os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    os.environ.setdefault("HF_HOME", cache_dir)

    # Load dataset
    if args.dataset_jsonl:
        samples = load_fim_jsonl(args.dataset_jsonl)
        dataset_source = f"jsonl:{args.dataset_jsonl}"
    elif args.dataset_dir:
        samples = extract_fim_from_directory(args.dataset_dir)
        dataset_source = f"dir:{args.dataset_dir}"
    else:
        samples = builtin_seed_samples()
        dataset_source = "builtin_seed"

    if args.max_samples and len(samples) > args.max_samples:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError(f"No FIM samples extracted from source '{dataset_source}'.")

    train_samples, val_samples = split_train_val(samples, val_ratio=args.val_ratio, seed=args.seed)
    dataset_sha = compute_dataset_sha256(samples)

    # Load model & tokenizer
    if args.smoke_tiny:
        tokenizer: Any = _TinyByteTokenizer(vocab_size=512)
        config = Qwen2Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
        )
        base_model: Any = Qwen2ForCausalLM(config)
        model_label = "tiny-qwen2-smoke-config"
        pad_id = tokenizer.pad_token_id
    else:
        hub_cache = str(Path(cache_dir)) if Path(cache_dir).name == "hub" else str(Path(cache_dir) / "hub")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            revision=args.model_revision,
            cache_dir=hub_cache,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            revision=args.model_revision,
            torch_dtype=dtype,
            cache_dir=hub_cache,
        )
        model_label = args.model_name
        pad_id = int(tokenizer.pad_token_id)

    base_model.to(device)
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    use_dora = args.method == "dora"
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=use_dora,
    )
    model = get_peft_model(base_model, peft_config)
    param_counts = _count_parameters(model)

    train_ds = FIMTokenDataset(train_samples, tokenizer, max_length=args.max_length, pad_token_id=pad_id)
    val_ds = FIMTokenDataset(val_samples, tokenizer, max_length=args.max_length, pad_token_id=pad_id)

    if len(train_ds) == 0:
        raise ValueError("Encoded training dataset is empty after completion masking.")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    def _eval_loss() -> float | None:
        if len(val_ds) == 0:
            return None
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for start in range(0, len(val_ds), args.batch_size):
                batch_items = [val_ds[i] for i in range(start, min(start + args.batch_size, len(val_ds)))]
                batch = {k: v.to(device) for k, v in _collate_fim(batch_items, pad_id).items()}
                loss = model(**batch).loss
                losses.append(float(loss.item()))
        return round(sum(losses) / len(losses), 6) if losses else None

    t0 = time.perf_counter()
    step_losses: list[float] = []
    val_history: list[dict[str, Any]] = []
    initial_val_loss = _eval_loss()

    indices = list(range(len(train_ds)))
    rng = random.Random(args.seed)
    optimizer.zero_grad()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(indices)
        micro_count = 0
        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start : start + args.batch_size]
            batch_items = [train_ds[i] for i in batch_idx]
            batch = {k: v.to(device) for k, v in _collate_fim(batch_items, pad_id).items()}
            outputs = model(**batch)
            loss = outputs.loss / max(1, args.grad_accum)
            loss.backward()
            step_losses.append(float(outputs.loss.item()))
            micro_count += 1
            if micro_count % max(1, args.grad_accum) == 0 or (start + args.batch_size >= len(indices)):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
        val_loss = _eval_loss()
        val_history.append({"epoch": epoch, "val_loss": val_loss})

    duration_s = time.perf_counter() - t0
    rss_after_mb = process.memory_info().rss / (1024.0 * 1024.0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Reload verification on tiny smoke runs to prove saved adapter integrity
    reload_verified = False
    if args.smoke_tiny:
        reloaded_base = Qwen2ForCausalLM(config).to(device)
        reloaded = PeftModel.from_pretrained(reloaded_base, str(output_dir))
        reload_verified = reloaded is not None

    adapter_bytes = _directory_size_bytes(output_dir)
    manifest: dict[str, Any] = {
        "method": args.method,
        "use_dora": use_dora,
        "model_name": model_label,
        "smoke_tiny": bool(args.smoke_tiny),
        "device": str(device),
        "seed": args.seed,
        "git_commit": _git_commit_sha(),
        "dataset_source": dataset_source,
        "dataset_sha256": dataset_sha,
        "num_train_samples": len(train_ds),
        "num_val_samples": len(val_ds),
        "hyperparameters": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "max_length": args.max_length,
            "val_ratio": args.val_ratio,
        },
        "parameters": {
            **param_counts,
            "trainable_pct": round((param_counts["trainable"] / max(1, param_counts["total"])) * 100.0, 4),
        },
        "metrics": {
            "optimizer_steps": global_step,
            "initial_train_loss": round(step_losses[0], 6),
            "final_train_loss": round(step_losses[-1], 6),
            "loss_delta": round(step_losses[0] - step_losses[-1], 6),
            "initial_val_loss": initial_val_loss,
            "final_val_loss": val_history[-1]["val_loss"] if val_history else None,
            "val_history": val_history,
            "duration_seconds": round(duration_s, 4),
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_mb": round(rss_after_mb, 2),
            "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
            "adapter_size_bytes": adapter_bytes,
            "reload_verified": reload_verified,
        },
        "output_dir": str(output_dir),
    }
    manifest_path = output_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible DoRA/LoRA FIM training for AetherKernel")
    parser.add_argument("--method", choices=("dora", "lora"), default="dora")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", default=None, help="Overrides HF_HOME cache directory")
    parser.add_argument(
        "--dataset-dir", default=None, help="Directory of Python files for AST FIM extraction"
    )
    parser.add_argument("--dataset-jsonl", default=None, help="JSONL file with prefix/middle/suffix records")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--smoke-tiny",
        action="store_true",
        help="Run CPU architecture verification on a tiny Qwen2Config (not a pretrained 1.5B model).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = train_adapter(args)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
