"""AST-aware Fill-in-the-Middle (FIM) dataset preparation and leakage-free splitting.

Builds canonical ``<fim_prefix>{P}<fim_suffix>{S}<fim_middle>{M}<|endoftext|>``
training triples from real Python source directories, JSONL datasets, or a
small built-in fallback corpus. Uses deterministic hash-based splitting by
source function so train and validation splits never share identical functions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

PY_LANGUAGE = Language(tspython.language())
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"})


def partition_fim(
    code: str,
    prefix_ratio: float = 0.4,
    suffix_ratio: float = 0.3,
) -> dict[str, str]:
    """Split a Python snippet into ``prefix``, ``middle``, and ``suffix`` by line index."""
    lines = code.splitlines(keepends=True)
    if len(lines) < 3:
        return {"prefix": code, "middle": "", "suffix": ""}
    p_idx = max(1, int(len(lines) * prefix_ratio))
    s_idx = max(p_idx + 1, int(len(lines) * (1.0 - suffix_ratio)))
    if s_idx >= len(lines):
        s_idx = len(lines) - 1
    return {
        "prefix": "".join(lines[:p_idx]),
        "middle": "".join(lines[p_idx:s_idx]),
        "suffix": "".join(lines[s_idx:]),
    }


def extract_fim_from_code(
    code: str,
    *,
    source_id: str = "inline",
    prefix_ratio: float = 0.4,
    suffix_ratio: float = 0.3,
    min_lines: int = 4,
) -> list[dict[str, str]]:
    """Extract FIM triples from every top-level/class function using Tree-sitter."""
    parser = Parser(PY_LANGUAGE)
    code_bytes = code.encode("utf-8", errors="replace")
    tree = parser.parse(code_bytes)
    samples: list[dict[str, str]] = []

    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            snippet = code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
            if len(snippet.splitlines()) >= min_lines:
                part = partition_fim(snippet, prefix_ratio=prefix_ratio, suffix_ratio=suffix_ratio)
                if part["middle"].strip():
                    name_n = node.child_by_field_name("name")
                    fn_name = (
                        code_bytes[name_n.start_byte : name_n.end_byte].decode("utf-8", errors="replace")
                        if name_n
                        else "anon"
                    )
                    samples.append(
                        {
                            "source_id": f"{source_id}:{fn_name}",
                            "prefix": part["prefix"],
                            "middle": part["middle"],
                            "suffix": part["suffix"],
                        }
                    )
        stack.extend(node.children)
    return samples


def extract_fim_from_directory(
    directory: str | os.PathLike[str],
    *,
    max_files: int = 200,
    min_lines: int = 4,
) -> list[dict[str, str]]:
    """Extract real AST-scoped FIM triples from Python files in ``directory``."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    samples: list[dict[str, str]] = []
    files_seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fp = (Path(dirpath) / fname).resolve()
            if not fp.is_relative_to(root):
                continue
            rel = fp.relative_to(root).as_posix()
            text = fp.read_text(encoding="utf-8", errors="replace")
            samples.extend(extract_fim_from_code(text, source_id=rel, min_lines=min_lines))
            files_seen += 1
            if files_seen >= max_files:
                return samples
    return samples


def load_fim_jsonl(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Load FIM triples from a JSONL file containing prefix/middle/suffix keys."""
    fp = Path(path)
    samples: list[dict[str, str]] = []
    with fp.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            rec: dict[str, Any] = json.loads(line)
            if not all(k in rec for k in ("prefix", "middle", "suffix")):
                continue
            samples.append(
                {
                    "source_id": str(rec.get("source_id", f"{fp.name}:{idx}")),
                    "prefix": str(rec["prefix"]),
                    "middle": str(rec["middle"]),
                    "suffix": str(rec["suffix"]),
                }
            )
    return samples


def builtin_seed_samples() -> list[dict[str, str]]:
    """Small deterministic seed corpus used only when no external files are supplied."""
    raw_functions = [
        """def quicksort(arr: list[int]) -> list[int]:
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)""",
        """def moving_average(values: list[float], window: int) -> list[float]:
    if not values or window <= 0 or window > len(values):
        return []
    out: list[float] = []
    for i in range(len(values) - window + 1):
        chunk = values[i : i + window]
        out.append(sum(chunk) / float(window))
    return out""",
        """def verify_hmac_tag(secret: bytes, payload: bytes, expected_hex: str) -> bool:
    import hashlib
    import hmac
    digest = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(digest, expected_hex)""",
        """def merge_sorted(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out + a[i:] + b[j:]""",
    ]
    out: list[dict[str, str]] = []
    for idx, code in enumerate(raw_functions):
        out.extend(extract_fim_from_code(code, source_id=f"seed_{idx}", min_lines=4))
    return out


def split_train_val(
    samples: list[dict[str, str]],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministic zero-leakage split keyed by SHA-256 of ``source_id`` and ``seed``."""
    if not samples:
        return [], []
    if len(samples) == 1:
        return samples[:], []
    train: list[dict[str, str]] = []
    val: list[dict[str, str]] = []
    threshold = int(max(0.0, min(0.5, val_ratio)) * 10_000)
    for item in samples:
        key = f"{seed}:{item.get('source_id', '')}:{item['prefix'][:48]}".encode("utf-8")
        bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) % 10_000
        if bucket < threshold:
            val.append(item)
        else:
            train.append(item)
    if not val and len(train) > 1:
        val.append(train.pop())
    if not train and len(val) > 1:
        train.append(val.pop())
    return train, val


def format_fim_example(prefix: str, suffix: str, middle: str) -> tuple[str, str]:
    """Return ``(prompt_part, completion_part)`` with canonical FIM boundary tokens."""
    prompt_part = f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>"
    completion_part = f"{middle}<|endoftext|>"
    return prompt_part, completion_part


def compute_dataset_sha256(samples: list[dict[str, str]]) -> str:
    """Compute a stable SHA-256 fingerprint over sorted FIM samples."""
    canonical = json.dumps(
        sorted((s.get("source_id", ""), s["prefix"], s["suffix"], s["middle"]) for s in samples),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_fim_with_completion_mask(
    tokenizer: Any,
    prefix: str,
    suffix: str,
    middle: str,
    max_length: int = 512,
) -> dict[str, list[int]]:
    """Tokenize one FIM sample with ``labels=-100`` on prompt tokens (completion-only loss)."""
    prompt_part, completion_part = format_fim_example(prefix, suffix, middle)
    prompt_ids: list[int] = tokenizer.encode(prompt_part, add_special_tokens=False)
    comp_ids: list[int] = tokenizer.encode(completion_part, add_special_tokens=False)

    # Preserve completion budget whenever sequence exceeds max_length
    if len(prompt_ids) + len(comp_ids) > max_length:
        if len(comp_ids) >= max_length:
            prompt_ids = []
            comp_ids = comp_ids[:max_length]
        else:
            prompt_budget = max_length - len(comp_ids)
            prompt_ids = prompt_ids[-prompt_budget:]

    input_ids = prompt_ids + comp_ids
    labels = [-100] * len(prompt_ids) + comp_ids[:]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }
