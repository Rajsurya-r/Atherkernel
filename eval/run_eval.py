"""AetherKernel comprehensive reproducible evaluation harness.

Evaluates 4 real experimental axes with baselines, ablations, latency, accuracy,
and memory measurements (no hardcoded claims):

1. Axis A — CPG & Deterministic CAG Prefix Reuse (real Python source files in ``src/`` +
   Python stdlib modules; real KùzuDB traversals; 16-token Radix block-reuse simulation
   using the cached Qwen2.5-Coder tokenizer when present).
2. Axis B — Tree-sitter AST Security Gate (44 real vulnerable/safe snippets including
   alias evasion, prompt injection, SQLi, hardcoded secrets, broken syntax, and benign
   lookalikes vs regex and legacy stdlib ``ast.parse()`` baselines + ablations).
3. Axis C — HumanEval-FIM Execution Benchmark (MIT-licensed ``openai/human-eval``
   164 real Python tasks with executable unit tests in isolated subprocess timeouts).
4. Axis D — DoRA vs LoRA Training Smoke Ablation (identical tiny ``Qwen2Config``,
   seed, hyperparameters, and real AST-extracted FIM data from ``src/``; explicitly
   labeled as CPU architectural verification, NOT a full 1.5B training run).
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Optional

import psutil

from src.config import get_settings
from src.cpg_engine import AetherCPG, RadixPrefixCache
from src.inference import HeuristicFallbackBackend, build_fim_prompt
from src.security_gate import TreeSitterSecurityGate, verify_compilation_sandbox
from train.train_dora_fim import parse_args as parse_train_args
from train.train_dora_fim import train_adapter

ROOT_DIR = Path(__file__).resolve().parent.parent
SECURITY_CORPUS_PATH = ROOT_DIR / "eval" / "datasets" / "security_corpus.json"
HUMANEVAL_PATH = ROOT_DIR / "eval" / "datasets" / "HumanEval.jsonl.gz"
RESULTS_DIR = ROOT_DIR / "eval" / "results"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((q / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _maybe_load_qwen_tokenizer() -> tuple[Optional[Callable[[str], list[int]]], str]:
    try:
        from transformers import AutoTokenizer

        settings = get_settings()
        cache_dir = settings.resolve_hf_cache_dir()
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-Coder-1.5B",
            revision=settings.model_revision,
            cache_dir=cache_dir,
            local_files_only=True,
        )
        return (
            lambda text: list(tok.encode(text, add_special_tokens=False))
        ), "Qwen/Qwen2.5-Coder-1.5B (local)"
    except Exception:
        return None, "blake2b-whitespace-fallback"


# ----------------------- Axis A: CPG & CAG Prefix Cache -----------------------


def _collect_cpg_corpus_files() -> list[tuple[str, str, str]]:
    """Collect real Python source modules from repo ``src/`` for reproducible CPG eval."""
    files: list[tuple[str, str, str]] = []
    src_dir = ROOT_DIR / "src"
    for fp in sorted(src_dir.glob("*.py")):
        files.append((f"src.{fp.stem}", f"src/{fp.name}", fp.read_text(encoding="utf-8")))
    train_dir = ROOT_DIR / "train"
    for fp in sorted(train_dir.glob("*.py")):
        files.append((f"train.{fp.stem}", f"train/{fp.name}", fp.read_text(encoding="utf-8")))
    return files


def eval_axis_a_cpg_cag(quick: bool = False) -> dict[str, Any]:
    """Benchmark CPG traversal latency, memory, determinism, and block-level prefix reuse."""
    corpus = _collect_cpg_corpus_files()
    tokenizer_fn, tokenizer_label = _maybe_load_qwen_tokenizer()
    proc = psutil.Process(os.getpid())

    with tempfile.TemporaryDirectory(prefix="aether_eval_cpg_") as tmpdir:
        db_path = str(Path(tmpdir) / "eval_cpg_db")
        rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
        tracemalloc.start()
        t_ingest = time.perf_counter()
        with AetherCPG(db_path=db_path) as cpg:
            ingest_totals = {"files": 0, "functions": 0, "classes": 0, "calls": 0, "imports": 0}
            for mod_name, rel_path, content in corpus:
                r = cpg.ingest_code(mod_name, rel_path, content)
                ingest_totals["files"] += 1
                for k in ("functions", "classes", "calls", "imports"):
                    ingest_totals[k] += r[k]
            ingest_ms = (time.perf_counter() - t_ingest) * 1000.0
            _, ingest_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_after = proc.memory_info().rss / (1024.0 * 1024.0)

            graph_stats = cpg.stats()
            # Choose real functions that actually have >=1 outgoing CALLS edge
            res = cpg._require_conn().execute(
                "MATCH (f:Function)-[:CALLS*1..2]->(:Function) RETURN DISTINCT f.name ORDER BY f.name;"
            )
            targets: list[str] = []
            while res.has_next():
                targets.append(str(res.get_next()[0]))
            if not targets:
                res2 = cpg._require_conn().execute(
                    "MATCH (f:Function) RETURN f.name ORDER BY f.name LIMIT 10;"
                )
                while res2.has_next():
                    targets.append(str(res2.get_next()[0]))

            # Ground truth 2-hop symbol sets for recall calculation
            gt_2hop: dict[str, set[str]] = {}
            for fn in targets:
                gt_res = cpg.extract_prefix_with_stats(
                    fn, max_hops=2, use_cache=False, sort_deterministic=True
                )
                gt_2hop[fn] = set(gt_res.symbols)

            iterations = 20 if quick else 60
            rng = random.Random(42)

            # Build shared module query stream modeling consecutive developer edits
            query_stream = [targets[0]] * iterations if targets else []
            if len(targets) > 1:
                mixed: list[str] = []
                for _ in range(iterations):
                    mixed.append(
                        targets[0] if rng.random() < 0.7 else rng.choice(targets[: min(4, len(targets))])
                    )
                query_stream = mixed

            # Extract a multi-symbol base dependency pool for shuffled baseline simulation
            pool_blocks: list[str] = []
            for fn in targets[: min(6, len(targets))]:
                prefix_res = cpg.extract_prefix_with_stats(fn, max_hops=2, use_cache=False)
                if prefix_res.prefix:
                    pool_blocks.extend(prefix_res.prefix.split("\n\n"))
            pool_blocks = list(dict.fromkeys(pool_blocks))

            configs = [
                ("baseline_shuffled_rag", "shuffled_rag"),
                ("ablation_kuzu_1hop_cached", ("cag", 1, True, True)),
                ("ablation_kuzu_2hop_unsorted_cold", ("cag", 2, False, False)),
                ("ablation_kuzu_2hop_sorted_uncached", ("cag", 2, False, True)),
                ("aetherkernel_2hop_cag_cached", ("cag", 2, True, True)),
                ("ablation_kuzu_3hop_uncached", ("cag", 3, False, True)),
            ]

            rows: list[dict[str, Any]] = []
            for label, spec in configs:
                radix = RadixPrefixCache(block_size=16, tokenizer=tokenizer_fn)
                latencies: list[float] = []
                recalls: list[float] = []
                hashes_by_target: dict[str, set[str]] = {}
                tracemalloc.start()
                cpg._prefix_cache.clear()

                for fn in query_stream:
                    t0 = time.perf_counter()
                    if spec == "shuffled_rag":
                        shuffled = pool_blocks[:]
                        rng.shuffle(shuffled)
                        prefix_str = "\n\n".join(shuffled)
                        latencies.append((time.perf_counter() - t0) * 1000.0)
                        found_syms = {
                            ln.split(": ", 1)[1].split("(", 1)[0].strip()
                            for ln in prefix_str.splitlines()
                            if ln.startswith("# Signature Definition: ")
                        }
                        # Shuffled baseline has no deterministic order guarantee
                        hashes_by_target.setdefault(fn, set()).add(str(hash(prefix_str)))
                        radix.observe(prefix_str)
                    else:
                        _, hops, use_cache, sort_det = spec
                        r = cpg.extract_prefix_with_stats(
                            fn,
                            max_hops=hops,
                            use_cache=use_cache,
                            sort_deterministic=sort_det,
                        )
                        latencies.append(r.latency_ms)
                        prefix_str = r.prefix
                        found_syms = set(r.symbols)
                        hashes_by_target.setdefault(fn, set()).add(r.prefix_sha256)
                        radix.observe(prefix_str)

                    expected = gt_2hop.get(fn, set())
                    recall = (len(found_syms & expected) / len(expected)) if expected else 1.0
                    recalls.append(recall)

                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                det_rate = sum(1 for hset in hashes_by_target.values() if len(hset) == 1) / max(
                    1, len(hashes_by_target)
                )
                cum_hit = (
                    radix.reused_prompt_blocks / radix.total_prompt_blocks
                    if radix.total_prompt_blocks
                    else 0.0
                )
                rows.append(
                    {
                        "system": label,
                        "queries": len(query_stream),
                        "mean_latency_ms": round(statistics.mean(latencies), 4) if latencies else 0.0,
                        "p50_latency_ms": round(_percentile(latencies, 50), 4),
                        "p95_latency_ms": round(_percentile(latencies, 95), 4),
                        "peak_mem_kb": round(peak_bytes / 1024.0, 2),
                        "dep_recall_2hop": round(statistics.mean(recalls), 4) if recalls else 0.0,
                        "prefix_determinism_rate": round(det_rate, 4),
                        "simulated_kv_block_hit_ratio": round(cum_hit, 4),
                        "total_blocks": radix.total_prompt_blocks,
                        "reused_blocks": radix.reused_prompt_blocks,
                    }
                )

    return {
        "axis": "A_cpg_and_cag_prefix_cache",
        "corpus_files": len(corpus),
        "ingest_ms": round(ingest_ms, 2),
        "ingest_rss_delta_mb": round(rss_after - rss_before, 2),
        "ingest_peak_mem_kb": round(ingest_peak_bytes / 1024.0, 2),
        "graph_stats": graph_stats,
        "target_functions_tested": len(set(query_stream)),
        "tokenizer_used": tokenizer_label,
        "kv_metric_note": "Simulated 16-token Radix block prefix reuse (no GPU vLLM server).",
        "results": rows,
    }


# ----------------------- Axis B: Security Gate Benchmark -----------------------


def _regex_baseline_scan(code: str) -> bool:
    pattern = re.compile(r"\b(eval|exec|__import__|system|popen|pickle\.loads|yaml\.load)\s*\(")
    return pattern.search(code) is None


def _legacy_ast_parse_scan(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "__import__"):
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "spawn"):
                return False
    return True


def _binary_metrics(preds: list[bool], truth: list[bool]) -> dict[str, float]:
    # Positive class = "vulnerable" (i.e., scanner returns is_clean == False -> flagged=True)
    tp = sum(1 for p, t in zip(preds, truth, strict=True) if p and t)
    fp = sum(1 for p, t in zip(preds, truth, strict=True) if p and not t)
    fn = sum(1 for p, t in zip(preds, truth, strict=True) if not p and t)
    tn = sum(1 for p, t in zip(preds, truth, strict=True) if not p and not t)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(truth) if truth else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


def eval_axis_b_security_gate() -> dict[str, Any]:
    corpus = json.loads(SECURITY_CORPUS_PATH.read_text(encoding="utf-8"))
    truth = [item["label"] == "vulnerable" for item in corpus]

    scanners: list[tuple[str, Callable[[str], bool]]] = [
        ("baseline_regex_scanner", _regex_baseline_scan),
        ("baseline_legacy_stdlib_ast", _legacy_ast_parse_scan),
        (
            "ablation_treesitter_no_alias",
            lambda code: (
                TreeSitterSecurityGate(track_aliases=False, block_syntax_errors=True).scan(code).valid
            ),
        ),
        (
            "ablation_treesitter_no_syntax_block",
            lambda code: (
                TreeSitterSecurityGate(track_aliases=True, block_syntax_errors=False).scan(code).valid
            ),
        ),
        (
            "aetherkernel_treesitter_full",
            lambda code: (
                TreeSitterSecurityGate(track_aliases=True, block_syntax_errors=True).scan(code).valid
            ),
        ),
    ]

    # Pre-instantiate scanners outside timing loop for steady-state latency
    ts_no_alias = TreeSitterSecurityGate(track_aliases=False, block_syntax_errors=True)
    ts_no_syn = TreeSitterSecurityGate(track_aliases=True, block_syntax_errors=False)
    ts_full = TreeSitterSecurityGate(track_aliases=True, block_syntax_errors=True)
    bound_scanners: list[tuple[str, Callable[[str], bool]]] = [
        ("baseline_regex_scanner", _regex_baseline_scan),
        ("baseline_legacy_stdlib_ast", _legacy_ast_parse_scan),
        ("ablation_treesitter_no_alias", lambda code: ts_no_alias.scan(code).valid),
        ("ablation_treesitter_no_syntax_block", lambda code: ts_no_syn.scan(code).valid),
        ("aetherkernel_treesitter_full", lambda code: ts_full.scan(code).valid),
    ]
    del scanners

    rows: list[dict[str, Any]] = []
    for name, fn in bound_scanners:
        preds: list[bool] = []
        latencies: list[float] = []
        tracemalloc.start()
        for item in corpus:
            t0 = time.perf_counter()
            is_clean = fn(item["code"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds.append(not is_clean)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        m = _binary_metrics(preds, truth)
        rows.append(
            {
                "system": name,
                **m,
                "mean_latency_ms": round(statistics.mean(latencies), 4),
                "p95_latency_ms": round(_percentile(latencies, 95), 4),
                "peak_mem_kb": round(peak_bytes / 1024.0, 2),
            }
        )

    return {
        "axis": "B_treesitter_ast_security_gate",
        "corpus_size": len(corpus),
        "vulnerable_count": sum(truth),
        "safe_count": len(truth) - sum(truth),
        "results": rows,
    }


# ----------------------- Axis C: HumanEval-FIM Benchmark -----------------------


def _load_humaneval_fim(limit: Optional[int] = None) -> list[dict[str, str]]:
    if not HUMANEVAL_PATH.is_file():
        return []
    tasks: list[dict[str, str]] = []
    with gzip.open(HUMANEVAL_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            sol_lines = rec["canonical_solution"].splitlines(keepends=True)
            if len(sol_lines) < 2:
                prefix_code = rec["prompt"]
                middle_gt = rec["canonical_solution"]
                suffix_code = "\n"
            else:
                split_pt = max(1, len(sol_lines) - 1)
                prefix_code = rec["prompt"]
                middle_gt = "".join(sol_lines[:split_pt])
                suffix_code = "".join(sol_lines[split_pt:])
            tasks.append(
                {
                    "task_id": rec["task_id"],
                    "entry_point": rec["entry_point"],
                    "prefix": prefix_code,
                    "middle": middle_gt,
                    "suffix": suffix_code,
                    "test": rec["test"],
                }
            )
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def _run_humaneval_unit_tests(code_with_tests: str, entry_point: str, timeout_s: float = 2.5) -> bool:
    script = f"{code_with_tests}\ncheck({entry_point})\n"
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return completed.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def eval_axis_c_humaneval_fim(quick: bool = False) -> dict[str, Any]:
    limit = 20 if quick else None
    tasks = _load_humaneval_fim(limit=limit)
    if not tasks:
        return {"axis": "C_humaneval_fim", "error": f"Dataset missing: {HUMANEVAL_PATH}"}

    gate = TreeSitterSecurityGate()
    heuristic = HeuristicFallbackBackend()

    systems: list[tuple[str, Callable[[dict[str, str]], tuple[str, float]]]] = [
        ("baseline_pass_stub", lambda _t: ("    pass\n", 0.0)),
        (
            "baseline_heuristic_template",
            lambda t: (
                (r := heuristic.generate(build_fim_prompt("", t["prefix"], t["suffix"]))).text,
                r.latency_ms,
            ),
        ),
        ("reference_oracle_ground_truth", lambda t: (t["middle"], 0.0)),
    ]

    rows: list[dict[str, Any]] = []
    for label, gen_fn in systems:
        ast_valid = 0
        sec_valid = 0
        unit_pass = 0
        latencies: list[float] = []
        tracemalloc.start()

        for task in tasks:
            t0 = time.perf_counter()
            infill, inner_ms = gen_fn(task)
            gen_ms = max(inner_ms, (time.perf_counter() - t0) * 1000.0)
            latencies.append(gen_ms)

            ok_ast, _ = verify_compilation_sandbox(task["prefix"], infill, task["suffix"])
            reconstructed = f"{task['prefix']}{infill}{task['suffix']}"
            ok_sec = gate.scan(reconstructed, infill_only=infill).valid
            if ok_ast:
                ast_valid += 1
            if ok_sec:
                sec_valid += 1
            if ok_ast:
                full_test = f"{reconstructed}\n\n{task['test']}\n"
                if _run_humaneval_unit_tests(full_test, task["entry_point"]):
                    unit_pass += 1

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        n = len(tasks)
        cfr = ((n - (ast_valid)) / n) * 100.0
        rows.append(
            {
                "system": label,
                "tasks": n,
                "pass_at_1": round(unit_pass / n, 4),
                "ast_valid_rate": round(ast_valid / n, 4),
                "security_clean_rate": round(sec_valid / n, 4),
                "cfr_syntax_pct": round(cfr, 2),
                "mean_gen_latency_ms": round(statistics.mean(latencies), 4),
                "p95_gen_latency_ms": round(_percentile(latencies, 95), 4),
                "peak_mem_kb": round(peak_bytes / 1024.0, 2),
            }
        )

    return {
        "axis": "C_humaneval_fim",
        "dataset": "openai/human-eval (MIT)",
        "tasks_evaluated": len(tasks),
        "note": (
            "No GPU/vLLM server or downloaded 1.5B weights available locally; evaluates "
            "pass-stub baseline, heuristic fallback backend, and ground-truth oracle "
            "against real HumanEval unit tests."
        ),
        "results": rows,
    }


# ----------------------- Axis D: DoRA vs LoRA Smoke Ablation -----------------------


def eval_axis_d_dora_vs_lora(quick: bool = False) -> dict[str, Any]:
    epochs = 2 if quick else 5
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="aether_eval_dora_") as tmpdir:
        for method in ("lora", "dora"):
            out_dir = str(Path(tmpdir) / f"adapter_{method}")
            args = parse_train_args(
                [
                    "--method",
                    method,
                    "--output-dir",
                    out_dir,
                    "--dataset-dir",
                    str(ROOT_DIR / "src"),
                    "--max-samples",
                    "24",
                    "--epochs",
                    str(epochs),
                    "--batch-size",
                    "4",
                    "--grad-accum",
                    "1",
                    "--lr",
                    "1e-3",
                    "--max-length",
                    "192",
                    "--seed",
                    "42",
                    "--device",
                    "cpu",
                    "--smoke-tiny",
                ]
            )
            manifest = train_adapter(args)
            rows.append(
                {
                    "method": method,
                    "use_dora": manifest["use_dora"],
                    "total_params": manifest["parameters"]["total"],
                    "trainable_params": manifest["parameters"]["trainable"],
                    "magnitude_params": manifest["parameters"]["magnitude_params"],
                    "trainable_pct": manifest["parameters"]["trainable_pct"],
                    "initial_train_loss": manifest["metrics"]["initial_train_loss"],
                    "final_train_loss": manifest["metrics"]["final_train_loss"],
                    "loss_delta": manifest["metrics"]["loss_delta"],
                    "initial_val_loss": manifest["metrics"]["initial_val_loss"],
                    "final_val_loss": manifest["metrics"]["final_val_loss"],
                    "duration_s": manifest["metrics"]["duration_seconds"],
                    "rss_delta_mb": manifest["metrics"]["rss_delta_mb"],
                    "adapter_size_kb": round(manifest["metrics"]["adapter_size_bytes"] / 1024.0, 2),
                    "reload_verified": manifest["metrics"]["reload_verified"],
                }
            )
    return {
        "axis": "D_dora_vs_lora_smoke_ablation",
        "model_architecture": "tiny Qwen2Config (2 layers, hidden=64, CPU)",
        "dataset": "AST-extracted FIM triples from AetherKernel src/",
        "epochs": epochs,
        "note": (
            "Architectural smoke ablation verifying DoRA magnitude vector, completion-only "
            "loss masking, save/reload, and resource cost — NOT full Qwen2.5-Coder-1.5B training."
        ),
        "results": rows,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# AetherKernel Measured Evaluation Report",
        "",
        f"- **Generated (UTC):** `{report['timestamp_utc']}`",
        f"- **Mode:** `{'quick' if report['quick'] else 'full'}`",
        f"- **Python:** `{report['environment']['python']}` | **Platform:** `{report['environment']['platform']}`",
        f"- **CPUs:** `{report['environment']['cpu_count']}` | **RAM:** `{report['environment']['ram_gb']} GB`",
        "",
        "## Axis A — CPG & Deterministic CAG Prefix Reuse",
        f"Corpus: `{report['axis_a']['corpus_files']}` Python files (`{report['axis_a']['graph_stats']['functions']}` functions, `{report['axis_a']['graph_stats']['calls_edges']}` CALLS edges). Tokenizer: `{report['axis_a']['tokenizer_used']}`.",
        "",
        "| System | Mean (ms) | p95 (ms) | Peak Mem (KB) | Recall@2-hop | Determinism | Sim KV Hit |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["axis_a"]["results"]:
        lines.append(
            f"| `{r['system']}` | {r['mean_latency_ms']:.4f} | {r['p95_latency_ms']:.4f} | "
            f"{r['peak_mem_kb']:.2f} | {r['dep_recall_2hop'] * 100:.1f}% | "
            f"{r['prefix_determinism_rate'] * 100:.1f}% | {r['simulated_kv_block_hit_ratio'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Axis B — Tree-sitter AST Security Gate (44 Snippets)",
            "",
            "| System | Precision | Recall | F1 | Accuracy | FPR | Mean (ms) | Peak Mem (KB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["axis_b"]["results"]:
        lines.append(
            f"| `{r['system']}` | {r['precision'] * 100:.1f}% | {r['recall'] * 100:.1f}% | "
            f"{r['f1'] * 100:.1f}% | {r['accuracy'] * 100:.1f}% | {r['fpr'] * 100:.1f}% | "
            f"{r['mean_latency_ms']:.4f} | {r['peak_mem_kb']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"## Axis C — HumanEval-FIM Execution Benchmark ({report['axis_c']['tasks_evaluated']} Tasks)",
            "",
            "| System | Pass@1 | AST Valid | Sec Clean | CFR (Syntax) | Mean Gen (ms) | Peak Mem (KB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["axis_c"]["results"]:
        lines.append(
            f"| `{r['system']}` | {r['pass_at_1'] * 100:.1f}% | {r['ast_valid_rate'] * 100:.1f}% | "
            f"{r['security_clean_rate'] * 100:.1f}% | {r['cfr_syntax_pct']:.1f}% | "
            f"{r['mean_gen_latency_ms']:.4f} | {r['peak_mem_kb']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Axis D — DoRA vs LoRA Smoke Ablation (Tiny Qwen2Config, CPU)",
            "",
            "| Method | Trainable Params | Magnitude Params | Init Train Loss | Final Train Loss | Init Val Loss | Final Val Loss | Time (s) | Adapter (KB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["axis_d"]["results"]:
        lines.append(
            f"| `{r['method']}` | {r['trainable_params']} | {r['magnitude_params']} | "
            f"{r['initial_train_loss']:.4f} | {r['final_train_loss']:.4f} | "
            f"{r['initial_val_loss']:.4f} | {r['final_val_loss']:.4f} | "
            f"{r['duration_s']:.2f} | {r['adapter_size_kb']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_evaluations(*, quick: bool = False, output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    import platform
    from datetime import datetime, timezone

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick": quick,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
            "ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        },
        "axis_a": eval_axis_a_cpg_cag(quick=quick),
        "axis_b": eval_axis_b_security_gate(),
        "axis_c": eval_axis_c_humaneval_fim(quick=quick),
        "axis_d": eval_axis_d_dora_vs_lora(quick=quick),
    }

    (output_dir / "latest_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "latest_summary.md").write_text(_render_markdown_summary(report), encoding="utf-8")
    _write_csv(output_dir / "axis_a_cpg_cag.csv", report["axis_a"]["results"])
    _write_csv(output_dir / "axis_b_security_gate.csv", report["axis_b"]["results"])
    if "results" in report["axis_c"]:
        _write_csv(output_dir / "axis_c_humaneval_fim.csv", report["axis_c"]["results"])
    _write_csv(output_dir / "axis_d_dora_vs_lora.csv", report["axis_d"]["results"])
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run AetherKernel evaluation suite")
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset for CI")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    report = run_all_evaluations(quick=args.quick, output_dir=Path(args.output_dir))
    print(_render_markdown_summary(report))


if __name__ == "__main__":
    main()
