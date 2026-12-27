"""End-to-end integration tests and static repository hygiene assertions."""

from __future__ import annotations

import math
from pathlib import Path

from eval.run_eval import run_all_evaluations
from main import run_aetherkernel_demo
from src.config import Settings, get_settings, reset_settings

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_env_config_and_no_hardcoded_e_drive_paths(monkeypatch, tmp_path: Path) -> None:
    custom_db = str(tmp_path / "custom_cpg")
    custom_hf = str(tmp_path / "hf_test")
    monkeypatch.setenv("AETHER_DB_PATH", custom_db)
    monkeypatch.setenv("AETHER_MODEL_ID", "custom/model")
    monkeypatch.setenv("HF_HOME", custom_hf)
    reset_settings()
    try:
        cfg = get_settings(reload=True)
        assert cfg.db_path == custom_db
        assert cfg.model_id == "custom/model"
        assert cfg.resolve_hf_cache_dir() == str(Path(custom_hf))
    finally:
        reset_settings()

    # Ensure zero hardcoded Windows E: paths remain anywhere in runtime/training/eval source
    scan_paths = [
        ROOT_DIR / "serve_model.py",
        ROOT_DIR / "main.py",
        ROOT_DIR / "eval_benchmarks.py",
        *sorted((ROOT_DIR / "src").glob("*.py")),
        *sorted((ROOT_DIR / "train").glob("*.py")),
        *sorted((ROOT_DIR / "eval").glob("*.py")),
    ]
    for fp in scan_paths:
        text = fp.read_text(encoding="utf-8")
        assert "E:\\huggingface_cache" not in text, f"Hardcoded E: path found in {fp}"
        assert "E:\\torch_cache" not in text, f"Hardcoded E: path found in {fp}"
        assert "E:/huggingface_cache" not in text, f"Hardcoded E: path found in {fp}"

    assert Settings().resolve_hf_cache_dir() != ""


def test_main_demo_end_to_end() -> None:
    summary = run_aetherkernel_demo()
    assert summary["sandbox_valid"] is True
    assert summary["malicious_sample_blocked"] is True
    assert summary["malicious_sample_rule"] == "AK-SEC-002"
    assert summary["cpg_prefix_symbols"] == ["compute_checksum", "dispatch_packet"]


def test_eval_harness_quick_schema(tmp_path: Path) -> None:
    report = run_all_evaluations(quick=True, output_dir=tmp_path)
    assert len(report["axis_a"]["results"]) == 6
    assert len(report["axis_b"]["results"]) == 5
    assert len(report["axis_c"]["results"]) == 3
    assert len(report["axis_d"]["results"]) == 2

    sec_full = next(r for r in report["axis_b"]["results"] if r["system"] == "aetherkernel_treesitter_full")
    assert not math.isnan(sec_full["f1"])
    assert sec_full["f1"] >= 0.95
    assert (tmp_path / "latest_results.json").is_file()
    assert (tmp_path / "latest_summary.md").is_file()
