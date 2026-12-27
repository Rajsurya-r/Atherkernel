"""Generate static interactive demo snapshot JSON for GitHub Pages (``docs/pages/demo_data.json``).

Runs the real KùzuDB CPG engine, Tree-sitter AST security gate, and
AetherGatekeeper on every built-in demo sample, and embeds the latest measured
4-axis evaluation results.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.agent_gatekeeper import AetherGatekeeper
from src.config import Settings
from src.cpg_engine import AetherCPG, RadixPrefixCache
from src.demo_samples import DEMO_SAMPLES
from src.security_gate import TreeSitterSecurityGate

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "docs" / "pages" / "demo_data.json"
EVAL_PATH = ROOT / "eval" / "results" / "latest_results.json"


def build_bundle() -> dict[str, object]:
    cfg = Settings(
        inference_backend="stub",
        allow_fallback=True,
        auth_required=False,
        demo_mode=True,
    )
    gate = TreeSitterSecurityGate(max_infill_lines=cfg.max_infill_lines)
    gk = AetherGatekeeper(settings=cfg, security_gate=gate)

    samples_out: list[dict[str, object]] = []
    for sample in DEMO_SAMPLES:
        with tempfile.TemporaryDirectory(prefix="aether_pages_") as tmpdir:
            with AetherCPG(db_path=str(Path(tmpdir) / "db")) as cpg:
                cpg.ingest_code(sample["module_name"], sample["file_path"], sample["code_content"])
                target = sample["target_function"]
                graph = cpg.export_graph_json(target_function=target, max_hops=2)
                cold = cpg.extract_prefix_with_stats(target, max_hops=2, use_cache=False)
                _ = cpg.extract_prefix_with_stats(target, max_hops=2, use_cache=True)
                warm = cpg.extract_prefix_with_stats(target, max_hops=2, use_cache=True)
                cpg_stats = cpg.stats()

        sec = gate.scan(sample["code_content"], infill_only=sample["code_content"])
        radix = RadixPrefixCache(block_size=cfg.block_size_tokens)
        full_prompt = f"{cold.prefix}\n\n<fim_prefix>{sample['prefix_code']}<fim_suffix>{sample['suffix_code']}<fim_middle>"
        obs1 = radix.observe(full_prompt)
        obs2 = radix.observe(full_prompt)
        gov = gk.execute_governance_pipeline(cold.prefix, sample["prefix_code"], sample["suffix_code"])

        samples_out.append(
            {
                "id": sample["id"],
                "title": sample["title"],
                "description": sample["description"],
                "target_function": target,
                "code_content": sample["code_content"],
                "prefix_code": sample["prefix_code"],
                "suffix_code": sample["suffix_code"],
                "cpg_stats": cpg_stats,
                "graph": graph,
                "cag_prefix": {
                    "prefix": cold.prefix,
                    "prefix_sha256": cold.prefix_sha256,
                    "symbols": cold.symbols,
                    "cold_latency_ms": round(cold.latency_ms, 4),
                    "warm_latency_ms": round(warm.latency_ms, 4),
                    "estimated_tokens": cold.estimated_tokens,
                },
                "radix_simulation": {
                    "block_size_tokens": cfg.block_size_tokens,
                    "first_request_hit_ratio": round(float(obs1["request_hit_ratio"]), 4),
                    "second_request_hit_ratio": round(float(obs2["request_hit_ratio"]), 4),
                    "total_blocks": int(obs2["total_blocks"]),
                    "reused_blocks_second": int(obs2["reused_blocks"]),
                },
                "security_report": sec.to_dict(),
                "governance": gov,
            }
        )

    eval_summary: dict[str, object] = {}
    if EVAL_PATH.is_file():
        eval_summary = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    bundle = {
        "version": cfg.app_version,
        "generated_by": "scripts/export_demo_bundle.py",
        "repo_url": "https://github.com/Rajsurya-r/Atherkernel",
        "samples": samples_out,
        "evaluation": eval_summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    result = build_bundle()
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes, {len(result['samples'])} samples)")  # type: ignore[arg-type]
