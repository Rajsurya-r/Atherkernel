"""AetherKernel unified end-to-end runtime demonstration.

Executes all layers using the real KuzuDB CPG engine, Tree-sitter AST security
gate, pluggable inference router (vLLM -> Transformers CPU -> honest fallback),
and Prometheus DORA telemetry recorder — with zero hardcoded fake metrics.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.agent_gatekeeper import AetherGatekeeper
from src.config import get_settings
from src.cpg_engine import AetherCPG
from src.telemetry_dora import AetherTelemetry


def run_aetherkernel_demo(db_path: str | None = None) -> dict[str, object]:
    """Run an end-to-end local verification demo and return measured results."""
    settings = get_settings()
    sample_kernel_code = """
def compute_checksum(payload: str) -> str:
    return hex(len(payload))

def validate_packet_header(header_bytes: bytes) -> bool:
    return len(header_bytes) >= 16

def dispatch_packet(packet_id: str, data: str) -> bool:
    chk = compute_checksum(data)
    return len(chk) > 0
"""
    temp_dir = None
    target_db = db_path
    if target_db is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="aether_demo_")
        target_db = str(Path(temp_dir.name) / "cpg_db")

    try:
        with AetherCPG(db_path=target_db) as cpg:
            ingest_stats = cpg.ingest_code("network_mod", "sys/net/packet.py", sample_kernel_code)
            cold = cpg.extract_prefix_with_stats("dispatch_packet", use_cache=False)
            warm = cpg.extract_prefix_with_stats("dispatch_packet", use_cache=True)
            warm_hit = cpg.extract_prefix_with_stats("dispatch_packet", use_cache=True)

        gatekeeper = AetherGatekeeper(settings=settings)
        prefix_code = "def handle_incoming_stream(packet_id: str, raw_data: str) -> bool:\n"
        suffix_code = ""
        result = gatekeeper.execute_governance_pipeline(cold.prefix, prefix_code, suffix_code)

        telemetry = AetherTelemetry(port=settings.standalone_metrics_port, start_server=False)
        telemetry.record_cpg_traversal(cold.latency_ms, cold.cache_hit)
        telemetry.record_cpg_traversal(warm_hit.latency_ms, warm_hit.cache_hit)
        telemetry.record_synthesis_event(
            duration_seconds=float(result["latency_ms"]) / 1000.0,
            passed_sandbox=bool(result["sandbox_valid"] and result["security_valid"]),
            kv_hit_ratio=float(result["kv_cache_hit_ratio"]),
            requires_hitl=bool(result["requires_human_approval"]),
            backend_used=str(result["backend_used"]),
            is_fallback=bool(result["is_fallback"]),
            security_findings=[(f["rule_id"], f["severity"]) for f in result["security_report"]["findings"]],
        )

        # Verify security gate catches unsafe code
        malicious_check = gatekeeper.scan_security_report("import os\nos.system('id')\n")

        summary = {
            "ingest_stats": ingest_stats,
            "cpg_cold_traversal_ms": round(cold.latency_ms, 4),
            "cpg_warm_cache_hit_ms": round(warm_hit.latency_ms, 4),
            "cpg_prefix_symbols": warm.symbols,
            "cpg_prefix_sha256": warm.prefix_sha256[:16],
            "backend_used": result["backend_used"],
            "is_fallback": result["is_fallback"],
            "inference_latency_ms": result["latency_ms"],
            "sandbox_valid": result["sandbox_valid"],
            "security_valid": result["security_valid"],
            "confidence_score": result["confidence_score"],
            "requires_human_approval": result["requires_human_approval"],
            "kv_cache_metric_source": result["kv_cache_metric_source"],
            "kv_cache_hit_ratio": result["kv_cache_hit_ratio"],
            "malicious_sample_blocked": not malicious_check.valid,
            "malicious_sample_rule": (
                malicious_check.findings[0].rule_id if malicious_check.findings else None
            ),
        }
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    run_aetherkernel_demo()
