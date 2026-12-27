"""Unit and performance tests for the KùzuDB + Tree-sitter CPG engine."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest

from src.cpg_engine import AetherCPG, RadixPrefixCache

SAMPLE_PIPELINE = """
def alpha_root():
    return beta_worker()

def beta_worker():
    return gamma_leaf()

def gamma_leaf():
    return delta_far()

def delta_far():
    return 42

def unreferenced_util():
    return "isolated"
"""


@pytest.fixture
def cpg_pipeline(tmp_path: Path):
    with AetherCPG(db_path=str(tmp_path / "cpg_pipeline_db")) as engine:
        engine.ingest_code("test_module", "core/test_pipeline.py", SAMPLE_PIPELINE)
        yield engine


def test_schema_and_idempotent_ingestion(tmp_path: Path) -> None:
    with AetherCPG(db_path=str(tmp_path / "cpg_idem_db")) as engine:
        first = engine.ingest_code("mod_a", "a.py", SAMPLE_PIPELINE)
        assert first["functions"] == 5
        assert first["calls"] == 3
        stats_1 = engine.stats()

        # Re-ingesting identical content skips work and creates zero duplicates
        second = engine.ingest_code("mod_a", "a.py", SAMPLE_PIPELINE)
        assert second["skipped"] == 1
        assert engine.stats() == stats_1

        # Updating module removes stale functions cleanly
        updated = "def only_remaining():\n    return 1\n"
        engine.ingest_code("mod_a", "a.py", updated)
        stats_2 = engine.stats()
        assert stats_2["functions"] == 1
        assert stats_2["calls_edges"] == 0


def test_two_hop_traversal_excludes_three_hop(cpg_pipeline: AetherCPG) -> None:
    res = cpg_pipeline.extract_prefix_with_stats("alpha_root", max_hops=2, use_cache=False)
    assert res.symbols == ["alpha_root", "beta_worker", "gamma_leaf"]
    assert "delta_far" not in res.prefix.split("def gamma_leaf")[0]
    assert "# Signature Definition: delta_far" not in res.prefix
    assert "# Signature Definition: unreferenced_util" not in res.prefix


def test_deterministic_lexicographical_sorting(cpg_pipeline: AetherCPG) -> None:
    r1 = cpg_pipeline.extract_prefix_with_stats("alpha_root", use_cache=False)
    r2 = cpg_pipeline.extract_prefix_with_stats("alpha_root", use_cache=True)
    r3 = cpg_pipeline.extract_prefix_with_stats("alpha_root", use_cache=True)

    assert r1.prefix == r2.prefix == r3.prefix
    assert r1.prefix_sha256 == r2.prefix_sha256 == r3.prefix_sha256
    assert r2.cache_hit is False
    assert r3.cache_hit is True
    pos_a = r1.prefix.find("# Signature Definition: alpha_root")
    pos_b = r1.prefix.find("# Signature Definition: beta_worker")
    pos_g = r1.prefix.find("# Signature Definition: gamma_leaf")
    assert 0 <= pos_a < pos_b < pos_g


def test_classes_methods_async_and_inheritance(tmp_path: Path) -> None:
    code = """
import json

class BaseHandler:
    def validate(self, payload: str) -> bool:
        return bool(payload)

class HttpHandler(BaseHandler):
    async def handle(self, raw: str) -> bool:
        return self.validate(raw)
"""
    with AetherCPG(db_path=str(tmp_path / "cpg_oop_db")) as engine:
        engine.ingest_code("handlers", "handlers.py", code)
        stats = engine.stats()
        assert stats["classes"] == 2
        assert stats["inherits_edges"] == 1
        assert stats["functions"] == 2
        res = engine.extract_prefix_with_stats("HttpHandler.handle", max_hops=1, use_cache=False)
        assert "HttpHandler.handle" in res.symbols


def test_directory_ingestion_and_traversal_latency(tmp_path: Path) -> None:
    pkg = tmp_path / "sample_pkg"
    pkg.mkdir()
    (pkg / "helpers.py").write_text("def clean(x: str) -> str:\n    return x.strip()\n", encoding="utf-8")
    (pkg / "service.py").write_text(
        "from helpers import clean\ndef run(x: str) -> str:\n    return clean(x)\n",
        encoding="utf-8",
    )

    with AetherCPG(db_path=str(tmp_path / "cpg_dir_db")) as engine:
        totals = engine.ingest_directory(pkg)
        assert totals["files"] == 2
        assert totals["functions"] == 2
        assert engine.ping() is True

        # Warm-up cached path and assert sub-5ms SLA
        engine.extract_deterministic_cag_prefix("run", use_cache=True)
        cached_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            engine.extract_deterministic_cag_prefix("run", use_cache=True)
            cached_ms.append((time.perf_counter() - t0) * 1000.0)
        assert statistics.mean(cached_ms) < 5.0

        # Cold uncached traversal should also be fast (< 25ms even on slow CI runners)
        cold = engine.extract_prefix_with_stats("run", use_cache=False)
        assert cold.latency_ms < 25.0


def test_radix_prefix_cache_block_reuse() -> None:
    cache = RadixPrefixCache(block_size=4)
    shared = " ".join(f"tok_{i}" for i in range(16))
    obs1 = cache.observe(shared + " tail_one")
    obs2 = cache.observe(shared + " tail_two")
    assert obs1["reused_blocks"] == 0
    assert obs2["reused_blocks"] == 4
    assert obs2["request_hit_ratio"] == 1.0
