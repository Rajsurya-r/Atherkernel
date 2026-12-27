"""FastAPI endpoint tests covering auth, rate limiting, logging, health, metrics, and HITL."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings

TEST_KEY = "test-secret-key-alpha-123456"


def _make_client(tmp_path: Path, **overrides: object) -> TestClient:
    base: dict[str, object] = {
        "db_path": str(tmp_path / "api_kuzu_db"),
        "hitl_db_path": str(tmp_path / "api_hitl.sqlite3"),
        "inference_backend": "stub",
        "auth_required": True,
        "api_keys": TEST_KEY,
        "rate_limit_per_minute": 120,
        "rate_limit_burst": 20,
        "max_request_bytes": 65536,
    }
    base.update(overrides)
    app = create_app(settings=Settings(**base))  # type: ignore[arg-type]
    return TestClient(app)


def test_health_ready_html_headers_and_metrics(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.headers["x-content-type-options"] == "nosniff"
        assert h.headers["x-frame-options"] == "DENY"
        assert "x-request-id" in h.headers

        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json()["ready"] is True
        assert r.json()["checks"]["kuzudb_cpg"] is True

        # XSS check on HTML status page
        page = client.get("/")
        assert page.status_code == 200
        assert "content-security-policy" in page.headers

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "aether_http_requests_total" in metrics.text


def test_html_status_escapes_model_id_xss(tmp_path: Path) -> None:
    with _make_client(tmp_path, model_id='<script>alert("xss")</script>') as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "<script>alert" not in resp.text
        assert "&lt;script&gt;" in resp.text


def test_auth_enforced_and_fail_closed(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        assert client.get("/status").status_code == 401
        assert client.get("/status", headers={"X-API-Key": "wrong"}).status_code == 401
        ok_key = client.get("/status", headers={"X-API-Key": TEST_KEY})
        assert ok_key.status_code == 200
        ok_bearer = client.get("/status", headers={"Authorization": f"Bearer {TEST_KEY}"})
        assert ok_bearer.status_code == 200

    # Fail closed if auth_required=True and no API keys configured
    with _make_client(tmp_path, db_path=str(tmp_path / "fail_closed_db"), api_keys="", api_key="") as client2:
        assert client2.get("/status").status_code == 503


def test_rate_limiting_and_request_size_limit(tmp_path: Path) -> None:
    with _make_client(
        tmp_path,
        rate_limit_per_minute=60,
        rate_limit_burst=2,
        max_request_bytes=1024,
    ) as client:
        headers = {"X-API-Key": TEST_KEY}
        assert client.get("/status", headers=headers).status_code == 200
        assert client.get("/status", headers=headers).status_code == 200
        limited = client.get("/status", headers=headers)
        assert limited.status_code == 429
        assert "retry-after" in limited.headers
        assert limited.headers["x-ratelimit-remaining"] == "0"

        huge = client.post(
            "/v1/gate/verify",
            headers={**headers, "Content-Type": "application/json"},
            content='{"infill_code": "' + ("a" * 2048) + '"}',
        )
        assert huge.status_code == 413


def test_cpg_gate_infill_and_hitl_lifecycle(tmp_path: Path) -> None:
    headers = {"X-API-Key": TEST_KEY, "X-Request-ID": "req-test-001"}
    with _make_client(tmp_path) as client:
        # Ingest sample code
        ing = client.post(
            "/v1/cpg/ingest",
            headers=headers,
            json={
                "module_name": "net_mod",
                "file_path": "net/packet.py",
                "code_content": (
                    "def checksum(data: str) -> str:\n    return hex(len(data))\n\n"
                    "def send_pkt(data: str) -> bool:\n    return bool(checksum(data))\n"
                ),
            },
        )
        assert ing.status_code == 200
        assert ing.headers["x-request-id"] == "req-test-001"
        assert ing.json()["ingested"]["functions"] == 2

        # Prefix extraction (cold then warm)
        p1 = client.post("/v1/cpg/prefix", headers=headers, json={"target_function": "send_pkt"})
        p2 = client.post("/v1/cpg/prefix", headers=headers, json={"target_function": "send_pkt"})
        assert p1.status_code == 200 and p2.status_code == 200
        assert p1.json()["prefix_sha256"] == p2.json()["prefix_sha256"]
        assert p2.json()["cache_hit"] is True

        # Security gate blocks eval
        bad = client.post(
            "/v1/gate/verify",
            headers=headers,
            json={"prefix_code": "def f(x):\n", "infill_code": "    return eval(x)\n", "suffix_code": ""},
        )
        assert bad.status_code == 200
        assert bad.json()["security_valid"] is False
        assert bad.json()["requires_human_approval"] is True

        # OpenAI-compatible completions
        comp = client.post(
            "/v1/completions",
            headers=headers,
            json={"prompt": "<fim_prefix>def ok() -> bool:\n<fim_suffix><fim_middle>"},
        )
        assert comp.status_code == 200
        assert comp.json()["aether"]["backend_used"] == "heuristic_fallback"
        assert comp.json()["aether"]["is_fallback"] is True

        # Full /v1/infill escalates stub/pass or low confidence to HITL
        inf = client.post(
            "/v1/infill",
            headers=headers,
            json={
                "target_function": "send_pkt",
                "prefix_code": "def handler(x: str):\n",
                "suffix_code": "",
            },
        )
        assert inf.status_code == 200
        ticket_id = inf.json()["hitl_ticket_id"]
        assert ticket_id is not None

        pending = client.get("/v1/hitl/pending", headers=headers)
        assert pending.status_code == 200
        assert any(t["ticket_id"] == ticket_id for t in pending.json()["tickets"])

        decided = client.post(
            f"/v1/hitl/{ticket_id}/decide",
            headers=headers,
            json={"decision": "approved", "decided_by": "reviewer_1", "note": "safe stub"},
        )
        assert decided.status_code == 200
        assert decided.json()["status"] == "approved"
        assert decided.json()["decided_by"] == "reviewer_1"
