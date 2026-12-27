"""DORA AI operational metrics and Prometheus telemetry exporter.

Exposes consistent metric names across the FastAPI ``/metrics`` endpoint and
the optional standalone HTTP exporter (default port 9100). All values reflect
real observed runtime events rather than hardcoded constants.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Iterable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)

from src.config import get_settings
from src.logging_config import configure_logging, log_event

logger = logging.getLogger(__name__)

# DORA operational metrics
DEPLOYMENT_FREQUENCY = Counter(
    "aether_deployments_total",
    "Total verified code completions accepted by sandbox and security gates",
)
CHANGE_FAILURES = Counter(
    "aether_change_failures_total",
    "Total completions rejected by compilation sandbox or AST security gate",
)
LEAD_TIME_HISTOGRAM = Histogram(
    "aether_lead_time_seconds",
    "Elapsed time from synthesis request to verification verdict",
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0],
)

# CPG & Prefix Cache metrics
CPG_TRAVERSAL_HISTOGRAM = Histogram(
    "aether_cpg_traversal_seconds",
    "KuzuDB CPG dependency traversal latency in seconds",
    ["cache_hit"],
    buckets=[0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1],
)
KV_CACHE_HIT_GAUGE = Gauge(
    "aether_kv_cache_hit_ratio",
    "Observed block-level KV/prefix cache hit ratio (real or scraped from vLLM)",
)
PREFIX_CACHE_REQUESTS = Counter(
    "aether_prefix_cache_requests_total",
    "Prefix cache lookup counts by outcome",
    ["outcome"],
)

# Security & Governance metrics
SECURITY_BLOCKS = Counter(
    "aether_security_blocks_total",
    "Tree-sitter AST security findings triggered by rule ID",
    ["rule_id", "severity"],
)
HITL_ESCALATIONS = Counter(
    "aether_hitl_escalations_total",
    "Total completions routed to Human-in-the-Loop review",
)
INFERENCE_REQUESTS = Counter(
    "aether_inference_requests_total",
    "Inference requests grouped by backend and fallback status",
    ["backend", "is_fallback"],
)

# HTTP API metrics
HTTP_REQUESTS = Counter(
    "aether_http_requests_total",
    "Total HTTP requests handled by FastAPI service",
    ["method", "path", "status"],
)
HTTP_DURATION = Histogram(
    "aether_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0],
)

_server_lock = threading.Lock()
_server_started_ports: set[int] = set()


class AetherTelemetry:
    """Thread-safe recorder for DORA, CPG, security, and HTTP Prometheus metrics."""

    def __init__(self, port: int | None = None, start_server: bool = False) -> None:
        self.port = port if port is not None else get_settings().standalone_metrics_port
        if start_server:
            self.start_exporter(self.port)

    @staticmethod
    def start_exporter(port: int) -> bool:
        """Start standalone Prometheus HTTP exporter once per port."""
        with _server_lock:
            if port in _server_started_ports:
                return False
            try:
                start_http_server(port)
                _server_started_ports.add(port)
                log_event(
                    logger,
                    logging.INFO,
                    "telemetry_exporter_started",
                    f"Prometheus exporter listening on port {port}",
                    port=port,
                )
                return True
            except OSError as exc:
                log_event(
                    logger,
                    logging.WARNING,
                    "telemetry_exporter_skipped",
                    f"Could not bind Prometheus exporter port {port}: {exc}",
                    port=port,
                )
                return False

    def record_synthesis_event(
        self,
        duration_seconds: float,
        passed_sandbox: bool,
        kv_hit_ratio: float | None = None,
        *,
        requires_hitl: bool = False,
        backend_used: str = "unknown",
        is_fallback: bool = False,
        security_findings: Iterable[tuple[str, str]] = (),
    ) -> None:
        """Record metrics for a single synthesis/governance pipeline execution."""
        LEAD_TIME_HISTOGRAM.observe(max(0.0, duration_seconds))
        if kv_hit_ratio is not None:
            clamped = min(1.0, max(0.0, kv_hit_ratio))
            KV_CACHE_HIT_GAUGE.set(clamped)
        if passed_sandbox:
            DEPLOYMENT_FREQUENCY.inc()
        else:
            CHANGE_FAILURES.inc()
        if requires_hitl:
            HITL_ESCALATIONS.inc()
        INFERENCE_REQUESTS.labels(
            backend=backend_used,
            is_fallback=str(is_fallback).lower(),
        ).inc()
        for rule_id, severity in security_findings:
            SECURITY_BLOCKS.labels(rule_id=rule_id, severity=severity).inc()

    def record_cpg_traversal(self, latency_ms: float, cache_hit: bool) -> None:
        CPG_TRAVERSAL_HISTOGRAM.labels(cache_hit=str(cache_hit).lower()).observe(
            max(0.0, latency_ms / 1000.0)
        )
        PREFIX_CACHE_REQUESTS.labels(outcome="hit" if cache_hit else "miss").inc()

    def record_http_request(self, method: str, path: str, status_code: int, duration_seconds: float) -> None:
        HTTP_REQUESTS.labels(method=method, path=path, status=str(status_code)).inc()
        HTTP_DURATION.labels(method=method, path=path).observe(max(0.0, duration_seconds))

    @staticmethod
    def render_metrics() -> tuple[bytes, str]:
        """Return serialized Prometheus exposition payload and content type."""
        return generate_latest(REGISTRY), CONTENT_TYPE_LATEST

    @staticmethod
    def snapshot() -> dict[str, float]:
        """Return a non-sensitive JSON summary of key Prometheus counters and gauges."""

        def _counter_sum(metric: Counter) -> float:
            total = 0.0
            for fam in metric.collect():
                for sample in fam.samples:
                    if sample.name.endswith("_total"):
                        total += float(sample.value)
            return total

        kv_val = 0.0
        for fam in KV_CACHE_HIT_GAUGE.collect():
            for sample in fam.samples:
                kv_val = float(sample.value)

        deployments = _counter_sum(DEPLOYMENT_FREQUENCY)
        failures = _counter_sum(CHANGE_FAILURES)
        total_synth = deployments + failures
        cfr_pct = (failures / total_synth * 100.0) if total_synth > 0 else 0.0
        return {
            "deployments_total": round(deployments, 0),
            "change_failures_total": round(failures, 0),
            "cfr_pct": round(cfr_pct, 2),
            "security_blocks_total": round(_counter_sum(SECURITY_BLOCKS), 0),
            "hitl_escalations_total": round(_counter_sum(HITL_ESCALATIONS), 0),
            "http_requests_total": round(_counter_sum(HTTP_REQUESTS), 0),
            "kv_cache_hit_ratio": round(kv_val, 4),
        }


if __name__ == "__main__":
    settings = get_settings()
    configure_logging(settings.log_level)
    telemetry = AetherTelemetry(port=settings.standalone_metrics_port, start_server=True)
    log_event(
        logger,
        logging.INFO,
        "telemetry_exporter_running",
        f"Serving Prometheus metrics on 0.0.0.0:{settings.standalone_metrics_port}/metrics",
    )
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        log_event(logger, logging.INFO, "telemetry_exporter_stopped", "Exporter terminated")
