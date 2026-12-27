"""Production-grade FastAPI service for AetherKernel.

Provides:
- API key authentication (``X-API-Key`` or ``Authorization: Bearer``) with fail-closed policy
- Per-client token-bucket rate limiting with ``429`` + ``Retry-After`` / ``X-RateLimit-*`` headers
- Structured JSON logging with ``X-Request-ID`` correlation and secret redaction
- Request body size limits and HTTP security response headers (plus XSS-safe HTML status page)
- Liveness (``/healthz``), readiness (``/readyz``), and Prometheus metrics (``/metrics``)
- CPG ingestion/traversal, Tree-sitter AST security gate, completions/infill, and HITL queue APIs
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import re
import secrets
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent_gatekeeper import AetherGatekeeper
from src.config import Settings, get_settings
from src.cpg_engine import AetherCPG, RadixPrefixCache
from src.demo_samples import DEMO_SAMPLES, get_demo_sample
from src.hitl_store import HITLStore
from src.inference import InferenceRouter
from src.logging_config import configure_logging, log_event, request_id_var
from src.security_gate import TreeSitterSecurityGate
from src.telemetry_dora import AetherTelemetry

logger = logging.getLogger(__name__)

_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_TEMPLATE = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


class TokenBucketRateLimiter:
    """Thread-safe per-client token-bucket rate limiter."""

    def __init__(self, rate_per_minute: int, burst: int) -> None:
        self.rate_per_minute = max(1, rate_per_minute)
        self.rate_per_second = self.rate_per_minute / 60.0
        self.burst = max(1, burst)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int, int, float]:
        """Consume one token; returns ``(allowed, remaining, reset_epoch, retry_after_s)``."""
        now = time.monotonic()
        wall_now = time.time()
        with self._lock:
            tokens, last = self._buckets.get(client_key, (float(self.burst), now))
            elapsed = max(0.0, now - last)
            tokens = min(float(self.burst), tokens + elapsed * self.rate_per_second)
            if tokens >= 1.0:
                tokens -= 1.0
                self._buckets[client_key] = (tokens, now)
                reset_s = (self.burst - tokens) / self.rate_per_second
                return True, int(tokens), int(wall_now + reset_s), 0.0
            self._buckets[client_key] = (tokens, now)
            retry_after = (1.0 - tokens) / self.rate_per_second
            return False, 0, int(wall_now + retry_after), retry_after


# ------------------------- Pydantic Request Models -------------------------


class CPGIngestRequest(BaseModel):
    module_name: str = Field(..., min_length=1, max_length=200)
    file_path: str = Field(..., min_length=1, max_length=512)
    code_content: str = Field(..., min_length=1, max_length=200_000)


class CPGPrefixRequest(BaseModel):
    target_function: str = Field(..., min_length=1, max_length=200)
    max_hops: int = Field(default=2, ge=0, le=5)
    use_cache: bool = True


class GateVerifyRequest(BaseModel):
    prefix_code: str = Field(default="", max_length=100_000)
    infill_code: str = Field(..., max_length=100_000)
    suffix_code: str = Field(default="", max_length=100_000)


class CompletionRequest(BaseModel):
    model: Optional[str] = Field(default=None, max_length=200)
    prompt: str = Field(..., min_length=1, max_length=65_536)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stop: Optional[list[str]] = None


class InfillRequest(BaseModel):
    target_function: Optional[str] = Field(default=None, max_length=200)
    cag_prefix: Optional[str] = Field(default=None, max_length=65_536)
    prefix_code: str = Field(..., max_length=65_536)
    suffix_code: str = Field(default="", max_length=65_536)
    max_hops: int = Field(default=2, ge=0, le=5)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class HITLDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    decided_by: str = Field(..., min_length=1, max_length=128)
    note: str = Field(default="", max_length=500)


class DemoAnalyzeRequest(BaseModel):
    sample_id: Optional[str] = Field(default=None, max_length=64)
    code_content: Optional[str] = Field(default=None, max_length=65_536)
    target_function: Optional[str] = Field(default=None, max_length=200)
    max_hops: int = Field(default=2, ge=1, le=3)
    prefix_code: str = Field(default="", max_length=4096)
    suffix_code: str = Field(default="", max_length=4096)


# ----------------------------- App Factory ---------------------------------


def _client_fingerprint(request: Request) -> str:
    raw_key = request.headers.get("x-api-key") or request.headers.get("authorization") or ""
    if raw_key:
        return "key:" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
    host = request.client.host if request.client else "unknown"
    return "ip:" + hashlib.sha256(host.encode("utf-8")).hexdigest()[:12]


def _extract_presented_key(request: Request) -> str:
    api_key = request.headers.get("x-api-key")
    if api_key:
        return api_key.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def create_app(
    settings: Optional[Settings] = None,
    *,
    cpg: Optional[AetherCPG] = None,
    router: Optional[InferenceRouter] = None,
    hitl_store: Optional[HITLStore] = None,
    telemetry: Optional[AetherTelemetry] = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    owns_cpg = cpg is None
    owns_hitl = hitl_store is None
    cpg_engine = cpg or AetherCPG(
        db_path=cfg.db_path,
        cache_max_entries=cfg.prefix_cache_max_entries,
    )
    inf_router = router or InferenceRouter(settings=cfg)
    sec_gate = TreeSitterSecurityGate(
        strict_imports=cfg.strict_imports,
        max_infill_lines=cfg.max_infill_lines,
    )
    prefix_cache = RadixPrefixCache(block_size=cfg.block_size_tokens)
    gatekeeper = AetherGatekeeper(
        model_identifier=cfg.model_id,
        settings=cfg,
        router=inf_router,
        security_gate=sec_gate,
        prefix_cache=prefix_cache,
    )
    hitl = hitl_store or HITLStore(db_path=cfg.hitl_db_path)
    metrics = telemetry or AetherTelemetry(port=cfg.standalone_metrics_port, start_server=False)
    limiter = TokenBucketRateLimiter(
        rate_per_minute=cfg.rate_limit_per_minute,
        burst=cfg.rate_limit_burst,
    )
    demo_limiter = TokenBucketRateLimiter(
        rate_per_minute=cfg.demo_rate_limit_per_minute,
        burst=cfg.demo_rate_limit_burst,
    )
    started_monotonic = time.monotonic()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        log_event(
            logger,
            logging.INFO,
            "service_starting",
            f"Starting {cfg.app_name} v{cfg.app_version}",
            environment=cfg.environment,
            backend_mode=cfg.inference_backend,
            auth_required=cfg.auth_required,
        )
        try:
            yield
        finally:
            if owns_cpg:
                cpg_engine.close()
            if owns_hitl:
                hitl.close()
            log_event(logger, logging.INFO, "service_stopped", f"Stopped {cfg.app_name}")

    app = FastAPI(
        title=f"{cfg.app_name} Speculative Inference & Governance Runtime",
        version=cfg.app_version,
        lifespan=lifespan,
    )

    cors_origins = cfg.get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
        )

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    app.state.settings = cfg
    app.state.cpg = cpg_engine
    app.state.gatekeeper = gatekeeper
    app.state.hitl = hitl
    app.state.telemetry = metrics
    app.state.rate_limiter = limiter
    app.state.demo_rate_limiter = demo_limiter

    def require_auth(request: Request) -> None:
        if not cfg.auth_required:
            return
        configured_keys = cfg.get_api_keys()
        if not configured_keys:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is enabled but no AETHER_API_KEY/AETHER_API_KEYS is configured.",
            )
        presented = _extract_presented_key(request)
        if not presented or not any(secrets.compare_digest(presented, valid) for valid in configured_keys):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _apply_limiter(active_limiter: TokenBucketRateLimiter, request: Request, response: Response) -> None:
        fp = _client_fingerprint(request)
        allowed, remaining, reset_ts, retry_after = active_limiter.allow(fp)
        response.headers["X-RateLimit-Limit"] = str(active_limiter.rate_per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_ts)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Retry later.",
                headers={
                    "Retry-After": str(max(1, math.ceil(retry_after))),
                    "X-RateLimit-Limit": str(active_limiter.rate_per_minute),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_ts),
                },
            )

    def require_rate_limit(request: Request, response: Response) -> None:
        _apply_limiter(limiter, request, response)

    def require_demo_enabled(request: Request, response: Response) -> None:
        if not cfg.demo_mode:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Demo mode is disabled. Set AETHER_DEMO_MODE=true to enable.",
            )
        _apply_limiter(demo_limiter, request, response)

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Response:
        incoming_id = request.headers.get("x-request-id", "")
        req_id = incoming_id if _REQ_ID_RE.match(incoming_id) else str(uuid.uuid4())
        token = request_id_var.set(req_id)
        t0 = time.perf_counter()

        try:
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > cfg.max_request_bytes:
                        return JSONResponse(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            content={"detail": f"Request exceeds max size ({cfg.max_request_bytes} bytes)."},
                            headers={"X-Request-ID": req_id},
                        )
                except ValueError:
                    return JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={"detail": "Invalid Content-Length header."},
                        headers={"X-Request-ID": req_id},
                    )

            response: Response = await call_next(request)
        except Exception as exc:
            duration_s = time.perf_counter() - t0
            log_event(
                logger,
                logging.ERROR,
                "unhandled_exception",
                f"Unhandled server error: {type(exc).__name__}",
                method=request.method,
                path=request.url.path,
                duration_ms=round(duration_s * 1000.0, 2),
                client_id=_client_fingerprint(request),
            )
            request_id_var.reset(token)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Internal server error.", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )

        duration_s = time.perf_counter() - t0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
            )

        if cfg.metrics_enabled and request.url.path != "/metrics":
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)
            metrics.record_http_request(request.method, route_path, response.status_code, duration_s)

        log_event(
            logger,
            logging.INFO,
            "http_request",
            f"{request.method} {request.url.path} -> {response.status_code}",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_s * 1000.0, 2),
            client_id=_client_fingerprint(request),
        )
        request_id_var.reset(token)
        return response

    def _render_dashboard() -> HTMLResponse:
        backend_status = inf_router.status()
        safe_model = html.escape(cfg.model_id, quote=True)
        safe_mode = html.escape(str(backend_status["configured_mode"]), quote=True)
        safe_version = html.escape(cfg.app_version, quote=True)
        safe_demo = "true" if cfg.demo_mode else "false"
        rendered = (
            _INDEX_TEMPLATE.replace("__AETHER_MODEL_ID__", safe_model)
            .replace("__AETHER_VERSION__", safe_version)
            .replace("__AETHER_DEMO_MODE__", safe_demo)
            .replace("__AETHER_BACKEND_MODE__", safe_mode)
        )
        return HTMLResponse(content=rendered)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return _render_dashboard()

    @app.get("/demo", response_class=HTMLResponse)
    def demo_page() -> HTMLResponse:
        return _render_dashboard()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": cfg.app_version,
            "demo_mode": cfg.demo_mode,
            "uptime_seconds": round(time.monotonic() - started_monotonic, 2),
            "cpg_ok": cpg_engine.ping(),
        }

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": cfg.app_version}

    @app.get("/api/demo/info", dependencies=[Depends(require_demo_enabled)])
    def demo_info() -> dict[str, Any]:
        backend_status = inf_router.status()
        return {
            "demo_mode": True,
            "version": cfg.app_version,
            "model_id": cfg.model_id,
            "backend_mode": backend_status["configured_mode"],
            "is_vllm_connected": bool(backend_status["vllm"].get("available")),
            "max_code_chars": cfg.demo_max_code_chars,
            "labels": {
                "cpg_graph": "REAL (Tree-sitter + KuzuDB)",
                "security_gate": "REAL (Tree-sitter CST rules AK-SEC-001..012)",
                "compilation_sandbox": "REAL (ast.parse + compile)",
                "radix_kv_reuse": "SIMULATED (16-token block prefix cache simulator)",
                "inference_infill": (
                    "LIVE (vLLM)"
                    if backend_status["vllm"].get("available")
                    else "SIMULATED (offline deterministic fallback; no GPU required)"
                ),
            },
            "samples": DEMO_SAMPLES,
        }

    @app.get("/api/demo/metrics", dependencies=[Depends(require_demo_enabled)])
    def demo_metrics() -> dict[str, Any]:
        return {"metrics": metrics.snapshot(), "label": "REAL (in-process Prometheus counters)"}

    @app.post("/api/demo/analyze", dependencies=[Depends(require_demo_enabled)])
    def demo_analyze(req: DemoAnalyzeRequest) -> dict[str, Any]:
        sample = get_demo_sample(req.sample_id) if req.sample_id else None
        if req.sample_id and sample is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown demo sample_id '{req.sample_id}'.",
            )
        code_content = (
            req.code_content if req.code_content is not None else (sample["code_content"] if sample else "")
        )
        if not code_content.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide code_content or a valid sample_id.",
            )
        if len(code_content) > cfg.demo_max_code_chars:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Demo input exceeds limit ({cfg.demo_max_code_chars} chars).",
            )

        module_name = sample["module_name"] if sample else "demo_module"
        file_path = sample["file_path"] if sample else "demo/snippet.py"
        prefix_code = req.prefix_code or (sample["prefix_code"] if sample else "def demo_fn():\n")
        suffix_code = req.suffix_code or (sample["suffix_code"] if sample else "")

        with tempfile.TemporaryDirectory(prefix="aether_demo_req_") as tmpdir:
            with AetherCPG(db_path=str(Path(tmpdir) / "demo_cpg")) as temp_cpg:
                ingest_stats = temp_cpg.ingest_code(module_name, file_path, code_content)
                graph_base = temp_cpg.export_graph_json(target_function=None, max_hops=req.max_hops)
                fn_names = [n["label"] for n in graph_base["nodes"] if n["kind"] == "function"]
                target_fn = (
                    req.target_function
                    or (sample["target_function"] if sample else None)
                    or (fn_names[-1] if fn_names else "")
                )
                graph = temp_cpg.export_graph_json(target_function=target_fn or None, max_hops=req.max_hops)
                cold = temp_cpg.extract_prefix_with_stats(target_fn, max_hops=req.max_hops, use_cache=False)
                _ = temp_cpg.extract_prefix_with_stats(target_fn, max_hops=req.max_hops, use_cache=True)
                warm = temp_cpg.extract_prefix_with_stats(target_fn, max_hops=req.max_hops, use_cache=True)
                cpg_stats = temp_cpg.stats()

        metrics.record_cpg_traversal(cold.latency_ms, cold.cache_hit)
        metrics.record_cpg_traversal(warm.latency_ms, warm.cache_hit)

        sec_report = sec_gate.scan(code_content, infill_only=code_content)
        local_cache = RadixPrefixCache(block_size=cfg.block_size_tokens)
        full_prompt_sample = (
            f"{cold.prefix}\n\n<fim_prefix>{prefix_code}<fim_suffix>{suffix_code}<fim_middle>"
        )
        obs1 = local_cache.observe(full_prompt_sample)
        obs2 = local_cache.observe(full_prompt_sample)

        governance = gatekeeper.execute_governance_pipeline(cold.prefix, prefix_code, suffix_code)
        sec_findings = [(f.rule_id, f.severity) for f in sec_report.findings]
        metrics.record_synthesis_event(
            duration_seconds=float(governance["latency_ms"]) / 1000.0,
            passed_sandbox=bool(sec_report.valid and governance["sandbox_valid"]),
            kv_hit_ratio=float(obs2["request_hit_ratio"]),
            requires_hitl=bool(governance["requires_human_approval"] or not sec_report.valid),
            backend_used=str(governance["backend_used"]),
            is_fallback=bool(governance["is_fallback"]),
            security_findings=sec_findings,
        )

        return {
            "target_function": target_fn,
            "ingested": ingest_stats,
            "cpg_stats": cpg_stats,
            "graph": graph,
            "cag_prefix": {
                "prefix": cold.prefix,
                "prefix_sha256": cold.prefix_sha256,
                "symbol_count": cold.symbol_count,
                "symbols": cold.symbols,
                "hops": cold.hops,
                "cold_latency_ms": round(cold.latency_ms, 4),
                "warm_latency_ms": round(warm.latency_ms, 4),
                "estimated_tokens": cold.estimated_tokens,
                "label": "REAL (KuzuDB 2-hop Cypher + deterministic sort)",
            },
            "radix_simulation": {
                "block_size_tokens": cfg.block_size_tokens,
                "first_request_hit_ratio": round(float(obs1["request_hit_ratio"]), 4),
                "second_request_hit_ratio": round(float(obs2["request_hit_ratio"]), 4),
                "reused_blocks_second": int(obs2["reused_blocks"]),
                "total_blocks": int(obs2["total_blocks"]),
                "label": "SIMULATED (16-token block prefix-cache model; not GPU HBM)",
            },
            "security_report": sec_report.to_dict(),
            "governance": governance,
        }

    @app.get("/readyz")
    def readyz(response: Response) -> dict[str, Any]:
        cpg_ok = cpg_engine.ping()
        backend_info = inf_router.status()
        has_live_backend = bool(
            backend_info["vllm"].get("available")
            or backend_info["transformers_cpu"].get("available")
            or backend_info["transformers_cpu"].get("local_weights_present")
            or cfg.allow_fallback
            or cfg.inference_backend == "stub"
        )
        ready = cpg_ok and has_live_backend
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "ready": ready,
            "checks": {
                "kuzudb_cpg": cpg_ok,
                "tree_sitter_security_gate": True,
                "inference_backend_ready": has_live_backend,
            },
        }

    @app.get("/status", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def runtime_status() -> dict[str, Any]:
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "environment": cfg.environment,
            "cpg_stats": cpg_engine.stats(),
            "prefix_cache": {
                "cpg_cache_hits": cpg_engine.cache_hits,
                "cpg_cache_misses": cpg_engine.cache_misses,
                "radix_requests": prefix_cache.requests,
                "radix_reused_blocks": prefix_cache.reused_prompt_blocks,
                "radix_total_blocks": prefix_cache.total_prompt_blocks,
            },
            "inference": inf_router.status(),
            "pending_hitl_tickets": len(hitl.list_pending(limit=100)),
        }

    @app.get("/metrics")
    def prometheus_metrics(request: Request) -> Response:
        if cfg.protect_metrics:
            require_auth(request)
        if not cfg.metrics_enabled:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Metrics disabled.")
        payload, content_type = metrics.render_metrics()
        return Response(content=payload, media_type=content_type)

    @app.post("/v1/cpg/ingest", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def cpg_ingest(req: CPGIngestRequest) -> dict[str, Any]:
        result = cpg_engine.ingest_code(req.module_name, req.file_path, req.code_content)
        return {"module_name": req.module_name, "ingested": result, "stats": cpg_engine.stats()}

    @app.post("/v1/cpg/prefix", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def cpg_prefix(req: CPGPrefixRequest) -> dict[str, Any]:
        res = cpg_engine.extract_prefix_with_stats(
            req.target_function, max_hops=req.max_hops, use_cache=req.use_cache
        )
        metrics.record_cpg_traversal(res.latency_ms, res.cache_hit)
        return {
            "target_function": req.target_function,
            "prefix": res.prefix,
            "prefix_sha256": res.prefix_sha256,
            "symbol_count": res.symbol_count,
            "symbols": res.symbols,
            "hops": res.hops,
            "latency_ms": round(res.latency_ms, 4),
            "cache_hit": res.cache_hit,
            "estimated_tokens": res.estimated_tokens,
        }

    @app.post("/v1/gate/verify", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def gate_verify(req: GateVerifyRequest) -> dict[str, Any]:
        verdict = gatekeeper.evaluate_candidate(req.prefix_code, req.infill_code, req.suffix_code)
        findings = [(f["rule_id"], f["severity"]) for f in verdict["security_report"]["findings"]]
        metrics.record_synthesis_event(
            duration_seconds=verdict["security_report"]["latency_ms"] / 1000.0,
            passed_sandbox=bool(verdict["sandbox_valid"] and verdict["security_valid"]),
            requires_hitl=bool(verdict["requires_human_approval"]),
            backend_used="gate_only",
            is_fallback=False,
            security_findings=findings,
        )
        return verdict

    @app.post("/v1/completions", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def completions(req: CompletionRequest) -> dict[str, Any]:
        if len(req.prompt) > cfg.max_prompt_chars:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Prompt exceeds AETHER_MAX_PROMPT_CHARS ({cfg.max_prompt_chars}).",
            )
        max_tok = min(req.max_tokens, cfg.max_tokens)
        stop = (
            tuple(req.stop) if req.stop else ("<|endoftext|>", "<fim_prefix>", "<fim_suffix>", "<|fim_pad|>")
        )
        obs = prefix_cache.observe(req.prompt)
        try:
            inf = inf_router.generate(req.prompt, max_tokens=max_tok, temperature=req.temperature, stop=stop)
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        sec_report = sec_gate.scan(inf.text, infill_only=inf.text)
        metrics.record_synthesis_event(
            duration_seconds=inf.latency_ms / 1000.0,
            passed_sandbox=sec_report.valid,
            kv_hit_ratio=float(obs["request_hit_ratio"]),
            requires_hitl=not sec_report.valid,
            backend_used=inf.backend_used,
            is_fallback=inf.is_fallback,
            security_findings=[(f.rule_id, f.severity) for f in sec_report.findings],
        )
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:16]}",
            "object": "text_completion",
            "model": req.model or inf.model_id,
            "choices": [{"index": 0, "text": inf.text, "finish_reason": "stop"}],
            "usage": {"completion_tokens": inf.tokens_generated},
            "aether": {
                "backend_used": inf.backend_used,
                "is_fallback": inf.is_fallback,
                "latency_ms": round(inf.latency_ms, 4),
                "adapter_active": inf.adapter_active,
                "security_valid": sec_report.valid,
                "security_summary": sec_report.summary,
                "kv_cache_stats": obs,
                "warning": inf.warning,
            },
        }

    @app.post("/v1/infill", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def infill(req: InfillRequest) -> dict[str, Any]:
        cag_prefix = req.cag_prefix or ""
        cpg_meta: dict[str, Any] = {}
        if req.target_function:
            prefix_res = cpg_engine.extract_prefix_with_stats(req.target_function, max_hops=req.max_hops)
            metrics.record_cpg_traversal(prefix_res.latency_ms, prefix_res.cache_hit)
            cag_prefix = f"{cag_prefix}\n\n{prefix_res.prefix}".strip() if cag_prefix else prefix_res.prefix
            cpg_meta = {
                "target_function": req.target_function,
                "symbol_count": prefix_res.symbol_count,
                "traversal_latency_ms": round(prefix_res.latency_ms, 4),
                "cache_hit": prefix_res.cache_hit,
                "prefix_sha256": prefix_res.prefix_sha256,
            }

        if len(cag_prefix) + len(req.prefix_code) + len(req.suffix_code) > cfg.max_prompt_chars:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Combined prompt exceeds AETHER_MAX_PROMPT_CHARS ({cfg.max_prompt_chars}).",
            )

        try:
            result = gatekeeper.execute_governance_pipeline(
                cag_prefix,
                req.prefix_code,
                req.suffix_code,
                max_tokens=min(req.max_tokens, cfg.max_tokens),
                temperature=req.temperature,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        findings = [(f["rule_id"], f["severity"]) for f in result["security_report"]["findings"]]
        metrics.record_synthesis_event(
            duration_seconds=float(result["latency_ms"]) / 1000.0,
            passed_sandbox=bool(result["sandbox_valid"] and result["security_valid"]),
            kv_hit_ratio=float(result["kv_cache_hit_ratio"]),
            requires_hitl=bool(result["requires_human_approval"]),
            backend_used=str(result["backend_used"]),
            is_fallback=bool(result["is_fallback"]),
            security_findings=findings,
        )

        ticket_id: Optional[str] = None
        if result["requires_human_approval"]:
            ticket_id = hitl.create_ticket(
                prefix_sha256=str(result["prefix_sha256"]),
                backend_used=str(result["backend_used"]),
                confidence_score=float(result["confidence_score"]),
                diagnostic=str(result["diagnostic"]),
                findings=list(result["security_report"]["findings"]),
                infill_code=str(result["infill_code"]),
            )
        return {**result, "hitl_ticket_id": ticket_id, "cpg": cpg_meta}

    @app.get("/v1/hitl/pending", dependencies=[Depends(require_auth), Depends(require_rate_limit)])
    def list_hitl_pending(limit: int = 50) -> dict[str, Any]:
        tickets = hitl.list_pending(limit=limit)
        return {"count": len(tickets), "tickets": tickets}

    @app.post(
        "/v1/hitl/{ticket_id}/decide", dependencies=[Depends(require_auth), Depends(require_rate_limit)]
    )
    def decide_hitl_ticket(ticket_id: str, req: HITLDecisionRequest) -> dict[str, Any]:
        updated = hitl.decide(
            ticket_id,
            decision=req.decision,
            decided_by=req.decided_by,
            note=req.note,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Pending HITL ticket '{ticket_id}' not found.",
            )
        return updated

    return app


def get_default_app() -> FastAPI:
    """ASGI entrypoint helper for ``uvicorn src.api:get_default_app --factory``."""
    return create_app()
