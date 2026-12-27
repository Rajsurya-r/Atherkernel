# Changelog

All notable changes to AetherKernel are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27

### Added
- **Interactive Web Dashboard UI** (`src/static/`): Dark-mode workbench with interactive layered SVG Code Property Graph viewer, clickable node inspector, 2-hop dependency highlight, Tree-sitter security findings table, deterministic CAG prefix & FIM infill sandbox, and live health/Prometheus telemetry panel — served directly from `GET /` and `GET /demo` with strict CSP and zero external CDNs.
- **Sandboxed Public Demo Mode** (`AETHER_DEMO_MODE=true`): `GET /api/demo/info`, `POST /api/demo/analyze`, and `GET /api/demo/metrics` using ephemeral per-request KùzuDB instances, tight input-length limits, dedicated rate limiting, and explicit `REAL` vs `SIMULATED` badges on every output.
- **Static Public Demo Bundle** (`docs/pages/`): GitHub Pages deployment for zero-cost public HTTPS access to precomputed real KùzuDB/Tree-sitter traces and measured 4-axis benchmarks, plus optional live API connector.
- **Hardened FastAPI Runtime** (`src/api.py`): Fail-closed constant-time API key auth (`X-API-Key` / `Authorization: Bearer`), per-client token-bucket rate limiter (`429` + `Retry-After` + `X-RateLimit-*`), structured JSON logging with `X-Request-ID` correlation and secret redaction, request body size limits (`413`), security headers, XSS-escaped rendering, `/health`, `/healthz`, `/readyz`, `/status`, `/metrics`, and SQLite-backed HITL review queue (`src/hitl_store.py`).
- **KùzuDB + Tree-sitter CPG Engine** (`src/cpg_engine.py`): Full extraction of `Module`, `Class`, `Function` (`async def` + methods), `CONTAINS`, `DEFINES`, `HAS_METHOD`, `CALLS`, `IMPORTS`, `INHERITS`, idempotent content-hash ingestion, LRU prefix caching, path-traversal-safe directory ingestion, graph JSON export, and `RadixPrefixCache` 16-token block simulator.
- **Tree-sitter AST Security Gate** (`src/security_gate.py`): 12 rules (`AK-SEC-001`–`AK-SEC-012`) with import/variable alias tracking, syntax-error CST scanning, prompt-injection detection, secret redaction, and safe `ast.parse`+`compile` sandbox.
- **Pluggable Inference Router** (`src/inference.py`): Optional `VLLMBackend` (OpenAI-compatible `/v1/completions` + `/metrics` scraping), `TransformersCPUBackend` (lazy HF + PEFT DoRA loader), and explicit `HeuristicFallbackBackend`.
- **Reproducible DoRA/LoRA FIM Training** (`train/prepare_fim_data.py`, `train/train_dora_fim.py`): Zero-leakage SHA-256 train/val split, completion-only `labels=-100` masking, deterministic seeding, `--method dora|lora`, CPU/GPU fallback, `--smoke-tiny` CI check, and `training_manifest.json`.
- **4-Axis Evaluation Harness** (`eval/run_eval.py`): CPG/CAG prefix reuse, 44-snippet security gate corpus, all 164 MIT `openai/human-eval` FIM tasks with real unit tests, and tiny `Qwen2Config` DoRA vs LoRA smoke ablation.
- **Free-Tier Hosting & Observability**: Multi-stage non-root `Dockerfile` honoring `${PORT:-8000}`, `docker-compose.yml` (API + Prometheus + provisioned Grafana dashboard), optional `docker-compose.vllm.yml`, `render.yaml`, `railway.json`, and `deploy/huggingface_space/README.md`.
- **CI/CD Pipeline**: Python 3.11 + 3.12 matrix with `ruff`, `mypy`, `pytest` **85% coverage gate**, eval smoke, `bandit`, `pip-audit`, hardcoded-path/default-secret checks, Compose validation, and Docker container smoke tests against `/health`, `/docs`, `/metrics`, `/status` (401/200), and `/api/demo/analyze`.

### Security & Fixes
- Removed all hardcoded `E:\` paths and default API keys/passwords from source, `docker-compose.yml`, and `.env.example`.
- Rejected wildcard `*` origins in CORS configuration and enforced `allow_credentials=False`.
- Replaced fabricated/hardcoded README metrics and legacy fallback infill with measured evaluation outputs and honest `REAL` vs `SIMULATED` labeling.
- Renamed `LICENSE.txt` to `LICENSE` (MIT) and documented full audit in `docs/AUDIT.md`.
