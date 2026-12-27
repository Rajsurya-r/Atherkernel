# AetherKernel Architecture Specification

AetherKernel is a modular speculative code-synthesis and governance runtime built in Python. It combines an embedded columnar Code Property Graph (KùzuDB + Tree-sitter), deterministic lexicographical Cache-Augmented Generation (CAG) prefixing, a pluggable inference router (optional vLLM PagedAttention v2 adapter, local Hugging Face Transformers CPU/GPU backend, and explicit offline stub fallback), a Tree-sitter AST security gatekeeper, a SQLite-backed Human-in-the-Loop (HITL) queue, reproducible DoRA/LoRA FIM training, and Prometheus/Grafana DORA telemetry.

## End-to-End Runtime Flow

```mermaid
flowchart TD
    Client["Client / IDE / CI Pipeline"] -->|"X-API-Key / Bearer + X-Request-ID"| API["FastAPI Gateway (src/api.py)"]
    API -->|"Token-bucket limiter + body limit + JSON logs"| Router["Endpoint Router"]

    Router -->|"POST /v1/cpg/ingest & /prefix"| CPG["AetherCPG (KuzuDB + Tree-sitter)"]
    CPG -->|"2-Hop Cypher + Lex Sort + LRU Cache"| Prefix["Deterministic CAG Prefix + SHA-256"]

    Router -->|"POST /v1/infill & /v1/completions"| Gate["AetherGatekeeper (src/agent_gatekeeper.py)"]
    Prefix --> Gate
    Gate -->|"FIM Prompt"| Inf["InferenceRouter (src/inference.py)"]

    Inf -->|"1. Optional HTTP + /metrics"| VLLM["vLLM Server (GPU, Prefix Caching)"]
    Inf -->|"2. Local HF + PEFT DoRA"| HF["Transformers CPU/GPU Backend"]
    Inf -->|"3. Explicit Offline Mode"| Stub["HeuristicFallbackBackend"]

    VLLM --> Verify["Verification Stage"]
    HF --> Verify
    Stub --> Verify

    Verify --> Compile["ast.parse + compile() Sandbox"]
    Verify --> Sec["TreeSitterSecurityGate (AK-SEC-001..012)"]
    Compile --> Score["Confidence Scorer + HITL Policy"]
    Sec --> Score

    Score -->|"confidence < 0.85 or violation"| HITL["SQLite HITL Queue (src/hitl_store.py)"]
    Score -->|"Prometheus /metrics"| Prom["Prometheus (9090) -> Grafana (3000)"]
```

## Module Responsibilities

| Module | File | Responsibility |
| :--- | :--- | :--- |
| Config | `src/config.py` | Typed `pydantic-settings` config sourced from `AETHER_*`, `HF_HOME`, `TORCH_HOME`, and `.env`. |
| Logging | `src/logging_config.py` | Single-line JSON structured logs, `X-Request-ID` contextvar, automatic secret redaction. |
| CPG Engine | `src/cpg_engine.py` | Tree-sitter Python extraction into KùzuDB (`Module`, `Class`, `Function`, `CONTAINS`, `DEFINES`, `HAS_METHOD`, `CALLS`, `IMPORTS`, `INHERITS`), idempotent re-ingestion, LRU prefix cache, and `RadixPrefixCache` block simulator. |
| Security Gate | `src/security_gate.py` | Tree-sitter CST security rules (`AK-SEC-001`–`AK-SEC-012`), import/variable alias tracking, syntax error scanning, prompt-injection comment detection, and safe `ast.parse`+`compile` sandbox. |
| Inference | `src/inference.py` | `VLLMBackend` (OpenAI-compatible `/v1/completions` + `/metrics` scraping), `TransformersCPUBackend` (lazy-loaded HF + PEFT DoRA), `HeuristicFallbackBackend` (explicit fallback), and `InferenceRouter`. |
| Gatekeeper | `src/agent_gatekeeper.py` | Coordinates FIM prompt construction, inference, compilation sandbox, Tree-sitter security gate, confidence scoring, and HITL escalation. |
| HITL Store | `src/hitl_store.py` | Thread-safe SQLite ticket store using parameterized queries only (`pending` -> `approved` / `rejected`). |
| Telemetry | `src/telemetry_dora.py` | Prometheus counters/gauges/histograms for DORA metrics, CPG traversal latency, security blocks by rule, fallback counts, and HTTP latency. |
| HTTP API | `src/api.py` | FastAPI app factory with auth, rate limiting, security headers, XSS-escaped status UI, `/healthz`, `/readyz`, `/status`, `/metrics`, and `/v1/*` endpoints. |
| Training | `train/prepare_fim_data.py`, `train/train_dora_fim.py` | Leakage-free AST-based FIM dataset prep, completion-only loss masking, reproducible DoRA/LoRA training, and `training_manifest.json` output. |
| Evaluation | `eval/run_eval.py` | 4-axis benchmark harness covering CPG/CAG prefix reuse, security gate accuracy, HumanEval-FIM unit tests, and DoRA vs LoRA smoke ablation. |

## Security Controls

- **Fail-closed API auth:** When `AETHER_AUTH_REQUIRED=true` (default), protected endpoints return `503` if no API key is configured and `401` on missing/invalid keys via `secrets.compare_digest`.
- **Rate limiting & payload bounds:** Per-client token bucket (`429` + `Retry-After` + `X-RateLimit-*`) and `Content-Length` enforcement (`413`).
- **Response hardening:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, strict CSP on HTML, and `html.escape()` on all dynamic UI fields.
- **No dynamic code execution in gatekeeper:** Generated infill is checked with Tree-sitter CST and `ast.parse`/`compile`, never `eval`/`exec`.
- **Container hardening:** Multi-stage slim image, non-root `aether` user, `no-new-privileges:true`, read-only config/dashboard mounts.
