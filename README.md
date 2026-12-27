[![AetherKernel CI Pipeline](https://github.com/Rajsurya-r/Atherkernel/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajsurya-r/Atherkernel/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2ea043?logo=githubpages&logoColor=white)](https://rajsurya-r.github.io/Atherkernel/)
[![Deploy to Render](https://img.shields.io/badge/Deploy%20API%2BUI-Render%20Free-46E3B7?logo=render&logoColor=000)](https://render.com/deploy?repo=https://github.com/Rajsurya-r/Atherkernel)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-58a6ff.svg)](https://github.com/Rajsurya-r/Atherkernel/releases/tag/v1.0.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

# AetherKernel

A production-grade prototype for speculative code-synthesis governance combining an embedded **KùzuDB + Tree-sitter Code Property Graph (CPG)**, deterministic lexicographical **Cache-Augmented Generation (CAG)** prefixing, an interactive **Web Dashboard UI**, a hardened **FastAPI** runtime with optional **vLLM** adapter and CPU/stub fallback, a **Tree-sitter AST security gate** (`AK-SEC-001`–`AK-SEC-012`), a SQLite-backed **Human-in-the-Loop (HITL)** queue, reproducible **DoRA/LoRA FIM** training, and **Prometheus + Grafana** DORA telemetry.

> **Audit Note:** Previous READMEs and demo scripts contained hardcoded benchmark claims (`87.4%` KV hit, `182 ms` TTFT, `6.8%` CFR, `3.8 ms`, `94.8%` AST pass), hardcoded `E:\` paths, and references to a non-existent React/Vite frontend. All fabricated claims, fake fallbacks, default API keys, and hardcoded paths have been removed. See [docs/AUDIT.md](docs/AUDIT.md) and [CHANGELOG.md](CHANGELOG.md).

---

## Interactive Web UI Demo

**Try it publicly right now (no GPU, no login):** [https://rajsurya-r.github.io/Atherkernel/](https://rajsurya-r.github.io/Atherkernel/)

Deploy your own free public API+UI backend in one click:
- **Render (Free Docker):** `render.yaml` — [Deploy to Render](https://render.com/deploy?repo=https://github.com/Rajsurya-r/Atherkernel)
- **Railway:** `railway.json` (Dockerfile builder, `/health` probe)
- **Hugging Face Spaces (Free CPU Docker):** `deploy/huggingface_space/README.md` (`PORT=7860`, `AETHER_DEMO_MODE=true`)

![AetherKernel Interactive Demo](docs/assets/demo.gif)

| Workbench & 2-Hop CPG Graph | Tree-sitter Security Gate (`AK-SEC-*`) |
| :---: | :---: |
| ![Workbench Dashboard](docs/assets/dashboard.png) | ![Security Gate Findings](docs/assets/security_gate.png) |
| **CAG Prefix & FIM Infill Sandbox** | **Health Probes & Prometheus Telemetry** |
| ![Infill Demo](docs/assets/infill_demo.png) | ![Health and Telemetry](docs/assets/metrics_health.png) |

Every panel clearly distinguishes **`REAL`** (executed live by KùzuDB, Tree-sitter, and `ast.parse+compile`) from **`SIMULATED`** (16-token Radix KV block model or offline heuristic infill fallback).

---

## Architecture

```mermaid
flowchart TD
    Client["Client / IDE / CI"] -->|"X-API-Key or Bearer + X-Request-ID"| API["FastAPI Gateway (src/api.py)"]
    API -->|"Rate Limit · Body Limit · JSON Logs · Security Headers"| Route["Route Handlers"]

    Route -->|"POST /v1/cpg/ingest & /prefix"| CPG["AetherCPG (KuzuDB + Tree-sitter)"]
    CPG -->|"2-Hop Cypher + Lex Sort + LRU Cache"| Prefix["Deterministic CAG Prefix + SHA-256"]

    Route -->|"POST /v1/infill & /v1/completions"| Gate["AetherGatekeeper (src/agent_gatekeeper.py)"]
    Prefix --> Gate
    Gate -->|"FIM Prompt"| Inf["InferenceRouter (src/inference.py)"]

    Inf -->|"1. Optional HTTP + /metrics"| VLLM["vLLM OpenAI Server (GPU, Prefix Caching)"]
    Inf -->|"2. Local HF + PEFT DoRA"| HF["Transformers CPU/GPU Backend"]
    Inf -->|"3. Explicit Offline Mode"| Stub["HeuristicFallbackBackend"]

    VLLM --> Verify["Verification & Governance"]
    HF --> Verify
    Stub --> Verify

    Verify --> Sandbox["ast.parse + compile() Sandbox"]
    Verify --> Sec["TreeSitterSecurityGate (AK-SEC-001..012)"]
    Sandbox --> Score["Confidence Score + HITL Threshold"]
    Sec --> Score

    Score -->|"confidence < 0.85 or violation"| HITL["SQLite HITL Queue (src/hitl_store.py)"]
    Score -->|"GET /metrics"| Prom["Prometheus (9090) -> Grafana (3000)"]
```

Detailed module breakdown: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Operational manual: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

---

## Reproduce in Under 10 Minutes (CPU, No GPU Required)

```bash
# 1. Clone and enter repository
git clone https://github.com/Rajsurya-r/Atherkernel.git
cd Atherkernel

# 2. Create virtual environment and install lean core + dev dependencies (~2 min)
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest pytest-cov httpx ruff mypy bandit PyYAML

# 3. Configure environment (zero default API keys or passwords committed)
cp .env.example .env
export AETHER_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export GRAFANA_ADMIN_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export AETHER_DEMO_MODE=true
export AETHER_INFERENCE_BACKEND=stub

# 4. Run tests (85% coverage gate), lint, typecheck, and security checks (~1 min)
python -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-fail-under=85
ruff check src train eval tests scripts serve_model.py main.py eval_benchmarks.py run_exam_demo.py
mypy src
bandit -c pyproject.toml -r src train eval scripts serve_model.py main.py eval_benchmarks.py run_exam_demo.py -ll

# 5. Start the FastAPI server + Web UI Dashboard
uvicorn src.api:get_default_app --factory --host 127.0.0.1 --port 8000 &
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/readyz
# Open http://127.0.0.1:8000/ (Web Dashboard) or http://127.0.0.1:8000/docs (OpenAPI)
curl -s -X POST http://127.0.0.1:8000/v1/gate/verify \
  -H "X-API-Key: $AETHER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prefix_code":"def f(x):\n","infill_code":"    return eval(x)\n","suffix_code":""}'

# 6. Run the 4-axis evaluation harness (install requirements-ml.txt for Axis D)
pip install -r requirements-ml.txt
python -m eval.run_eval          # Full run (~1 min on CPU)
# Output written to eval/results/latest_results.json and latest_summary.md

# 7. Optional: Full observability stack via Docker Compose
docker compose up -d --build
# API: http://127.0.0.1:8000/docs | Prometheus: http://127.0.0.1:9090 | Grafana: http://127.0.0.1:3000
```

### Optional GPU Serving (vLLM PagedAttention v2)

On Linux hosts with an NVIDIA GPU and Container Toolkit:

```bash
pip install -r requirements-vllm.txt
docker compose -f docker-compose.yml -f docker-compose.vllm.yml up -d
```

`VLLMBackend` connects to `AETHER_VLLM_BASE_URL`, sends OpenAI-compatible `/v1/completions` requests with canonical FIM delimiters, and scrapes `/metrics` for real `vllm:gpu_prefix_cache_hit_rate` telemetry. When no vLLM server is reachable, `InferenceRouter` transparently falls back to `TransformersCPUBackend` (if weights are cached in `HF_HOME`) or `HeuristicFallbackBackend` (explicitly labeled `is_fallback: true`).

---

## Real Measured Evaluation Results

All tables below are generated verbatim by `python -m eval.run_eval` (`eval/results/latest_summary.md`) on `Windows-11-10.0.26300-SP0`, Python `3.12.10`, 16 logical CPUs, 15.4 GB RAM (CPU-only, no NVIDIA GPU).

### Axis A — CPG & Deterministic CAG Prefix Reuse

Corpus: `13` Python files from `src/` and `train/` (`127` functions, `101` `CALLS` edges). Tokenizer: `blake2b-whitespace-fallback`. KV-cache hit rate is a **16-token Radix block prefix-reuse simulation**, not live GPU vLLM telemetry.

| System | Mean (ms) | p95 (ms) | Peak Mem (KB) | Recall@2-hop | Determinism | Sim KV Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_shuffled_rag` | 0.0466 | 0.0692 | 1771.23 | 100.0% | 0.0% | 10.8% |
| `ablation_kuzu_1hop_cached` | 0.4817 | 5.0424 | 43.33 | 96.9% | 100.0% | 86.1% |
| `ablation_kuzu_2hop_unsorted_cold` | 5.5508 | 6.6979 | 44.19 | 100.0% | 100.0% | 85.5% |
| `ablation_kuzu_2hop_sorted_uncached` | 5.6944 | 7.2137 | 44.17 | 100.0% | 100.0% | 85.5% |
| `aetherkernel_2hop_cag_cached` | 0.5020 | 6.3913 | 47.03 | 100.0% | 100.0% | 85.5% |
| `ablation_kuzu_3hop_uncached` | 5.9329 | 7.5485 | 44.17 | 100.0% | 100.0% | 85.5% |

### Axis B — Tree-sitter AST Security Gate (`44` Snippets)

Corpus: `eval/datasets/security_corpus.json` (`24` vulnerable patterns across `code_exec`, `cmd_exec`, `deser`, `reflection`, `sqli`, `secret`, `alias_evasion`, `prompt_injection`, `syntax_broken` + `20` safe lookalikes).

| System | Precision | Recall | F1 | Accuracy | FPR | Mean (ms) | Peak Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_regex_scanner` | 69.2% | 37.5% | 48.6% | 56.8% | 20.0% | 0.0241 | 4.45 |
| `baseline_legacy_stdlib_ast` | 100.0% | 29.2% | 45.2% | 61.4% | 0.0% | 0.2048 | 53.62 |
| `ablation_treesitter_no_alias` | 100.0% | 91.7% | 95.7% | 95.5% | 0.0% | 0.6909 | 30.60 |
| `ablation_treesitter_no_syntax_block` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.6869 | 29.68 |
| `aetherkernel_treesitter_full` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.8097 | 29.68 |

### Axis C — HumanEval-FIM Execution Benchmark (`164` Tasks)

Dataset: MIT-licensed `openai/human-eval` (`eval/datasets/HumanEval.jsonl.gz`) converted to Fill-in-the-Middle and verified with real HumanEval unit tests in isolated subprocesses (`timeout=2.5s`).

| System | Pass@1 | AST Valid | Sec Clean | CFR (Syntax) | Mean Gen (ms) | Peak Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_pass_stub` | 0.6% | 92.7% | 99.4% | 7.3% | 0.0034 | 106.21 |
| `baseline_heuristic_template` | 0.6% | 92.7% | 99.4% | 7.3% | 0.1457 | 76.19 |
| `reference_oracle_ground_truth` | 100.0% | 100.0% | 99.4% | 0.0% | 0.0043 | 131.93 |

### Axis D — DoRA vs LoRA Smoke Ablation (Tiny `Qwen2Config`, CPU)

Architectural verification using identical seed (`42`), `5` epochs, `r=16`, `alpha=32`, and real AST-extracted FIM triples from `src/` with completion-only `labels=-100` masking (not full `Qwen2.5-Coder-1.5B` training).

| Method | Trainable Params | Magnitude Params | Init Train Loss | Final Train Loss | Init Val Loss | Final Val Loss | Time (s) | Adapter (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lora` | 14336 | 0 | 6.2662 | 5.8878 | 6.2534 | 5.9099 | 0.77 | 64.3 |
| `dora` | 14720 | 384 | 6.2662 | 5.8897 | 6.2534 | 5.9123 | 0.90 | 66.8 |

---

## Limitations & Honest Scope

1. **No GPU / live vLLM run in this environment:** This machine has no NVIDIA CUDA GPU. `VLLMBackend` is implemented and unit-tested against mocked HTTP responses and Prometheus text payloads, but live PagedAttention v2 GPU TTFT and `vllm:gpu_prefix_cache_hit_rate` require a CUDA host via `docker-compose.vllm.yml`.
2. **Simulated Radix prefix hit rate:** Axis A's `85.5%` KV-cache hit rate measures exact 16-token prefix block sharing using a deterministic simulator (`blake2b-whitespace-fallback`), not GPU HBM memory bandwidth.
3. **HumanEval baselines vs trained 1.5B model:** Axis C evaluates the `pass` stub, `HeuristicFallbackBackend`, and ground-truth reference oracle against all 164 real unit tests. Full `Qwen/Qwen2.5-Coder-1.5B` base vs LoRA vs DoRA Pass@1 accuracy requires downloading ~3.1 GB weights and GPU fine-tuning.
4. **Tiny smoke DoRA ablation:** Axis D verifies DoRA magnitude-vector parameterization (`+384` magnitude params), completion-only loss masking, loss decrease, and adapter reload on a 2-layer `Qwen2Config`. It does not claim full-scale 1.5B superiority over LoRA.
5. **Security gate scope:** Achieving 100% F1 on the 44-snippet benchmark confirms rule coverage and lookalike handling; static AST analysis cannot stop arbitrary obfuscated runtime exploits, dynamic dataflow tainting across modules, or malicious logic flaws.
6. **Single-process persistence:** Embedded KùzuDB and SQLite HITL storage are designed for single-instance prototypes. Horizontal multi-replica scaling requires an external graph/relational store and shared rate-limiter backend (e.g., Redis).
7. **Python-only parsing:** Both CPG extraction and the Tree-sitter security gate currently target Python source code only.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).
