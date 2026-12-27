# AetherKernel Operational Guide

## 1. Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set a strong AETHER_API_KEY
```

Optional extras:
- ML / DoRA training: `pip install -r requirements-ml.txt`
- GPU vLLM serving (Linux + CUDA): `pip install -r requirements-vllm.txt`

## 2. Running the FastAPI Service

```bash
export AETHER_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export AETHER_INFERENCE_BACKEND=stub   # or auto | vllm | transformers_cpu
uvicorn src.api:get_default_app --factory --host 127.0.0.1 --port 8000
```

Verify probes:
```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/readyz
curl -s http://127.0.0.1:8000/metrics | head -n 20
```

Call protected endpoints with `X-API-Key` or `Authorization: Bearer`:
```bash
curl -s -X POST http://127.0.0.1:8000/v1/cpg/ingest \
  -H "X-API-Key: $AETHER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"module_name":"demo","file_path":"demo.py","code_content":"def helper(x):\n    return x+1\ndef run(x):\n    return helper(x)\n"}'

curl -s -X POST http://127.0.0.1:8000/v1/infill \
  -H "X-API-Key: $AETHER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"target_function":"run","prefix_code":"def caller(x: int) -> int:\n","suffix_code":""}'
```

## 3. Running Reproducible DoRA / LoRA Training

CPU architecture smoke verification (seconds):
```bash
python -m train.train_dora_fim --method dora --dataset-dir src --epochs 2 --smoke-tiny --output-dir ./tmp_dora_smoke
```

Full GPU training on `Qwen/Qwen2.5-Coder-1.5B` (e.g., Colab/Kaggle T4 or CUDA host):
```bash
python -m train.train_dora_fim \
  --method dora \
  --model-name Qwen/Qwen2.5-Coder-1.5B \
  --dataset-dir /path/to/your/python/repo \
  --epochs 2 --batch-size 2 --grad-accum 4 --lr 2e-4 --seed 42 \
  --output-dir ./aether_dora_adapter
```

Set `HF_HOME` to control where Hugging Face downloads/caches weights (no hardcoded paths).

## 4. Running the Evaluation Harness

```bash
python -m eval.run_eval --quick   # Fast CI smoke subset
python -m eval.run_eval           # Full 4-axis benchmark (all 164 HumanEval tasks)
```

Outputs are written to `eval/results/latest_results.json`, `eval/results/latest_summary.md`, and `eval/results/axis_*.csv`.

## 5. Docker Compose Stack

```bash
cp .env.example .env
# Set strong values for AETHER_API_KEY and GRAFANA_ADMIN_PASSWORD in .env
docker compose up -d --build
```

- Runtime API & OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Prometheus: `http://127.0.0.1:9090`
- Grafana (auto-provisioned dashboard `AetherKernel DORA & Runtime Telemetry`): `http://127.0.0.1:3000`

For Linux GPU hosts with NVIDIA Container Toolkit:
```bash
docker compose -f docker-compose.yml -f docker-compose.vllm.yml up -d
```
