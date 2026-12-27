"""Pluggable inference backends: optional vLLM adapter, Transformers CPU/GPU, and explicit stub.

Ensures every response honestly reports ``backend_used`` and ``is_fallback`` with
real wall-clock latency measurements. Never fakes vLLM metrics or hides fallbacks.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import requests

from src.config import Settings, get_settings
from src.logging_config import log_event

logger = logging.getLogger(__name__)

DEFAULT_STOP_TOKENS = ("<|endoftext|>", "<fim_prefix>", "<fim_suffix>", "<|fim_pad|>")


def build_fim_prompt(cag_prefix: str, prefix_code: str, suffix_code: str) -> str:
    """Format canonical Qwen/StarCoder Fill-in-the-Middle prompt with CAG prefix."""
    header = f"{cag_prefix}\n\n" if cag_prefix.strip() else ""
    return f"{header}<fim_prefix>{prefix_code}<fim_suffix>{suffix_code}<fim_middle>"


def _trim_stop_tokens(text: str, stop_tokens: tuple[str, ...] = DEFAULT_STOP_TOKENS) -> str:
    result = text
    for token in stop_tokens:
        if token in result:
            result = result.split(token, 1)[0]
    return result


def _parse_vllm_prefix_cache_metrics(metrics_text: str) -> dict[str, float]:
    """Extract prefix-cache hit rate metrics from a vLLM Prometheus text payload."""
    parsed: dict[str, float] = {}
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:gpu_prefix_cache_hit_rate",
            "vllm:prefix_cache_hit_rate",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
        ):
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        parsed[key] = float(parts[-1])
                    except ValueError:
                        pass
    if "vllm:prefix_cache_hits_total" in parsed and parsed.get("vllm:prefix_cache_queries_total", 0.0) > 0.0:
        parsed["computed_hit_ratio"] = (
            parsed["vllm:prefix_cache_hits_total"] / parsed["vllm:prefix_cache_queries_total"]
        )
    elif "vllm:gpu_prefix_cache_hit_rate" in parsed:
        parsed["computed_hit_ratio"] = parsed["vllm:gpu_prefix_cache_hit_rate"]
    elif "vllm:prefix_cache_hit_rate" in parsed:
        parsed["computed_hit_ratio"] = parsed["vllm:prefix_cache_hit_rate"]
    return parsed


@dataclass
class InferenceResult:
    """Structured output returned by every inference backend."""

    text: str
    latency_ms: float
    backend_used: str
    is_fallback: bool
    model_id: str
    adapter_active: bool
    prompt_sha256: str
    prefix_sha256: str
    prompt_chars: int
    tokens_generated: int = 0
    kv_cache_stats: dict[str, float] = field(default_factory=dict)
    warning: Optional[str] = None


class InferenceBackend(ABC):
    """Abstract base class for AetherKernel code-infilling backends."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this backend can serve requests immediately."""

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Return health/configuration metadata for ``/readyz`` and ``/status``."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        prefix_sha256: str = "",
    ) -> InferenceResult:
        """Run code completion/infilling and return an ``InferenceResult``."""


class VLLMBackend(InferenceBackend):
    """Optional OpenAI-compatible vLLM adapter supporting persistent prefix caching."""

    name = "vllm"

    def __init__(
        self,
        base_url: str,
        model_id: str,
        timeout_seconds: float = 30.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def is_available(self) -> bool:
        try:
            resp = requests.get(
                f"{self.base_url}/health",
                headers=self._headers(),
                timeout=2.0,
            )
            if resp.status_code == 200:
                return True
            models_resp = requests.get(
                f"{self.base_url}/v1/models",
                headers=self._headers(),
                timeout=2.0,
            )
            return models_resp.status_code == 200
        except requests.RequestException:
            return False

    def fetch_prefix_cache_metrics(self) -> dict[str, float]:
        try:
            resp = requests.get(
                f"{self.base_url}/metrics",
                headers=self._headers(),
                timeout=2.0,
            )
            if resp.status_code == 200:
                return _parse_vllm_prefix_cache_metrics(resp.text)
        except requests.RequestException:
            pass
        return {}

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model_id": self.model_id,
            "available": self.is_available(),
            "prefix_caching_capable": True,
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        prefix_sha256: str = "",
    ) -> InferenceResult:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": list(stop),
        }
        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/v1/completions",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            raise RuntimeError(f"vLLM returned HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        choice = body["choices"][0]
        text = _trim_stop_tokens(str(choice.get("text", "")), stop)
        usage = body.get("usage") or {}
        tokens_generated = int(usage.get("completion_tokens", max(0, len(text.split()))))
        kv_metrics = self.fetch_prefix_cache_metrics()
        return InferenceResult(
            text=text,
            latency_ms=duration_ms,
            backend_used=self.name,
            is_fallback=False,
            model_id=self.model_id,
            adapter_active=False,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            prefix_sha256=prefix_sha256,
            prompt_chars=len(prompt),
            tokens_generated=tokens_generated,
            kv_cache_stats=kv_metrics,
        )


class TransformersCPUBackend(InferenceBackend):
    """Local Hugging Face ``transformers`` + optional PEFT DoRA adapter backend.

    Uses ``float32`` on CPU and ``float16``/``bfloat16`` on CUDA without hardcoded
    drive paths. Respects ``HF_HOME`` and ``TORCH_HOME`` environment variables.
    """

    name = "transformers_cpu"

    def __init__(
        self,
        model_id: str,
        adapter_dir: str = "./aether_dora_adapter",
        cache_dir: Optional[str] = None,
        local_files_only: bool = True,
        model_revision: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.model_revision = model_revision or get_settings().model_revision
        self.adapter_dir = adapter_dir
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._tokenizer: Any = None
        self._model: Any = None
        self._adapter_active = False
        self._load_error: Optional[str] = None
        self._device = "cpu"

    def _hub_dir(self) -> Optional[str]:
        if not self.cache_dir:
            return None
        base = Path(self.cache_dir)
        return str(base) if base.name == "hub" else str(base / "hub")

    def _has_local_weights(self) -> bool:
        hub_str = self._hub_dir()
        if not hub_str:
            return False
        hub_dir = Path(hub_str)
        model_folder = hub_dir / f"models--{self.model_id.replace('/', '--')}"
        if not model_folder.is_dir():
            return Path(self.model_id).is_dir()
        blobs = model_folder / "blobs"
        if not blobs.is_dir():
            return False
        return any(
            p.is_file() and not p.name.endswith(".incomplete") and p.stat().st_size > 1_000_000
            for p in blobs.iterdir()
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            hub_cache = self._hub_dir()
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.model_revision,
                cache_dir=hub_cache,
                local_files_only=self.local_files_only,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.model_revision,
                torch_dtype=dtype,
                cache_dir=hub_cache,
                local_files_only=self.local_files_only,
            )
            base_model.to(self._device)
            base_model.eval()

            adapter_path = Path(self.adapter_dir)
            if adapter_path.is_dir() and (adapter_path / "adapter_config.json").is_file():
                from peft import PeftModel

                self._model = PeftModel.from_pretrained(base_model, str(adapter_path))
                self._adapter_active = True
            else:
                self._model = base_model
                self._adapter_active = False
            self._load_error = None
        except Exception as exc:
            self._load_error = str(exc)
            raise

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        if self.local_files_only:
            return self._has_local_weights()
        return True

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model_id": self.model_id,
            "adapter_dir": self.adapter_dir,
            "adapter_active": self._adapter_active,
            "device": self._device,
            "loaded": self._model is not None,
            "local_weights_present": self._has_local_weights(),
            "last_error": self._load_error,
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        prefix_sha256: str = "",
    ) -> InferenceResult:
        import torch

        self._ensure_loaded()
        t0 = time.perf_counter()
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            outputs = self._model.generate(**inputs, **gen_kwargs)
        prompt_len = int(inputs["input_ids"].shape[-1])
        generated_ids = outputs[0][prompt_len:]
        decoded = self._tokenizer.decode(generated_ids, skip_special_tokens=False)
        cleaned = _trim_stop_tokens(decoded, stop)
        duration_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceResult(
            text=cleaned,
            latency_ms=duration_ms,
            backend_used=self.name,
            is_fallback=False,
            model_id=self.model_id,
            adapter_active=self._adapter_active,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            prefix_sha256=prefix_sha256,
            prompt_chars=len(prompt),
            tokens_generated=int(generated_ids.shape[-1]),
        )


class HeuristicFallbackBackend(InferenceBackend):
    """Deterministic offline stub backend for CI and GPU-free environments.

    Produces a syntactically valid Python infill body matching indentation
    without claiming to be an LLM or inventing fake latencies.
    """

    name = "heuristic_fallback"

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "available": True,
            "is_fallback": True,
            "note": "Deterministic structural fallback; not an LLM inference engine.",
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        prefix_sha256: str = "",
    ) -> InferenceResult:
        t0 = time.perf_counter()
        prefix_code = prompt
        if "<fim_prefix>" in prompt:
            after_pre = prompt.split("<fim_prefix>", 1)[1]
            prefix_code = after_pre.split("<fim_suffix>", 1)[0]

        indent = "    "
        lines = [ln for ln in prefix_code.splitlines() if ln.strip()]
        if lines:
            last = lines[-1]
            leading = len(last) - len(last.lstrip(" "))
            if last.rstrip().endswith(":"):
                indent = " " * (leading + 4)
            elif leading > 0:
                indent = " " * leading

        infill = f"{indent}pass\n"
        # Detect simple boolean return annotation when suffix lacks a return statement
        suffix_code = ""
        if "<fim_suffix>" in prompt:
            after_suf = prompt.split("<fim_suffix>", 1)[1]
            suffix_code = after_suf.split("<fim_middle>", 1)[0]
        if "return " not in suffix_code and re.search(r"->\s*bool\s*:", prefix_code):
            infill = f"{indent}return False\n"
        elif "return " not in suffix_code and re.search(r"->\s*(?:int|float)\s*:", prefix_code):
            infill = f"{indent}return 0\n"
        elif "return " not in suffix_code and re.search(r"->\s*str\s*:", prefix_code):
            infill = f'{indent}return ""\n'

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceResult(
            text=infill,
            latency_ms=duration_ms,
            backend_used=self.name,
            is_fallback=True,
            model_id="heuristic-template-v1",
            adapter_active=False,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            prefix_sha256=prefix_sha256,
            prompt_chars=len(prompt),
            tokens_generated=len(infill.split()),
            warning="Served by deterministic heuristic fallback (no live LLM backend configured).",
        )


class InferenceRouter:
    """Routes completion requests across vLLM, Transformers CPU/GPU, and explicit stub."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        vllm_backend: Optional[VLLMBackend] = None,
        transformers_backend: Optional[TransformersCPUBackend] = None,
        fallback_backend: Optional[HeuristicFallbackBackend] = None,
    ) -> None:
        self.settings = settings or get_settings()
        cache_env = self.settings.configure_cache_env()
        self.vllm = vllm_backend or (
            VLLMBackend(
                base_url=self.settings.vllm_base_url,
                model_id=self.settings.model_id,
                timeout_seconds=self.settings.vllm_timeout_seconds,
                api_key=self.settings.vllm_api_key,
            )
            if self.settings.vllm_base_url
            else None
        )
        self.transformers = transformers_backend or TransformersCPUBackend(
            model_id=self.settings.model_id,
            adapter_dir=self.settings.adapter_dir,
            cache_dir=cache_env["HF_HOME"],
            local_files_only=True,
            model_revision=self.settings.model_revision,
        )
        self.fallback = fallback_backend or HeuristicFallbackBackend()

    def status(self) -> dict[str, Any]:
        return {
            "configured_mode": self.settings.inference_backend,
            "allow_fallback": self.settings.allow_fallback,
            "vllm": self.vllm.status() if self.vllm else {"configured": False, "available": False},
            "transformers_cpu": self.transformers.status(),
            "heuristic_fallback": self.fallback.status(),
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
        prefix_sha256: str = "",
    ) -> InferenceResult:
        mode = self.settings.inference_backend
        tok = max_tokens if max_tokens is not None else self.settings.max_tokens
        temp = temperature if temperature is not None else self.settings.temperature
        errors: list[str] = []

        if mode == "stub":
            return self.fallback.generate(
                prompt, max_tokens=tok, temperature=temp, stop=stop, prefix_sha256=prefix_sha256
            )

        if mode in ("auto", "vllm"):
            if self.vllm is not None:
                try:
                    return self.vllm.generate(
                        prompt, max_tokens=tok, temperature=temp, stop=stop, prefix_sha256=prefix_sha256
                    )
                except Exception as exc:
                    errors.append(f"vllm: {exc}")
                    log_event(logger, logging.WARNING, "vllm_unavailable", f"vLLM failed: {exc}")
            elif mode == "vllm":
                errors.append("vllm: AETHER_VLLM_BASE_URL is not configured")

        if mode in ("auto", "transformers_cpu"):
            if self.transformers.is_available():
                try:
                    return self.transformers.generate(
                        prompt, max_tokens=tok, temperature=temp, stop=stop, prefix_sha256=prefix_sha256
                    )
                except Exception as exc:
                    errors.append(f"transformers_cpu: {exc}")
                    log_event(
                        logger,
                        logging.WARNING,
                        "transformers_unavailable",
                        f"Transformers backend failed: {exc}",
                    )
            elif mode == "transformers_cpu":
                errors.append("transformers_cpu: local model weights not found in HF_HOME")

        if self.settings.allow_fallback:
            res = self.fallback.generate(
                prompt, max_tokens=tok, temperature=temp, stop=stop, prefix_sha256=prefix_sha256
            )
            if errors:
                res.warning = f"Fallback activated after errors: {'; '.join(errors)}"
            return res

        raise RuntimeError(
            f"No inference backend available for mode='{mode}'. Errors: {'; '.join(errors) or 'none'}"
        )
