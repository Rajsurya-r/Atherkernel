"""Tests for pluggable inference router, vLLM adapter, and CPU/stub fallback."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import Settings
from src.inference import (
    HeuristicFallbackBackend,
    InferenceRouter,
    VLLMBackend,
    _parse_vllm_prefix_cache_metrics,
    build_fim_prompt,
)


def test_fim_prompt_and_vllm_metrics_parser() -> None:
    prompt = build_fim_prompt("# ctx", "def f():\n", "    return 1\n")
    assert prompt.startswith("# ctx\n\n<fim_prefix>")
    assert "<fim_suffix>    return 1\n<fim_middle>" in prompt

    metrics_text = (
        "# HELP vllm:gpu_prefix_cache_hit_rate Cache hit rate\n"
        "vllm:prefix_cache_hits_total 85\n"
        "vllm:prefix_cache_queries_total 100\n"
    )
    parsed = _parse_vllm_prefix_cache_metrics(metrics_text)
    assert parsed["computed_hit_ratio"] == pytest.approx(0.85)


def test_vllm_backend_adapter_mocked() -> None:
    backend = VLLMBackend(base_url="http://vllm.local:8000", model_id="Qwen/Qwen2.5-Coder-1.5B")
    mock_post_resp = MagicMock(status_code=200)
    mock_post_resp.json.return_value = {
        "choices": [{"text": "    return x + 1<|endoftext|>ignored"}],
        "usage": {"completion_tokens": 5},
    }
    mock_metrics_resp = MagicMock(status_code=200, text="vllm:gpu_prefix_cache_hit_rate 0.72\n")

    with (
        patch("src.inference.requests.post", return_value=mock_post_resp) as post_mock,
        patch("src.inference.requests.get", return_value=mock_metrics_resp),
    ):
        res = backend.generate("<fim_prefix>def f(x):\n<fim_suffix><fim_middle>", max_tokens=32)

    assert post_mock.called
    assert res.text == "    return x + 1"
    assert res.backend_used == "vllm"
    assert res.is_fallback is False
    assert res.tokens_generated == 5
    assert res.kv_cache_stats["computed_hit_ratio"] == pytest.approx(0.72)


def test_router_fallback_and_strict_mode() -> None:
    cfg_fallback = Settings(
        inference_backend="vllm",
        vllm_base_url=None,
        allow_fallback=True,
        auth_required=False,
    )
    router = InferenceRouter(settings=cfg_fallback)
    res = router.generate("<fim_prefix>def check() -> bool:\n<fim_suffix><fim_middle>")
    assert res.is_fallback is True
    assert res.backend_used == "heuristic_fallback"
    assert "return False" in res.text
    assert res.warning is not None

    cfg_strict = Settings(
        inference_backend="vllm",
        vllm_base_url=None,
        allow_fallback=False,
        auth_required=False,
    )
    strict_router = InferenceRouter(settings=cfg_strict)
    with pytest.raises(RuntimeError, match="No inference backend available"):
        strict_router.generate("hello")


def test_heuristic_fallback_respects_indentation() -> None:
    fb = HeuristicFallbackBackend()
    out = fb.generate("<fim_prefix>class A:\n    def f(self) -> int:\n<fim_suffix><fim_middle>")
    assert out.text == "        return 0\n"
    assert out.is_fallback is True
    assert out.latency_ms >= 0.0
