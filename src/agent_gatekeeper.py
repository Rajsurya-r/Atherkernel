"""Multi-agent verification & governance gatekeeper for AetherKernel.

Orchestrates inference via ``InferenceRouter``, validates reconstructed code
inside the Python AST compilation sandbox, scans with ``TreeSitterSecurityGate``,
computes a calibrated confidence score, tracks block-level prefix reuse, and
routes low-confidence or blocked completions to Human-in-the-Loop review.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

from src.config import Settings, get_settings
from src.cpg_engine import RadixPrefixCache
from src.inference import InferenceResult, InferenceRouter, build_fim_prompt
from src.security_gate import (
    SecurityReport,
    TreeSitterSecurityGate,
    verify_compilation_sandbox,
)

_STUB_PATTERN = re.compile(r"\b(?:TODO|FIXME|NotImplementedError|pass)\b|\.\.\.")


class AetherGatekeeper:
    """Executes inference, AST compilation verification, and Tree-sitter security gating."""

    def __init__(
        self,
        model_identifier: Optional[str] = None,
        *,
        settings: Optional[Settings] = None,
        router: Optional[InferenceRouter] = None,
        security_gate: Optional[TreeSitterSecurityGate] = None,
        prefix_cache: Optional[RadixPrefixCache] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_identifier = model_identifier or self.settings.model_id
        self.router = router or InferenceRouter(settings=self.settings)
        self.security_gate = security_gate or TreeSitterSecurityGate(
            strict_imports=self.settings.strict_imports,
            max_infill_lines=self.settings.max_infill_lines,
        )
        self.prefix_cache = prefix_cache or RadixPrefixCache(block_size=self.settings.block_size_tokens)

    def request_speculative_infill(
        self,
        cag_prefix: str,
        prefix_code: str,
        suffix_code: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> InferenceResult:
        """Build deterministic FIM prompt and dispatch to configured inference backend."""
        prompt = build_fim_prompt(cag_prefix, prefix_code, suffix_code)
        prefix_sha256 = hashlib.sha256(cag_prefix.encode("utf-8")).hexdigest()
        return self.router.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            prefix_sha256=prefix_sha256,
        )

    @staticmethod
    def verify_compilation_sandbox(prefix: str, infill: str, suffix: str) -> tuple[bool, str]:
        """Validate reconstructed code parses and compiles to bytecode without execution."""
        return verify_compilation_sandbox(prefix, infill, suffix)

    def verify_security_ast(self, code_str: str, *, infill_only: Optional[str] = None) -> tuple[bool, str]:
        """Run Tree-sitter AST security gate and return ``(is_clean, summary)``."""
        report = self.security_gate.scan(code_str, infill_only=infill_only)
        return report.valid, report.summary

    def scan_security_report(self, code_str: str, *, infill_only: Optional[str] = None) -> SecurityReport:
        """Return full structured ``SecurityReport`` with line numbers and rule IDs."""
        return self.security_gate.scan(code_str, infill_only=infill_only)

    def evaluate_candidate(
        self,
        prefix_code: str,
        infill_code: str,
        suffix_code: str,
    ) -> dict[str, Any]:
        """Score a candidate infill without invoking an inference engine."""
        reconstructed = f"{prefix_code}\n{infill_code}\n{suffix_code}"
        passed_compile, compile_msg = self.verify_compilation_sandbox(prefix_code, infill_code, suffix_code)
        sec_report = self.scan_security_report(reconstructed, infill_only=infill_code)

        if not sec_report.valid:
            confidence = 0.10
        elif not passed_compile:
            confidence = 0.20
        else:
            confidence = 0.95
            if _STUB_PATTERN.search(infill_code):
                confidence -= 0.20
            if sec_report.findings:
                # Non-blocking MEDIUM/LOW warnings reduce confidence
                confidence -= 0.10 * min(len(sec_report.findings), 3)
        confidence = round(max(0.0, min(1.0, confidence)), 4)

        requires_hitl = (
            (not passed_compile) or (not sec_report.valid) or (confidence < self.settings.hitl_threshold)
        )
        diagnostic = compile_msg if not passed_compile else sec_report.summary

        return {
            "sandbox_valid": passed_compile,
            "security_valid": sec_report.valid,
            "diagnostic": diagnostic,
            "security_report": sec_report.to_dict(),
            "confidence_score": confidence,
            "requires_human_approval": requires_hitl,
        }

    def execute_governance_pipeline(
        self,
        cag_prefix: str,
        prefix_code: str,
        suffix_code: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Execute full inference + AST compile sandbox + Tree-sitter security + HITL gate."""
        prompt = build_fim_prompt(cag_prefix, prefix_code, suffix_code)
        cache_obs = self.prefix_cache.observe(prompt)
        inf = self.request_speculative_infill(
            cag_prefix,
            prefix_code,
            suffix_code,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        verdict = self.evaluate_candidate(prefix_code, inf.text, suffix_code)

        kv_ratio = inf.kv_cache_stats.get("computed_hit_ratio")
        kv_source = "vllm" if kv_ratio is not None else "simulated_radix_block"
        if kv_ratio is None:
            kv_ratio = float(cache_obs["request_hit_ratio"])

        return {
            "infill_code": inf.text,
            "latency_ms": round(inf.latency_ms, 4),
            "backend_used": inf.backend_used,
            "is_fallback": inf.is_fallback,
            "model_id": inf.model_id,
            "adapter_active": inf.adapter_active,
            "prompt_sha256": inf.prompt_sha256,
            "prefix_sha256": inf.prefix_sha256,
            "tokens_generated": inf.tokens_generated,
            "kv_cache_hit_ratio": round(kv_ratio, 4),
            "kv_cache_metric_source": kv_source,
            "kv_cache_stats": cache_obs,
            "warning": inf.warning,
            **verdict,
        }
