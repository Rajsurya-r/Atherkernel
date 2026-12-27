"""Environment-driven configuration for AetherKernel.

Replaces all hardcoded filesystem paths and inline constants with typed
settings sourced from environment variables or an optional `.env` file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from ``AETHER_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AETHER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "AetherKernel"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # Storage & Model Paths (no hardcoded drive letters)
    db_path: str = "./aether_kuzu_db"
    hitl_db_path: str = "./aether_hitl.sqlite3"
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B"
    model_revision: str = "df3ce67c0e24480f20468b6ef2894622d69eb73b"
    adapter_dir: str = "./aether_dora_adapter"
    hf_home: Optional[str] = Field(default=None, alias="HF_HOME")
    torch_home: Optional[str] = Field(default=None, alias="TORCH_HOME")

    # Inference Backend
    inference_backend: Literal["auto", "vllm", "transformers_cpu", "stub"] = "auto"
    vllm_base_url: Optional[str] = None
    vllm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    vllm_api_key: Optional[str] = None
    allow_fallback: bool = True
    max_prompt_chars: int = Field(default=32768, ge=128, le=524288)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    max_request_bytes: int = Field(default=262144, ge=1024, le=10485760)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Governance & Security Gate
    hitl_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    max_infill_lines: int = Field(default=120, ge=1, le=2000)
    strict_imports: bool = False

    # Authentication & Rate Limiting
    auth_required: bool = True
    api_key: str = ""
    api_keys: str = ""
    protect_metrics: bool = False
    rate_limit_per_minute: int = Field(default=60, ge=1, le=100000)
    rate_limit_burst: int = Field(default=20, ge=1, le=10000)
    cors_origins: str = ""

    # Public interactive demo mode (no auth on /api/demo/* only; strictly sandboxed & rate-limited)
    demo_mode: bool = False
    demo_max_code_chars: int = Field(default=12000, ge=256, le=65536)
    demo_rate_limit_per_minute: int = Field(default=30, ge=1, le=1000)
    demo_rate_limit_burst: int = Field(default=10, ge=1, le=200)

    # Telemetry & Caching
    metrics_enabled: bool = True
    standalone_metrics_port: int = Field(default=9100, ge=1, le=65535)
    block_size_tokens: int = Field(default=16, ge=1, le=256)
    prefix_cache_max_entries: int = Field(default=256, ge=1, le=10000)

    def get_api_keys(self) -> list[str]:
        """Return configured non-empty API keys from ``AETHER_API_KEYS`` / ``AETHER_API_KEY``."""
        keys: list[str] = []
        if self.api_keys:
            keys.extend(k.strip() for k in self.api_keys.split(",") if k.strip())
        if self.api_key and self.api_key.strip() not in keys:
            keys.append(self.api_key.strip())
        return keys

    def get_cors_origins(self) -> list[str]:
        """Return configured CORS origins, explicitly rejecting wildcard ``*`` entries."""
        origins: list[str] = []
        for raw in self.cors_origins.split(","):
            origin = raw.strip()
            if origin and origin != "*":
                origins.append(origin)
        return origins

    def resolve_hf_cache_dir(self) -> str:
        """Resolve Hugging Face cache directory cross-platform without hardcoded drives."""
        configured = self.hf_home or os.getenv("HF_HOME") or os.getenv("XDG_CACHE_HOME")
        if configured:
            base = Path(configured)
            if "huggingface" not in base.name.lower() and os.getenv("HF_HOME") is None:
                return str(base / "huggingface")
            return str(base)
        return str(Path.home() / ".cache" / "huggingface")

    def resolve_torch_cache_dir(self) -> str:
        """Resolve PyTorch cache directory cross-platform without hardcoded drives."""
        configured = self.torch_home or os.getenv("TORCH_HOME")
        if configured:
            return str(Path(configured))
        return str(Path.home() / ".cache" / "torch")

    def configure_cache_env(self) -> dict[str, str]:
        """Apply resolved cache directories to process environment if unset."""
        hf_dir = self.resolve_hf_cache_dir()
        torch_dir = self.resolve_torch_cache_dir()
        os.environ.setdefault("HF_HOME", hf_dir)
        os.environ.setdefault("TORCH_HOME", torch_dir)
        return {"HF_HOME": os.environ["HF_HOME"], "TORCH_HOME": os.environ["TORCH_HOME"]}


_CACHED_SETTINGS: Optional[Settings] = None


def get_settings(reload: bool = False) -> Settings:
    """Return process settings, optionally reloading from current environment."""
    global _CACHED_SETTINGS
    if _CACHED_SETTINGS is None or reload:
        _CACHED_SETTINGS = Settings()
    return _CACHED_SETTINGS


def reset_settings() -> None:
    """Clear cached settings instance (used in tests)."""
    global _CACHED_SETTINGS
    _CACHED_SETTINGS = None
