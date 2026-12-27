"""Backwards-compatible launcher for the AetherKernel FastAPI runtime.

Honors platform ``PORT`` env var (Render, Railway, Hugging Face Spaces) when set.
Zero hardcoded drive letters or default API keys.
"""

from __future__ import annotations

import os

import uvicorn

from src.api import create_app
from src.config import get_settings


def main() -> None:
    settings = get_settings()
    settings.configure_cache_env()
    port = int(os.getenv("PORT", str(settings.port)))
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=port,
        log_config=None,  # Preserve structured JSON logging from src.logging_config
    )


if __name__ == "__main__":
    main()
