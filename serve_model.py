"""Backwards-compatible launcher for the AetherKernel FastAPI runtime.

All hardcoded drive paths (e.g. ``E:\\``) have been replaced with environment
configuration via ``src.config.Settings`` (see ``.env.example``).
"""

from __future__ import annotations

import uvicorn

from src.api import create_app
from src.config import get_settings


def main() -> None:
    settings = get_settings()
    settings.configure_cache_env()
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,  # Preserve structured JSON logging from src.logging_config
    )


if __name__ == "__main__":
    main()
