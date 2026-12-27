"""Legacy CLI entrypoint kept for backwards compatibility; delegates to ``main.py``."""

from __future__ import annotations

from main import run_aetherkernel_demo

if __name__ == "__main__":
    run_aetherkernel_demo()
