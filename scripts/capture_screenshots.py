"""Capture real screenshots and build an animated demo GIF of the running AetherKernel UI."""

from __future__ import annotations

import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests
import uvicorn
from PIL import Image

from src.api import create_app
from src.config import Settings

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
PORT = 18089


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise FileNotFoundError("No headless Chrome/Edge/Chromium binary found.")


def _wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = requests.get(url, timeout=2.0)
            if resp.status_code == 200:
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Server did not become ready at {url}")


def _capture(browser: str, url: str, out_file: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="aether_chrome_") as profile_dir:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--user-data-dir={profile_dir}",
            "--window-size=1440,900",
            "--virtual-time-budget=6000",
            f"--screenshot={out_file}",
            url,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()

    with tempfile.TemporaryDirectory(prefix="aether_shot_srv_") as tmpdir:
        cfg = Settings(
            db_path=str(Path(tmpdir) / "kuzu_db"),
            hitl_db_path=str(Path(tmpdir) / "hitl.sqlite3"),
            inference_backend="stub",
            allow_fallback=True,
            demo_mode=True,
            auth_required=True,
            api_key=secrets.token_urlsafe(24),
            demo_rate_limit_per_minute=200,
            demo_rate_limit_burst=60,
        )
        app = create_app(settings=cfg)
        config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            base = f"http://127.0.0.1:{PORT}"
            _wait_ready(f"{base}/health")

            shots = [
                ("dashboard.png", f"{base}/?tab=workbench&sample=network_pipeline"),
                ("cpg_graph.png", f"{base}/?tab=workbench&sample=auth_oop"),
                ("security_gate.png", f"{base}/?tab=security&sample=security_blocked"),
                ("infill_demo.png", f"{base}/?tab=infill&sample=network_pipeline"),
                ("metrics_health.png", f"{base}/?tab=metrics&sample=network_pipeline"),
            ]
            frame_paths: list[Path] = []
            for fname, url in shots:
                out = ASSETS_DIR / fname
                _capture(browser, url, out)
                print(f"Captured {out} ({out.stat().st_size} bytes)")
                frame_paths.append(out)

            frames = [Image.open(p).convert("RGB").resize((1200, 750)) for p in frame_paths]
            gif_path = ASSETS_DIR / "demo.gif"
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=2200,
                loop=0,
                optimize=True,
            )
            print(f"Created {gif_path} ({gif_path.stat().st_size} bytes)")
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
