"""One command to start EDDIE: the landing / docs site and the Streamlit app.

    eddie                      # site on :8500, app on :8501, opens the browser on the site
    eddie --no-browser --site-port 8600 --app-port 8601
    python -m eddie.launch

The site (``site/``) is plain static HTML; images are served from ``docs/img`` under ``/img/``
so screenshots live in one place (the GitHub Pages workflow copies them the same way).
"""

from __future__ import annotations

import argparse
import functools
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]  # repo root (src/eddie/launch.py)
SITE_DIR = ROOT / "site"
IMG_DIR = ROOT / "docs" / "img"


class SiteHandler(SimpleHTTPRequestHandler):
    """Serves site/ and maps /img/... to docs/img/..., refusing paths that escape either folder."""

    def __init__(self, *args, site_dir: Path = SITE_DIR, img_dir: Path = IMG_DIR, **kw):
        self.site_dir, self.img_dir = Path(site_dir).resolve(), Path(img_dir).resolve()
        super().__init__(*args, directory=str(self.site_dir), **kw)

    def translate_path(self, path: str) -> str:
        rel = unquote(urlsplit(path).path)
        if rel.startswith("/img/"):
            base, rel = self.img_dir, rel[len("/img/"):]
        else:
            base, rel = self.site_dir, rel.lstrip("/")
        target = (base / rel).resolve()
        if target != base and base not in target.parents:
            return str(self.site_dir / "__forbidden__")  # -> 404
        return str(target)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):  # keep the terminal for Streamlit's output
        pass


def resolve(path: str, site_dir: Path = SITE_DIR, img_dir: Path = IMG_DIR) -> Path:
    """Filesystem path that the site server would serve for a URL path (used by tests)."""
    h = SiteHandler.__new__(SiteHandler)
    h.site_dir, h.img_dir = Path(site_dir).resolve(), Path(img_dir).resolve()
    return Path(SiteHandler.translate_path(h, path))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="eddie", description="Start the EDDIE site and app.")
    ap.add_argument("--site-port", type=int, default=8500)
    ap.add_argument("--app-port", type=int, default=8501)
    ap.add_argument("--host", default="localhost", help="Interface to bind (0.0.0.0 inside Docker).")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-app", action="store_true", help="Serve only the site.")
    return ap.parse_args(argv)


def serve_site(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), functools.partial(SiteHandler))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def start_app(host: str, port: int, site_url: str) -> subprocess.Popen:
    env = {**os.environ, "EDDIE_SITE_URL": site_url}
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless=true",
           f"--server.port={port}", f"--server.address={host}", "--browser.gatherUsageStats=false"]
    return subprocess.Popen(cmd, cwd=str(ROOT), env=env)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (SITE_DIR / "index.html").exists():
        print(f"No encuentro el sitio en {SITE_DIR}", file=sys.stderr)
        return 1
    shown = "localhost" if args.host in ("0.0.0.0", "") else args.host
    site_url = f"http://{shown}:{args.site_port}/"
    app_url = f"http://{shown}:{args.app_port}"
    server = serve_site(args.host, args.site_port)
    app = None if args.no_app else start_app(args.host, args.app_port, site_url)
    query = "" if args.app_port == 8501 else f"?app={app_url}"
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may be cp1252: never crash on accents
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    print(f"\n  EDDIE\n  Guía y documentación: {site_url}{query}\n  App:                  {app_url}\n"
          "  Ctrl+C para salir.\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(site_url + query)).start()
    try:
        while app is None or app.poll() is None:
            time.sleep(0.5)
        return app.returncode or 0
    except KeyboardInterrupt:
        return 0
    finally:
        server.shutdown()
        if app is not None and app.poll() is None:
            app.terminate()
            try:
                app.wait(timeout=10)
            except subprocess.TimeoutExpired:
                app.kill()


if __name__ == "__main__":
    raise SystemExit(main())
