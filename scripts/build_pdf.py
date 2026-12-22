"""Print the report web page to PDF with a headless Chromium browser (Edge or Chrome).

Usage (repo root): python scripts/build_pdf.py [--browser PATH]   -> report/MAMQ-Net_robustness_report.pdf
Serves report/site/ on a local port for the duration, so fonts and relative files load as on the web;
the page's print stylesheet (A4, static gallery) decides the layout.
Run it from PowerShell or cmd: launched from Git Bash, Edge exits without printing.
"""
import argparse
import functools
import http.server
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path.cwd()
SITE, OUT = ROOT / "report" / "site", ROOT / "report" / "MAMQ-Net_robustness_report.pdf"
CANDIDATES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              shutil.which("chromium") or "", shutil.which("google-chrome") or ""]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", default=next((c for c in CANDIDATES if c and Path(c).exists()), None))
    a = ap.parse_args()
    assert a.browser, "no Chromium-based browser found; pass --browser"
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(SITE))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
    # own profile, so a running browser window is not reused; print into the temp folder (the browser's
    # sandbox may not write elsewhere), then copy
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "report.pdf"
        r = subprocess.run([a.browser, "--headless=new", "--disable-gpu", "--no-first-run",
                            f"--user-data-dir={Path(tmp) / 'profile'}", "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf}", url], capture_output=True, text=True, timeout=180)
        if not pdf.exists():
            raise SystemExit(f"browser did not write the PDF (exit {r.returncode}):\n{r.stderr[-2000:]}")
        shutil.copy(pdf, OUT)
    srv.shutdown()
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MB)")
