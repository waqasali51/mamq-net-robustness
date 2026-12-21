"""Train a queue of configs one after another; safe to restart at any time.

For each config: skip it if runs/<name>/DONE exists; otherwise snapshot the code into
runs/<name>/code/ (once; later restarts reuse the frozen copy), record the git commit, and
run training from the snapshot (training resumes from runs/<name>/last.pt if present).

Usage (repo root): python scripts/run_queue.py configs/A_baseline.yaml configs/B_strongaug.yaml ...
Start it detached with scripts/launch_detached.py so it survives terminal/app restarts.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path.cwd()
assert (ROOT / "mamqx").is_dir(), "run from the repository root"

for cfg_path in map(Path, sys.argv[1:]):
    name = yaml.safe_load(cfg_path.read_text())["name"]
    run = ROOT / "runs" / name
    if (run / "DONE").exists():
        print(f"[queue] {name}: done, skipping", flush=True)
        continue
    code = run / "code"
    if not code.exists():
        shutil.copytree(ROOT / "mamqx", code / "mamqx", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(cfg_path, code / "config.yaml")
        (code / "entry.py").write_text(
            "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
            "from mamqx.train import main\nif __name__ == '__main__':\n    main()\n")
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "mamqx", "configs"], capture_output=True, text=True).stdout
        (code / "GIT_COMMIT").write_text(f"{rev}{' (dirty)' if dirty.strip() else ''}\n")
    print(f"[queue] {time.strftime('%H:%M:%S')} start {name}", flush=True)
    rc = subprocess.call([sys.executable, "-u", str(code / "entry.py"), str(code / "config.yaml"), "--run-dir", str(run)])
    print(f"[queue] {time.strftime('%H:%M:%S')} {name} exit {rc}", flush=True)
    if rc != 0:
        sys.exit(rc)
