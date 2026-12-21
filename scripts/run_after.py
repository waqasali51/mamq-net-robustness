"""Wait until a file exists (e.g. another run's DONE marker), then run the training queue on the given configs.

Usage (repo root): python scripts/run_after.py runs/D_dqtfilm/DONE configs/C0_pairedctrl.yaml
Used to append runs to a queue that is already running without touching it.
"""
import subprocess
import sys
import time
from pathlib import Path

marker, configs = Path(sys.argv[1]), sys.argv[2:]
print(f"waiting for {marker}", flush=True)
while not marker.exists():
    time.sleep(60)
print(f"{marker} found; starting queue: {configs}", flush=True)
sys.exit(subprocess.call([sys.executable, "-u", "scripts/run_queue.py", *configs]))
