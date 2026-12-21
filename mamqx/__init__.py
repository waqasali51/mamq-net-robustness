"""mamqx: reproduction and robustness extensions of MAMQ-Net (NeurIPS 2026).

All entry points run from the repository root; data, weights and the vendored upstream code
are located relative to it (runs execute from a frozen code snapshot in runs/<name>/code/).
"""
from pathlib import Path

REPO_ROOT = Path.cwd()
assert (REPO_ROOT / "third_party" / "MAMQ-Net").is_dir(), "run from the repository root"
