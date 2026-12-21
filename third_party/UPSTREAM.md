# Vendored upstream code

`third_party/MAMQ-Net/` is an unmodified copy of the official MAMQ-Net release:

- Repository: https://github.com/jmhppj/MAMQ-Net
- Commit: `4915518ab39f0bef170d808e3abbacde704a2ef3` (2026-12-08)
- License: MIT (see `third_party/MAMQ-Net/LICENSE`)

Only `__pycache__` folders were removed. Every change this study makes lives in `mamqx/`,
which imports the upstream modules instead of editing them.
