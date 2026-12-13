#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:-cpu}"
case "$variant" in cpu|cu128) ;; *) echo "cpu | cu128"; exit 2;; esac
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install "torch==2.10.0+$variant" --index-url "https://download.pytorch.org/whl/$variant"
(cd apps/web && pnpm install --frozen-lockfile && pnpm run build)
.venv/bin/python -m hall.cli doctor

