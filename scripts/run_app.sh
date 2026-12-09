#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="/Users/manasmore/Desktop/FINAL PROJECT/.concrete-venv"
export PYTHONPATH="$ROOT"
cd "$ROOT"
exec "$VENV/bin/python" main.py
