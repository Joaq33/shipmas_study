#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
exec python3 vision_notes.py --serve --port "${PORT:-8080}"
