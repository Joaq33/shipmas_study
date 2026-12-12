#!/usr/bin/env sh
set -eu
exec python3 vision_notes.py --serve --port "${PORT:-8080}"
