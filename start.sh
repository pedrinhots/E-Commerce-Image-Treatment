#!/usr/bin/env bash
# Mac/Linux: run with  bash start.sh  (works from any folder)
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
  echo "Installing dependencies, this can take a few minutes..."
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed-requirements.txt
fi
PORT="${PORT:-7560}"
echo "Open in your browser: http://localhost:$PORT   (Ctrl+C to stop)"
exec .venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port "$PORT"
