#!/usr/bin/env bash
# Easy setup + start: ./start.sh
# Finds Python 3.12 (the OCR library needs exactly 3.12) and hands over
# to run.py, which installs everything on first run and starts the tool.
set -e
cd "$(dirname "$0")"
for py in python3.12 python3 python; do
  if command -v "$py" >/dev/null 2>&1; then
    exec "$py" run.py "$@"
  fi
done
echo "Python পাওয়া যায় নাই / Python not found."
echo "Python 3.12 install করো / Install Python 3.12:"
echo "  Ubuntu/Debian: sudo apt install python3.12 python3.12-venv"
echo "  macOS:         brew install python@3.12"
echo "তারপর ./start.sh আবার চালাও / Then run ./start.sh again."
exit 1
