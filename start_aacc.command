#!/bin/sh
# Starts the app with python3 (install requirements.txt into it first). macOS: double-click start_aacc.command.
cd "$(dirname "$0")" || exit 1
exec python3 launch.py
