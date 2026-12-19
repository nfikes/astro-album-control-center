#!/usr/bin/env python3
"""Launcher for the ASIP node framework (pipeline/asip): python tools/asip.py check | nodes | node <base>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("pipeline", "src", "tools"):
    if str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

from asip.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
