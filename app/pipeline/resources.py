#!/usr/bin/env python3
"""The machine's load, for running more than one photo at a time (owner 2026-11-29: "use 80% of CPU and
GPU and it starts rendering processes only when lets say 60% and a new image will take at max 20% so we can
run two things at once ... in the Console log during condition it can show periodic memory usages").

usage()       CPU %, RAM used / total, GPU % and VRAM (nvidia-smi; absent -> None)
est_mem_gb()  what a photo is expected to need at its peak: its own last run's peak (recorded by
              rebuild_all's worker in data/step_timings.json as peak_mem_gb), else a guess from its subs
line()        one console line
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent


def usage() -> dict:
    vm = psutil.virtual_memory()
    u = {"cpu": psutil.cpu_percent(interval=1.0), "ram_used": vm.used / 1e9, "ram_total": vm.total / 1e9,
         "ram_pct": vm.percent, "gpu": None, "vram_used": None, "vram_total": None}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        g, mu, mt = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        u.update(gpu=g, vram_used=mu / 1024, vram_total=mt / 1024)
    except Exception:                                          # noqa: BLE001
        pass
    return u


def est_mem_gb(tid: str, n_subs: int) -> float:
    try:
        h = json.loads((ROOT / "data" / "step_timings.json").read_text(encoding="utf-8")).get(tid) or {}
        if h.get("peak_mem_gb"):
            return float(h["peak_mem_gb"])
    except (OSError, ValueError):
        pass
    # until it has run once: fitted to the measured peaks (2026-11-29: 15 subs 10.8 GB, 20 subs 12.8,
    # 30 subs 16.8 -- mostly the fixed-size 2x frames, so it levels off)
    return min(28.0, 7.0 + 0.32 * max(n_subs, 0))


def line(u: dict, running: list[str]) -> str:
    g = (f", GPU {u['gpu']:.0f}%, VRAM {u['vram_used']:.1f}/{u['vram_total']:.1f} GB"
         if u.get("gpu") is not None else "")
    return (f"  resources: CPU {u['cpu']:.0f}%, RAM {u['ram_used']:.1f}/{u['ram_total']:.1f} GB "
            f"({u['ram_pct']:.0f}%){g}; running: {', '.join(running) or '-'}")


class PeakMem:
    """In a worker: the peak memory of this process and its children (Siril, GraXpert, StarNet ...)."""

    def __init__(self, every: float = 5.0):
        import threading
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, args=(every,), daemon=True)
        self._t.start()

    def _run(self, every: float) -> None:
        me = psutil.Process()
        while not self._stop.wait(every):
            try:
                tot = me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True))
                self.peak = max(self.peak, tot / 1e9)
            except psutil.Error:
                pass

    def stop(self) -> float:
        self._stop.set()
        return round(self.peak, 1)
