#!/usr/bin/env python3
"""Measure the machine's load while photos condition, one at a time vs two at once, so the admission
rule for running photos in parallel comes from measurements (owner 2026-11-29: "Admission rule is a made
up numbering scheme by me, do real measurements to figure out what fits the best").

    python tools/measure_load.py ngc7789 ngc6791 ngc7160 --out <dir>

Runs pipeline/rebuild_all.py on the targets twice -- --jobs 1, then two at once -- sampling CPU, RAM, GPU
and VRAM every 5 s, and writes <dir>/load_<mode>.csv and <dir>/load_summary.json: wall time, the idle
baseline, peak and mean use above it, how much of the time the GPU and CPU were busy, and each photo's
own peak RAM (rebuild_all records it as peak_mem_gb).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import resources  # noqa: E402

PY = sys.executable


def sample(stop: threading.Event, rows: list) -> None:
    t0 = time.time()
    while not stop.is_set():
        u = resources.usage()                       # cpu over 1 s
        rows.append([round(time.time() - t0, 1), u["cpu"], round(u["ram_used"], 2), u["gpu"] or 0.0,
                     round(u["vram_used"] or 0.0, 2)])
        stop.wait(4.0)


def run(mode: str, targets: list[str], out: Path) -> dict:
    rows: list = []
    base = resources.usage()
    stop = threading.Event()
    th = threading.Thread(target=sample, args=(stop, rows), daemon=True)
    th.start()
    args = (["--jobs", "1"] if mode == "one" else
            ["--adaptive", "--max-jobs", "2", "--start-below", "101", "--budget", "100"])
    t0 = time.time()
    subprocess.run([PY, "-u", str(ROOT / "pipeline" / "rebuild_all.py"), *targets, *args,
                    "--out", str(out / mode)], cwd=str(ROOT),
                   stdout=open(out / f"rebuild_{mode}.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    wall = time.time() - t0
    stop.set()
    th.join(timeout=10)
    (out / f"load_{mode}.csv").write_text("t,cpu,ram_gb,gpu,vram_gb\n" + "\n".join(",".join(map(str, r)) for r in rows),
                                          encoding="utf-8")
    cpu = [r[1] for r in rows]
    ram = [r[2] for r in rows]
    gpu = [r[3] for r in rows]
    return {"wall_min": round(wall / 60, 1), "idle_ram_gb": round(base["ram_used"], 1), "idle_cpu": base["cpu"],
            "ram_peak_gb": max(ram), "ram_peak_above_idle_gb": round(max(ram) - base["ram_used"], 1),
            "ram_mean_above_idle_gb": round(sum(ram) / len(ram) - base["ram_used"], 1),
            "cpu_mean": round(sum(cpu) / len(cpu), 1), "cpu_busy_over_80pct": round(sum(c > 80 for c in cpu) / len(cpu), 2),
            "gpu_busy_over_30pct": round(sum(g > 30 for g in gpu) / len(gpu), 2), "vram_peak_gb": max(r[4] for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for mode in ("one", "two"):
        res[mode] = run(mode, a.targets, out)
        print(mode, json.dumps(res[mode]), flush=True)
    try:
        h = json.loads((ROOT / "data" / "step_timings.json").read_text(encoding="utf-8"))
        res["peak_mem_gb_per_photo"] = {t: (h.get(t) or {}).get("peak_mem_gb") for t in a.targets}
    except (OSError, ValueError):
        pass
    res["speedup_two_vs_one"] = round(res["one"]["wall_min"] / max(res["two"]["wall_min"], 0.1), 2)
    (out / "load_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
