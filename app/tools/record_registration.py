#!/usr/bin/env python3
"""Register (only) every target whose master has no kept registration yet.

The stack keeps its registration since 2026-11-26 (pipelines.keep_registration,
supersample). Masters built before that have none, so this replays the first two lines
of the target's own stack script, `convert` and `register -2pass` (star matching, no
images written, no stack), reads the transforms and deletes the scratch. Nothing about
any master or render changes. One target at a time; a target whose scratch would not
fit the disk with 40 GB to spare is skipped and said so.

    python tools/record_registration.py            # every target without a record
    python tools/record_registration.py ngc246     # some (re-done even if recorded)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import registration_record as RR  # noqa: E402

SIRIL = r"C:\Program Files\Siril\bin\siril-cli.exe"
MARGIN = 40e9


def one(tid: str) -> str:
    d = ROOT / "siril" / tid
    subs_dir, ssf = d / "subs", d / "stack_auto.ssf"
    if not ssf.exists() or not subs_dir.is_dir():
        return "no stack script or subs"
    subs = sorted(subs_dir.glob("*.fit*"))
    if not subs:
        return "no subs on disk"
    lines = ssf.read_text(encoding="utf-8").splitlines()
    conv = next((ln for ln in lines if ln.startswith("convert ")), None)
    reg = next((ln for ln in lines if ln.startswith("register ")), None)
    if not conv or not reg:
        return "stack script has no convert/register"
    per = sum(p.stat().st_size for p in subs) * (3 if "-debayer" in conv else 1)
    if shutil.disk_usage(str(d)).free - per < MARGIN:
        return f"skipped: needs {per / 1e9:.0f} GB of scratch"
    work = d / "work_reg"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    seq = conv.split()[1]
    conv = re.sub(r"-out=\S+", lambda m: f"-out={work}", conv)
    script = (f'requires 1.4.0\nsetext fits\ncd "{subs_dir}"\n{conv}\ncd "{work}"\n'
              f"{reg.split(' -')[0]} -2pass\n")
    (work / "reg.ssf").write_text(script, encoding="utf-8")
    t0 = time.time()
    try:
        r = subprocess.run([SIRIL, "-s", str(work / "reg.ssf")], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=7200)
        if r.returncode != 0:
            return "siril failed: " + (r.stdout.strip().splitlines() or [""])[-1][:120]
        from astropy.io import fits
        rec = RR.read_seq(work / f"{seq}.seq", [p.name for p in subs])
        if rec is None:
            return "registration unreadable"
        h = fits.getheader(str(subs[0]))
        RR.save(rec, d / "output" / f"{tid}_master.reg.json", int(h["NAXIS1"]), int(h["NAXIS2"]))
        return f"{len(rec['H'])} of {len(subs)} frames registered in {(time.time() - t0) / 60:.1f} min"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ids = sys.argv[1:]
    if not ids:
        ids = sorted(p.parent.parent.name for p in ROOT.glob("siril/*/output/*_master.subs.json")
                     if not (p.parent / f"{p.parent.parent.name}_master.reg.json").exists())
    print(f"{len(ids)} target(s) to register", flush=True)
    for tid in ids:
        try:
            msg = one(tid)
        except Exception as e:                   # noqa: BLE001
            msg = f"FAILED ({type(e).__name__}: {e})"
        print(f"  {tid:10s} {msg}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
