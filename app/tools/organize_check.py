#!/usr/bin/env python3
"""Sub organization checker: what the next stack WOULD choose, without staging or stacking anything.

Owner 2026-12-01: "You could run a separate sub organizing checker which just runs the math and lets us
know what would be chosen." Read-only: sub HEADERS only (no pixels unless --trails), nothing written.
It runs the same math as the real steps, in their order:

  1. the subs: the stash's, plus the telescope's not yet deposited (found like the deposit finds it)
  2. the pin node: tools/choose_pin.py --auto --check over all of them
  3. the master's filter label: the majority of the subs (rebuild_all)
  4. sub organization: pipelines.organize_subs on the pin the node would leave (angle groups,
     coverage steps; stacks of SUB_ORG_THIN or more keep every sub)
  5. --trails: the satellite-trail discard staging would make (reads every sub's pixels)

Each sub's coverage of the pinned frame (tools/footprint.py, from its header) is reported per night,
so a night framed away from the pin shows before it is stacked. What only the stack can tell --
frames Siril cannot register, the per-pixel cloud weights -- is not predicted here.

    python tools/organize_check.py ngc6871
    python tools/organize_check.py ngc6871 --telescope E:\\ --trails
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target")
    ap.add_argument("--telescope", help="the telescope drive or MyWorks folder (default: found)")
    ap.add_argument("--no-telescope", action="store_true", help="the stash only")
    ap.add_argument("--trails", action="store_true", help="also run the satellite-trail discard (slow)")
    a = ap.parse_args()

    import numpy as np
    from astropy.io import fits
    import pipelines as P
    import footprint as FP
    from choose_pin import STASH, night_of

    t = P.TARGETS[a.target]
    folders = [t.usb_folder] + list(getattr(t, "also_folders", ()) or ())
    stash = [f for d in folders for f in sorted((STASH / d).glob("*.fit"))]
    names = {f.name for f in stash}
    extra_dirs: list[Path] = []
    if not a.no_telescope:
        import deposit_ingest as DI
        tel = DI.find_telescope(a.telescope)
        if tel is not None:
            extra_dirs = [tel / d for d in folders if (tel / d).is_dir()]
    new = [f for d in extra_dirs for f in sorted(d.glob("*.fit")) if f.name not in names]
    subs = stash + new
    new_names = {f.name for f in new}
    print(f"{a.target}: {len(stash)} subs in the stash, {len(new)} new on the telescope"
          + (f" ({', '.join(str(d) for d in extra_dirs)})" if extra_dirs else " (no telescope found)"))

    # 2. the pin node, exactly as rebuild_all runs it, plus the telescope's folders
    cmd = [sys.executable, str(ROOT / "tools" / "choose_pin.py"), a.target, "--auto", "--check"]
    for d in extra_dirs:
        cmd += ["--extra", str(d)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    pin_lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("auto:", "best:", "no candidate"))]
    cur = (P._local_dir(t) / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
    m = re.search(r"RE-PIN \S.* -> (\S.*?\.fit)", r.stdout) or re.search(r"would pin (\S.*?\.fit)", r.stdout)
    pin = m.group(1) if m else cur
    print("\npin node:")
    for ln in pin_lines or [f"(choose_pin said nothing; rc {r.returncode}) {r.stderr.strip()[-300:]}"]:
        print(f"  {ln}")
    pin_path = next((f for f in subs if f.name == pin), None)
    ref = FP.header_frame(fits.getheader(str(pin_path))) if pin_path else None

    # 1 + per-night coverage of the pin's frame
    rows = defaultdict(lambda: [0, 0.0, [], set()])
    filt = defaultdict(int)
    for f in subs:
        h = fits.getheader(str(f))
        fr = FP.header_frame(h)
        k = (night_of(f.name) or "?", str(h.get("FILTER") or "?"))
        row = rows[k]
        row[0] += 1
        row[1] += float(h.get("EXPTIME") or 0)
        if fr is not None and ref is not None:
            row[2].append(FP.coverage(fr, ref))
        row[3].add("new" if f.name in new_names else "stash")
        filt[k[1]] += 1
    print(f"\nsubs by night (coverage = share of the pinned frame {pin} each sub covers, from headers):")
    print("  night       filter  subs    min  where      coverage median  >=90%")
    for (n, fl), (c, secs, cov, where) in sorted(rows.items()):
        cv = np.array(cov) if cov else np.array([np.nan])
        print(f"  {n:10s}  {fl:6s} {c:5d} {secs / 60:6.1f}  {'+'.join(sorted(where)):9s}  "
              f"{np.nanmedian(cv):15.0%}  {int((cv >= 0.9).sum()):5d}")
    total = sum(v[1] for v in rows.values())
    print(f"  total {len(subs)} subs, {total / 60:.1f} min")

    # 3. the master's filter label
    if len(filt) > 1:
        major = max(filt, key=filt.get)
        print(f"\nfilters {dict(filt)}: the master is labelled {major} (the majority)")

    # 4. sub organization on that pin (organize_subs reads the pin file, so hand it the would-be pin)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        conv = tmp / "conversion.txt"
        conv.write_text("".join(f"'{f}' -> {i:05d}\n" for i, f in enumerate(subs, 1)), encoding="utf-8")
        (tmp / "reference_frame.txt").write_text(pin + "\n", encoding="utf-8")
        real = P._local_dir
        P._local_dir = lambda _t: tmp
        try:
            held, note = P.organize_subs(t, conv)
        finally:
            P._local_dir = real
    print(f"\n{note}")
    if held:
        by = defaultdict(int)
        for n in held:
            by[night_of(n) or "?"] += 1
        print("  held out by night: " + ", ".join(f"{k} x{v}" for k, v in sorted(by.items())))

    # 5. the trail discard staging would make
    rej: dict = {}
    if a.trails:
        import satellite_trails as ST
        rej = ST.reject(subs, keep=pin)
        print(f"\nsatellite trails: {len(rej)} sub(s) would be discarded"
              + (": " + ", ".join(sorted(rej)) if rej else ""))
    kept = len(subs) - len(held | set(rej))
    print(f"\nwould stack: {kept} of {len(subs)} subs (before registration and the cloud weights)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
