"""Tests for the filter registry, the night log and SII+OIII recognition (owner 2026-12-10).

    python tools/test_filter_registry.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import sub_filter as SF  # noqa: E402

bad = []


def check(what, ok, got=""):
    print(("PASS " if ok else "FAIL ") + what + (f": {got}" if got != "" else ""))
    if not ok:
        bad.append(what)


for v, want in (("SII/OIII", "SO"), ("Dual-band SII OIII", "SO"), ("S2-O3", "SO"), ("LP", "LP"), ("L-Pro", "LP"),
                ("Dual Band", "LP"), ("IRCUT", "IRCUT"), ("UV/IR Block", "IRCUT"), ("", "?"), ("Clear", "?")):
    check(f"header {v!r} -> {want}", SF._normalise(v) == want, SF._normalise(v))

check("night_of: before noon = previous evening", SF.night_of("Light_M 42_10.0s_IRCUT_20261220-013000.fit") == ("M 42", "2026-12-19"),
      SF.night_of("Light_M 42_10.0s_IRCUT_20261220-013000.fit"))
check("night_of: evening = same date", SF.night_of("Light_M 42_10.0s_LP_20261219-213000.fit") == ("M 42", "2026-12-19"))
check("night_of: not a Seestar light", SF.night_of("master.fits") is None)

reg = json.loads((ROOT / "data" / "filters.json").read_text(encoding="utf-8"))["filters"]
check("registry names every FILTERS entry", set(reg) == set(SF.FILTERS), sorted(reg))

real = ["Light_M 31_10.0s_IRCUT_20260724-004955.fit", "Light_M 31_20.0s_LP_20261207-201500.fit"]
check("real names unchanged with an empty log", [SF.filter_of(n) for n in real] == ["IRCUT", "LP"])

old = SF.NIGHT_LOG
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "filter_log.json"
    p.write_text(json.dumps({"nights": [{"object": "M 42", "night": "2026-12-19", "filter": "SO"}]}), encoding="utf-8")
    SF.NIGHT_LOG = p
    SF._LOG_CACHE.update(mtime=None, rows={})
    check("logged night: an IRCUT-named sub becomes SO", SF.filter_of("Light_M 42_10.0s_IRCUT_20261220-013000.fit") == "SO")
    check("other night: the name tag still wins", SF.filter_of("Light_M 42_10.0s_IRCUT_20261221-013000.fit") == "IRCUT")
    check("other object, same night: untouched", SF.filter_of("Light_M 31_10.0s_IRCUT_20261220-013000.fit") == "IRCUT")
    check("split groups SO apart", set(SF.split(["Light_M 42_10.0s_IRCUT_20261220-013000.fit", real[0]])) == {"SO", "IRCUT"})
SF.NIGHT_LOG = old
SF._LOG_CACHE.update(mtime=None, rows={})

print(f"{len(bad)} failed" if bad else "all passed")
sys.exit(1 if bad else 0)
