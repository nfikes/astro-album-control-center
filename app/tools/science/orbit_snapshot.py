"""Daily snapshot of public satellite orbits (CelesTrak GP element sets), for matching our trails.

Owner 2026-12-08: "Would be fun to see if we can use telescope subs to check against satellites, then
we can find things other than satellites." ... "Yeah we can do everything from now on."

Element sets drift (a LEO prediction from a 1-day-old set is off by a few km, well inside the field;
a week old is not), so a snapshot is kept per UTC day and the matcher uses the one nearest each night.
CelesTrak only serves CURRENT elements: a night is matchable only if a snapshot was taken within ~2 days.

Nothing about us is sent: a plain GET with a generic User-Agent, no location, no account.
CelesTrak's rule is at most one download per group per update (~2 h): a group already fetched today
is skipped. Output (git-ignored, per person): data/science/orbits/<YYYY-MM-DD>/<group>.tle

    python -m tools.science.orbit_snapshot            # today's snapshot (skips what exists)
    python -m tools.science.orbit_snapshot --list     # snapshots on disk
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "science" / "orbits"
URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
USER_AGENT = "astro-album-science/1.0"
# active payloads (new launches included); the brightest objects incl. rocket bodies; the four big
# debris clouds. Rocket bodies and debris outside these need Space-Track (an account: owner's call).
GROUPS = ("active", "visual", "cosmos-1408-debris", "fengyun-1c-debris", "iridium-33-debris",
          "cosmos-2251-debris")


def _ssl_ok() -> None:
    try:  # TLS-inspected network on this machine (memory: windows-python-env)
        import truststore
        truststore.inject_into_ssl()
    except Exception:  # noqa: BLE001
        pass


def fetch(group: str, day_dir: Path) -> tuple[str, int]:
    dst = day_dir / f"{group}.tle"
    if dst.exists() and dst.stat().st_size > 0:
        return "kept", dst.stat().st_size
    req = urllib.request.Request(URL.format(group=group), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
    text = body.decode("ascii", "replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3 or not lines[1].startswith("1 ") or not lines[2].startswith("2 "):
        raise RuntimeError(f"{group}: not a TLE file ({text[:80]!r})")
    tmp = dst.with_suffix(".part")
    tmp.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    tmp.replace(dst)
    return "new", dst.stat().st_size


def snapshot(groups=GROUPS) -> dict:
    _ssl_ok()
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    day_dir = OUT / day
    day_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for g in groups:
        try:
            state, size = fetch(g, day_dir)
            res[g] = {"state": state, "bytes": size}
        except Exception as e:  # noqa: BLE001 — one group failing must not lose the others
            res[g] = {"state": "error", "error": str(e)[:200]}
        print(f"@@WL - orbits {g}: {res[g]['state']}", flush=True)
    return {"day": day, "dir": str(day_dir.relative_to(ROOT)), "groups": res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for d in sorted(OUT.glob("*")):
            n = sum(1 for f in d.glob("*.tle") for ln in f.read_text(encoding="ascii").splitlines()
                    if ln.startswith("1 "))
            print(f"{d.name}  {n} element sets")
        return 0
    r = snapshot()
    n_err = sum(1 for v in r["groups"].values() if v["state"] == "error")
    print(f"{r['day']}: {len(r['groups']) - n_err}/{len(r['groups'])} groups -> {r['dir']}")
    return 1 if n_err == len(r["groups"]) else 0


if __name__ == "__main__":
    sys.exit(main())
