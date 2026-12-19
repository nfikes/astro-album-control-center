#!/usr/bin/env python3
"""Fetch Siril's Gaia spectrophotometric tiles, because Siril cannot.

    python tools/fetch_spcc.py --list            # what is there, what is not
    python tools/fetch_spcc.py --needed          # the tiles this album's sky uses
    python tools/fetch_spcc.py 12 13 14 15 29    # named tiles
    python tools/fetch_spcc.py --all             # all 48 (20.8 GB)

WHY THIS EXISTS
---------------
SPCC is the colour calibration step, and it needs the Gaia spectrophotometric
catalogue. Siril is configured with `use_spcc_repository=true`, so it fetches
tiles from Zenodo at run time -- and on this machine that download always
fails:

    log: Failed to read data entries via HTTP
    log: Query failed on mirror https://zenodo.org/records/17988559/files
    WARNING: Error accessing directory: ... [~/.local/share/siril/gaia_photometric.dat]

and siril-cli then dies with 0xC0000005. On 2026-09-06 that took out 8 of 45
targets in one condition run.

The network is not the problem. The same files download fine from Python
once `truststore` is injected, because this connection is TLS-inspected and
truststore uses the Windows certificate store while Siril's own HTTP client
does not. See the `windows-python-env` note: the same fix was already needed
for pip.

So the tiles are fetched here, once, and Siril finds them locally.

WHAT THE PATH ACTUALLY IS
-------------------------
`catalogue_gaia_photo` in Siril's config reads like a file --
`~/.local/share/siril/gaia_photometric.dat` -- but Siril 1.4 iterates it as a
DIRECTORY of `siril_cat1_healpix8_xpsamp_*.dat` tiles. The error above says so
outright: "directory iterator cannot open directory". So that path is created
as a directory and the tiles go inside it.

Downloads are resumed on restart and only renamed into place once the whole
file is present, so an interrupted 900 MB fetch never leaves a truncated tile
that SPCC would read as corrupt.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

try:                                   # the whole reason this works
    import truststore
    truststore.inject_into_ssl()
except Exception:                      # not installed: plain SSL, may fail
    pass

ROOT = Path(__file__).resolve().parent.parent
RECORD = "17988559"
API = f"https://zenodo.org/api/records/{RECORD}"
PREFIX = "siril_cat1_healpix8_xpsamp_"


#: Second copy of the catalogue, beside the telescope archive's second copy.
#
# Zenodo is the ONLY publisher of these tiles — they are Siril's own
# repackaging of Gaia DR3 XP spectra, and nothing else serves that format.
# Measured 2026-09-09 during an outage: every file endpoint answered 504
# (records, ?download=1, and the API /content route) while only the metadata
# listing stayed up. There is no second source to fall back to.
#
# So the backup is OURS. Once 20.8 GB has been pulled through a flaky mirror,
# losing it to a reinstalled profile and having to pull it again is the
# avoidable disaster. This is the same reasoning as the two archive copies of
# the subs, applied to the one dependency that cannot be re-derived.
BACKUP_DIR = Path.home() / "Documents" / "spcc-catalogue-backup"


def spcc_dir() -> Path:
    """Where Siril looks for the tiles, read from its own config."""
    cfg = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) \
        / "siril" / "config.1.4.ini"
    raw = "~/.local/share/siril/gaia_photometric.dat"
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("catalogue_gaia_photo="):
                raw = line.split("=", 1)[1].strip() or raw
                break
    return Path(os.path.expanduser(raw))


def catalogue() -> dict[int, dict]:
    """The published tile list, cached so a flaky API cannot stop a resume.

    Every invocation used to re-ask Zenodo for the listing, so a 504 there
    killed the run before a single byte was downloaded — which is the worst
    possible failure for a tool whose entire purpose is resuming through an
    unreliable mirror. Measured 2026-09-09: the API answered 504 while file
    downloads were succeeding.

    The listing is small, changes ~never (it is one frozen Zenodo record),
    and only names and sizes are used. So it is cached on disk and reused
    when the API is unreachable. Sizes still gate completeness, so a stale
    cache cannot mark a partial tile finished.
    """
    cache = spcc_dir() / "catalogue.json"
    try:
        with urllib.request.urlopen(API, timeout=60) as r:
            d = json.loads(r.read())
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(d), encoding="utf-8")
        except Exception:                                    # noqa: BLE001
            pass
    except Exception as e:                                   # noqa: BLE001
        if not cache.exists():
            raise
        print(f"  ! Zenodo API unreachable ({type(e).__name__}); using the "
              f"cached tile list")
        d = json.loads(cache.read_text(encoding="utf-8"))
    out = {}
    for f in d.get("files", []):
        k = str(f.get("key") or "")
        if not k.startswith(PREFIX):
            continue
        try:
            n = int(k[len(PREFIX):].split(".")[0])
        except ValueError:
            continue
        out[n] = {"key": k, "size": int(f.get("size") or 0),
                  "url": f"https://zenodo.org/records/{RECORD}/files/{k}"}
    return out


def needed_tiles() -> set[int]:
    """Tiles the album has actually asked for, read off the deposit logs."""
    import re
    want: set[int] = set()
    logs = ROOT / "data" / "deposit_logs"
    if logs.is_dir():
        for p in logs.rglob("*.log"):
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            for m in re.finditer(re.escape(PREFIX) + r"(\d+)\.dat", txt):
                want.add(int(m.group(1)))
    return want


def fetch(tile: int, meta: dict, dest: Path) -> bool:
    """Download one tile, resuming a partial file. True if it ended complete."""
    final = dest / meta["key"]
    part = dest / (meta["key"] + ".part")
    size = meta["size"]
    if final.exists() and final.stat().st_size == size:
        print(f"  {meta['key']}  already complete")
        return True
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    req = urllib.request.Request(meta["url"])
    if have:
        req.add_header("Range", f"bytes={have}-")
        print(f"  {meta['key']}  resuming at {have/1e6:.0f} MB of {size/1e6:.0f}")
    else:
        print(f"  {meta['key']}  {size/1e6:.0f} MB")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r, \
                part.open("ab" if have else "wb") as fh:
            done = have
            last = 0.0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 5:
                    last = now
                    rate = (done - have) / max(0.1, now - t0) / 1e6
                    print(f"      {done/1e6:7.0f}/{size/1e6:.0f} MB "
                          f"({100*done/size:4.1f}%)  {rate:.1f} MB/s", flush=True)
    except Exception as e:
        print(f"      interrupted: {type(e).__name__}: {e}  "
              f"(re-run to resume)")
        return False
    if part.stat().st_size != size:
        print(f"      short: {part.stat().st_size} of {size} — re-run to resume")
        return False
    part.replace(final)                # only now is it visible to Siril
    print(f"      done in {(time.time()-t0)/60:.1f} min")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tiles", nargs="*", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--needed", action="store_true",
                    help="tiles named in this album's deposit logs")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--backup", action="store_true",
                    help=f"copy every tile present to {BACKUP_DIR}, so the "
                         f"catalogue survives a lost profile without another "
                         f"20.8 GB pull through Zenodo")
    ap.add_argument("--restore", action="store_true",
                    help="copy tiles the other way, from the backup into the "
                         "directory Siril reads. Use after a reinstall")
    a = ap.parse_args()

    if a.backup or a.restore:
        src, dst = (spcc_dir(), BACKUP_DIR) if a.backup else (BACKUP_DIR, spcc_dir())
        if not src.is_dir():
            print(f"nothing to copy: {src} does not exist")
            return 1
        dst.mkdir(parents=True, exist_ok=True)
        moved = skipped = 0
        for p in sorted(src.glob("*.dat")) + sorted(src.glob("tiles.complete")):
            q = dst / p.name
            # Size-equal is enough: these are immutable published files, and
            # re-hashing 20.8 GB to confirm what a byte count already settles
            # would make the backup too slow to actually run.
            if q.exists() and q.stat().st_size == p.stat().st_size:
                skipped += 1
                continue
            shutil.copy2(p, q)
            moved += 1
            print(f"  {p.name}  {p.stat().st_size/1e6:.0f} MB")
        gb = sum(f.stat().st_size for f in dst.glob("*.dat")) / 1e9
        print(f"\n{moved} copied, {skipped} already current — "
              f"{dst} now holds {gb:.1f} GB")
        return 0

    dest = spcc_dir()
    print(f"SPCC tile directory: {dest}")
    if dest.exists() and not dest.is_dir():
        print("  ! that path exists as a FILE. Siril 1.4 iterates it as a "
              "directory; move it aside first.")
        return 1

    cat = catalogue()
    have = {p.name for p in dest.glob(PREFIX + "*.dat")} if dest.is_dir() else set()

    if a.list:
        want = needed_tiles()
        total = sum(m["size"] for m in cat.values())
        print(f"  {len(cat)} tiles published, {total/1e9:.1f} GB total")
        print(f"  {len(have)} present locally")
        print(f"  asked for by this album: "
              f"{', '.join(str(n) for n in sorted(want)) or 'none recorded'}")
        missing = [n for n in sorted(want) if cat.get(n)
                   and cat[n]["key"] not in have]
        print(f"  of those, missing: "
              f"{', '.join(str(n) for n in missing) or 'none'}"
              + (f"  ({sum(cat[n]['size'] for n in missing)/1e9:.2f} GB)"
                 if missing else ""))
        return 0

    want = sorted(cat) if a.all else (sorted(needed_tiles()) if a.needed
                                      else sorted(set(a.tiles)))
    if not want:
        ap.error("name tiles, or pass --needed / --all / --list")
    unknown = [n for n in want if n not in cat]
    if unknown:
        print(f"  not published: {unknown}")
        want = [n for n in want if n in cat]

    todo = [n for n in want if cat[n]["key"] not in have]
    bytes_ = sum(cat[n]["size"] for n in todo)
    print(f"  {len(todo)} tile(s) to fetch, {bytes_/1e9:.2f} GB\n")
    # NOT `if not todo: return 0`.
    #
    # That returned before the completeness marker was written, so the one
    # run guaranteed to have nothing to download — the run right after the
    # last tile arrives — was also the one run that could never mark the
    # catalogue complete. SPCC would have stayed on the network forever with
    # a full catalogue sitting on disk.
    dest.mkdir(parents=True, exist_ok=True)
    ok = 0
    for n in todo:
        if fetch(n, cat[n], dest):
            ok += 1
    if todo:
        print(f"\n{ok}/{len(todo)} complete in {dest}")
    else:
        print(f"\nnothing to fetch — every requested tile is already in {dest}")

    # The marker config.ensure_spcc_path() reads before it will point Siril
    # here at all. A PARTIAL catalogue is worse than none — with 4 of 48
    # tiles present, 38 of 45 targets died on "Catalog error, no stars
    # identified!", where the network fallback had carried 41 of 45. So the
    # local set is only used once EVERY published tile is on disk, and only
    # this tool can know that, because the published total comes from Zenodo.
    have = {n for n in cat if (dest / cat[n]["key"]).exists()
            and (dest / cat[n]["key"]).stat().st_size == cat[n]["size"]}
    marker = dest / "tiles.complete"

    # "Complete" can mean the whole sky (48 tiles, 20.8 GB) or just the sky
    # this album covers (13 tiles, 6.6 GB). Both are safe; the second is a
    # quarter of the download, which matters when Zenodo is answering 504 to
    # half the requests.
    #
    # The album's set is read off the deposit logs — the tiles Siril actually
    # asked for — and every target is conditioned on every run, so after one
    # full pass those logs name every tile the album can need.
    #
    # The risk of the smaller set is bounded and loud: a genuinely new sky
    # region would want a tile that is absent, and SPCC then FAILS for that
    # target rather than falling back. That target keeps its previous render,
    # the log names the missing tile, and `--needed` picks it up next time.
    # ALL of them, or the network. There is no safe middle.
    #
    # A previous version marked "complete for this album's sky" once the
    # tiles named in the deposit logs were present, on the reasoning that one
    # full conditioning pass names every tile the album can need. That
    # reasoning is FALSE and cost a second broken run: needed_tiles() reads
    # the tile names Siril prints when it FAILS, so a target that succeeded
    # over the network never contributed its tile. The 13 "needed" tiles were
    # merely the ones that happened to fail on 2026-09-08; ngc188 and ngc654
    # sit on tiles that had always worked, so they were never in the list,
    # and they died on "Catalog error, no stars identified!" the moment Siril
    # was pointed at the incomplete set.
    #
    # The footprint could be derived honestly from each target's coordinates
    # (48 tiles is HEALPix nside=2), but that needs a HEALPix dependency this
    # repo does not have. Until then, completeness means all 48.
    if len(have) == len(cat):
        marker.write_text(f"all {len(cat)} published tiles present\n",
                          encoding="utf-8")
        print(f"  wrote {marker.name} — Siril will now be pointed here")
    else:
        marker.unlink(missing_ok=True)
        print(f"  {len(have)}/{len(cat)} tiles on disk, still missing "
              f"{sorted(set(cat) - have)} — NOT marked complete, so SPCC "
              f"keeps using the network. A partial catalogue does not fall "
              f"back; it fails outright, on exactly the targets whose tiles "
              f"are absent.")
    return 0 if ok == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())
