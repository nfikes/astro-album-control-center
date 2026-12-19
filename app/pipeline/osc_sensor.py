"""The camera sensor for Siril's colour calibration (SPCC -oscsensor), read from the data (owner 2026-12-07: "switch the
color calibration to IMX585 and make sure the Siril reads it from the subs").

Until 12-07 every SPCC call said "Sony IMX662" -- the plain Seestar S30's 2 MP sensor. The S30 Pro's telephoto camera is
the Sony IMX585 (8.3 MP, 3840 x 2160, 2.9 um; ZWO's spec pages), and its subs say so: INSTRUME = 'imx585', 2160 x 3840.
Same pixel size and focal length, which is how the wrong one was picked. Masters keep CREATOR, not always INSTRUME (Siril
and our stacker copy only some keys), so the subs are the source of truth.

Order: the frame's own header -> the majority over the target's subs (headers only, up to 7) -> the S30 Pro's IMX585.
In a header: INSTRUME (older Seestar subs: 'imx585'), else the scope's name in CREATOR / TELESCOP (newer subs carry
no INSTRUME, only CREATOR 'ZWO Seestar S30 Pro'; same table as line_bend.SENSOR_BY_SCOPE). A ZWO camera name maps by its number (ASI585MC -> IMX585) when Siril's SPCC database has that curve.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "Sony IMX585"                     # the Seestar S30 Pro telephoto camera


def _db_dirs() -> list[Path]:
    la = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    return [la / "siril" / "siril-spcc-database" / "osc_sensors", la / "siril-spcc-database" / "osc_sensors",
            Path.home() / ".local" / "share" / "siril" / "siril-spcc-database" / "osc_sensors"]


def siril_name(instrume: str) -> str | None:
    """'imx585' / 'ZWO ASI585MC Pro' -> 'Sony IMX585' when Siril has that sensor's curve (or no database is found)."""
    m = re.search(r"imx\s*(\d{3,4})", instrume or "", re.I) or re.search(r"asi\s*(\d{3,4})\s*mc", instrume or "", re.I)
    if not m:
        return None
    name = f"Sony IMX{m.group(1)}"
    dbs = [d for d in _db_dirs() if d.is_dir()]
    if dbs and not any((d / f"Sony_IMX{m.group(1)}.json").exists() for d in dbs):
        return None
    return name


SENSOR_BY_SCOPE = (("S30 PRO", "Sony IMX585"), ("S30", "Sony IMX662"), ("S50", "Sony IMX462"), ("DWARF", "Sony IMX678"))


def _sensor_of(p: Path) -> str | None:
    from astropy.io import fits
    h = fits.getheader(str(p))
    s = siril_name(str(h.get("INSTRUME", "") or ""))
    if s:
        return s
    scope = f"{h.get('CREATOR', '') or ''} {h.get('TELESCOP', '') or ''}".upper()
    return next((v for k, v in SENSOR_BY_SCOPE if k in scope), None)


def for_frame(frame: Path | None, subs_dir: Path | None = None) -> tuple[str, str]:
    """(Siril sensor name, where it came from)."""
    try:
        if frame and Path(frame).exists():
            s = _sensor_of(Path(frame))
            if s:
                return s, f"header of {Path(frame).name}"
    except Exception:                                        # noqa: BLE001
        pass
    if subs_dir and Path(subs_dir).is_dir():
        subs = sorted(Path(subs_dir).glob("*.fit*"))
        if subs:
            pick = subs[:: max(1, len(subs) // 7)][:7]
            names = Counter()
            for q in pick:
                try:
                    s = _sensor_of(q)
                    if s:
                        names[s] += 1
                except Exception:                            # noqa: BLE001
                    continue
            if names:
                s, n = names.most_common(1)[0]
                return s, f"headers of {n}/{len(pick)} subs"
    return DEFAULT, "no sensor in the headers: the S30 Pro default"


def for_target(tid: str, frame: Path | None = None) -> tuple[str, str]:
    return for_frame(frame, ROOT / "siril" / tid / "subs")
