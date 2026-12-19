#!/usr/bin/env python3
"""
Download OpenNGC (Mattia Verga et al., CC-BY-SA 4.0) and produce
data/openngc.json — a magnitude-filtered NGC/IC list the album can merge with
the hand-curated catalog.json.

Usage:
    python3 update_ngc.py                  # default: V-mag ≤ 12
    python3 update_ngc.py --mag 13.5       # raise the cutoff
    python3 update_ngc.py --mag 99         # everything

Source: https://github.com/mattiaverga/OpenNGC
"""

from __future__ import annotations
import argparse
import csv
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "openngc.json"
SOURCES = [
    "https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv",
    "https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/addendum.csv",
]

TYPE_MAP = {
    "G":      "Galaxy",
    "GPair":  "Galaxy Pair",
    "GTrpl":  "Galaxy Triplet",
    "GGroup": "Galaxy Group",
    "OCl":    "Open Cluster",
    "GCl":    "Globular Cluster",
    "Cl+N":   "Cluster + Nebula",
    "AGN":    "Active Galactic Nucleus",
    "EmN":    "Emission Nebula",
    "Neb":    "Nebula",
    "HII":    "HII Region",
    "RfN":    "Reflection Nebula",
    "SNR":    "Supernova Remnant",
    "PN":     "Planetary Nebula",
    "DrkN":   "Dark Nebula",
    "Nova":   "Nova",
    "Star":   "Star",
    "**":     "Double Star",
    "*Ass":   "Stellar Association",
}

CONST_MAP = {
    "And":"Andromeda","Ant":"Antlia","Aps":"Apus","Aqr":"Aquarius","Aql":"Aquila",
    "Ara":"Ara","Ari":"Aries","Aur":"Auriga","Boo":"Boötes","Cae":"Caelum",
    "Cam":"Camelopardalis","Cnc":"Cancer","CVn":"Canes Venatici","CMa":"Canis Major",
    "CMi":"Canis Minor","Cap":"Capricornus","Car":"Carina","Cas":"Cassiopeia",
    "Cen":"Centaurus","Cep":"Cepheus","Cet":"Cetus","Cha":"Chamaeleon","Cir":"Circinus",
    "Col":"Columba","Com":"Coma Berenices","CrA":"Corona Australis","CrB":"Corona Borealis",
    "Crv":"Corvus","Crt":"Crater","Cru":"Crux","Cyg":"Cygnus","Del":"Delphinus",
    "Dor":"Dorado","Dra":"Draco","Equ":"Equuleus","Eri":"Eridanus","For":"Fornax",
    "Gem":"Gemini","Gru":"Grus","Her":"Hercules","Hor":"Horologium","Hya":"Hydra",
    "Hyi":"Hydrus","Ind":"Indus","Lac":"Lacerta","Leo":"Leo","LMi":"Leo Minor",
    "Lep":"Lepus","Lib":"Libra","Lup":"Lupus","Lyn":"Lynx","Lyr":"Lyra","Men":"Mensa",
    "Mic":"Microscopium","Mon":"Monoceros","Mus":"Musca","Nor":"Norma","Oct":"Octans",
    "Oph":"Ophiuchus","Ori":"Orion","Pav":"Pavo","Peg":"Pegasus","Per":"Perseus",
    "Phe":"Phoenix","Pic":"Pictor","Psc":"Pisces","PsA":"Piscis Austrinus","Pup":"Puppis",
    "Pyx":"Pyxis","Ret":"Reticulum","Sge":"Sagitta","Sgr":"Sagittarius","Sco":"Scorpius",
    "Scl":"Sculptor","Sct":"Scutum","Ser":"Serpens","Sex":"Sextans","Tau":"Taurus",
    "Tel":"Telescopium","Tri":"Triangulum","TrA":"Triangulum Australe","Tuc":"Tucana",
    "UMa":"Ursa Major","UMi":"Ursa Minor","Vel":"Vela","Vir":"Virgo","Vol":"Volans",
    "Vul":"Vulpecula",
}

NAME_RE = re.compile(r"^(NGC|IC)(\d+)$")


def parse_ra(s: str) -> float | None:
    if not s:
        return None
    parts = s.split(":")
    if len(parts) != 3:
        return None
    h, m, sec = parts
    return int(h) + int(m) / 60 + float(sec) / 3600


def parse_dec(s: str) -> float | None:
    if not s:
        return None
    sign = 1
    if s[0] == "-":
        sign = -1
        s = s[1:]
    elif s[0] == "+":
        s = s[1:]
    parts = s.split(":")
    if len(parts) != 3:
        return None
    d, m, sec = parts
    return sign * (int(d) + int(m) / 60 + float(sec) / 3600)


def best_mag(r: dict) -> float | None:
    """Prefer V, then B, then near-IR."""
    for key in ("V-Mag", "B-Mag", "J-Mag", "H-Mag", "K-Mag"):
        v = (r.get(key) or "").strip()
        if v:
            try:
                return float(v)
            except ValueError:
                pass
    return None


def normalise_id(name: str) -> str | None:
    m = NAME_RE.match(name.replace(" ", ""))
    if not m:
        return None
    return f"{m.group(1)}{int(m.group(2))}"


def fetch_csv(url: str) -> str:
    print(f"  ↓ {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "astro-album/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mag", type=float, default=12.0, help="Include objects up to this magnitude (default 12.0)")
    ap.add_argument("--no-stars", action="store_true", help="Skip Star, Double Star, Stellar Association entries")
    args = ap.parse_args()

    print(f"Fetching OpenNGC (mag ≤ {args.mag})…")
    rows: list[dict] = []
    for url in SOURCES:
        try:
            text = fetch_csv(url)
        except Exception as e:
            print(f"  ⚠ {url}: {e}", file=sys.stderr)
            continue
        reader = csv.DictReader(io.StringIO(text), delimiter=";")
        for r in reader:
            type_code = (r.get("Type") or "").strip()
            if type_code in {"Dup", "NonEx", "Other", ""}:
                continue
            if args.no_stars and type_code in {"Star", "**", "*Ass"}:
                continue
            obj_id = normalise_id(r.get("Name") or "")
            if not obj_id:
                continue
            ra = parse_ra((r.get("RA") or "").strip())
            dec = parse_dec((r.get("Dec") or "").strip())
            if ra is None or dec is None:
                continue
            mag = best_mag(r)
            if mag is None or mag > args.mag:
                continue
            common = (r.get("Common names") or "").split(",")[0].strip()
            messier = (r.get("M") or "").strip()
            aliases: list[str] = []
            if messier:
                num = re.sub(r"^0+", "", messier)
                if num:
                    aliases.append(f"M{num}")
            cross_ngc = (r.get("NGC") or "").strip()
            cross_ic = (r.get("IC") or "").strip()
            if obj_id.startswith("NGC") and cross_ic:
                num = re.sub(r"^0+", "", cross_ic)
                if num:
                    aliases.append(f"IC{num}")
            if obj_id.startswith("IC") and cross_ngc:
                num = re.sub(r"^0+", "", cross_ngc)
                if num:
                    aliases.append(f"NGC{num}")
            const = CONST_MAP.get((r.get("Const") or "").strip(), (r.get("Const") or "").strip())
            # Major/minor axis in arcminutes. OpenNGC ships these as raw
            # numbers; bail to None when missing or malformed. Without these
            # the app's resolvability filter has to fall back to a coarse
            # type-based guess and badly overestimates (e.g. it'd treat a
            # 1' galaxy as 5' just because it's typed "Galaxy").
            def _farc(key: str):
                v = (r.get(key) or "").strip()
                if not v: return None
                try: return round(float(v), 3)
                except ValueError: return None
            maj_arcmin = _farc("MajAx")
            min_arcmin = _farc("MinAx")
            entry = {
                "id": obj_id,
                "aliases": aliases,
                "name": common or obj_id,
                # Use a single "NGC" bucket — the catalog filter shows both
                # NGC and IC entries together. The id keeps the distinction.
                "catalog": "NGC",
                "type": TYPE_MAP.get(type_code, type_code),
                "ra": round(ra, 5),
                "dec": round(dec, 5),
                "magnitude": round(mag, 2),
                "constellation": const,
            }
            if maj_arcmin is not None: entry["majAxisArcmin"] = maj_arcmin
            if min_arcmin is not None: entry["minAxisArcmin"] = min_arcmin
            rows.append(entry)

    # Deduplicate by id, keep first
    seen: set[str] = set()
    out: list[dict] = []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        out.append(r)
    # Sort: NGC first by number, then IC by number
    def sort_key(r: dict) -> tuple[int, int]:
        m = NAME_RE.match(r["id"])
        cat_order = 0 if r["catalog"] == "NGC" else 1
        return (cat_order, int(m.group(2)) if m else 0)
    out.sort(key=sort_key)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "OpenNGC by Mattia Verga et al. (CC-BY-SA 4.0)",
        "url": "https://github.com/mattiaverga/OpenNGC",
        "mag_limit": args.mag,
        "count": len(out),
        "objects": out,
    }
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"Wrote {OUT.relative_to(ROOT)} — {len(out)} objects (V-mag ≤ {args.mag})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nAborted.")
