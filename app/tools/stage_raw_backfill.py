"""Add the album's raw (the Raw system pipeline's output) to every photo's stage images, without re-making them.

Owner 2026-12-04: "The raw pipeline doesn't show the resulting raw image on the right." Stage images made before the Raw
pipeline existed have no "raw" entry; tools/stage_previews.py makes it from now on. Run after a Ship that remade raws.

    python tools/stage_raw_backfill.py          every photo with stage images
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import stage_previews as SP  # noqa: E402

TITLE = "Raw (the album's before)"
DOES = ("The Raw system pipeline's output: our stack, colour-calibrated (SPCC) and display-stretched -- nothing else. "
        "The slider's 'before' in the album.")


def backfill(d: Path) -> str:
    idx = d / "index.json"
    data = json.loads(idx.read_text(encoding="utf-8"))
    tid = data.get("target") or d.name
    album = sorted((ROOT / "photos").glob(f"{SP._stem(tid)}_*_conditioned.jpg"))
    raw = SP.album_raw(album[-1]) if album else None
    stages = [s for s in data.get("stages", []) if s.get("key") != "raw"]
    if raw is None:
        data["stages"] = stages
        idx.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return "no raw paired"
    f = d / "95_raw.jpg"
    kb = SP.to_jpeg(SP.small(SP.read_jpeg(raw)), f) / 1024
    stages.append({"key": "raw", "title": TITLE, "does": DOES, "file": f.name, "kb": round(kb), "note": "",
                   "source": str(raw.relative_to(ROOT)), "made": raw.stat().st_mtime})
    data["stages"] = stages
    idx.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return raw.name


def main() -> int:
    base = ROOT / "data" / "stage_previews"
    n = 0
    for d in sorted(p for p in base.iterdir() if (p / "index.json").exists()):
        try:
            r = backfill(d)
            n += r != "no raw paired"
            print(f"  {d.name:10s} {r}")
        except Exception as e:                                # noqa: BLE001
            print(f"  ! {d.name}: {type(e).__name__}: {e}")
    print(f"{n} photos now show their raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
