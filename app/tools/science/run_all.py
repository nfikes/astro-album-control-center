"""The Science batch runner: every target, every sub, resumable.

    python tools/science/run_all.py --all --dry-run
    python tools/science/run_all.py --all
    python tools/science/run_all.py --targets m45,ic1287,m81
    python tools/science/run_all.py --selftest

Scope is `pipeline/pipelines.py` TARGETS intersected with
`siril/<id>/subs/*.fit`; discard/held-out folders (not in TARGETS), the moon and
the planets are excluded. IRCUT subs get the Gaia zero point and feed the light
curves and tags. LP subs are measured for astrometry, time and sky, are stored
in the same per-sub directory but with `filter: "LP"`, and are never calibrated
or mixed into an IRCUT light curve.

The run is resumable: a sub is skipped when its record carries common.CODE_VERSION.
A target whose Gaia query or registration fails is written to
data/science/run_status.json with the reason, the index records it, and the
batch moves on. Never abort the batch on one target.

Disk guard: stop cleanly before starting if C: has under 60 GB free.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402
from tools.science import scope  # noqa: E402

STATUS = C.DATA / "run_status.json"
MIN_FREE_BYTES = 60 * 1024 ** 3


def free_bytes() -> int:
    drive = os.environ.get("SystemDrive", "C:") + "\\"
    try:
        return int(shutil.disk_usage(drive).free)
    except OSError:
        return MIN_FREE_BYTES


def _plan_line(z: dict) -> str:
    p = z["plan"]
    return (f"{z['id']}  {z['name']}  {z['type']}  "
            f"ircut={p['n_ircut']} lp={p['n_lp']} total={p['n_total']} "
            f"nights={p['n_nights']} hours={p['hours']:.2f} "
            f"master={'yes' if p['master'] else 'no'}")


def dry_run(targets: list[dict]) -> int:
    n_ir = n_lp = 0
    for z in targets:
        n_ir += z["plan"]["n_ircut"]
        n_lp += z["plan"]["n_lp"]
        print(_plan_line(z), flush=True)
    print(f"PLAN {len(targets)} targets, {n_ir} IRCUT subs, {n_lp} LP subs, "
          f"{n_ir + n_lp} total", flush=True)
    missing_master = [z["id"] for z in targets if not z["plan"]["master"]]
    if missing_master:
        print(f"WARNING {len(missing_master)} target(s) have no master: "
              f"{','.join(missing_master[:20])}", flush=True)
    return 0


def _write_status(tid: str, status: str, **kwargs) -> None:
    doc = C.read_json(STATUS) or {"generated_utc": None, "targets": {}}
    doc["generated_utc"] = C.Time.now().isot
    row = doc.setdefault("targets", {}).setdefault(tid, {})
    row.update(kwargs)
    row["status"] = status
    row["updated_utc"] = C.Time.now().isot
    C.write_json(STATUS, doc)


def mb_per_1000(target_dirs: list[Path]) -> tuple[float, float, int]:
    total = 0
    n = 0
    for d in target_dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
                n += 1
    mb = total / 1e6
    return mb, (mb / n * 1000.0 if n else 0.0), n


def run(targets: list[dict], limit: int | None = None, force: bool = False) -> int:
    if free_bytes() < MIN_FREE_BYTES:
        print(f"STOP only {free_bytes() / 1024 ** 3:.1f} GB free on C:; "
              f"the guard needs 60 GB. Nothing was started.", flush=True)
        return 3
    from tools.science import (build_index, catalogue, measure, night_gate,
                               orbit_snapshot, previews, sat_match, sky, tags,
                               target_data, trails)
    # One CelesTrak snapshot per UTC day, before any matching. fetch() keeps a
    # group already downloaded today, so repeat runs do not re-download.
    try:
        snap = orbit_snapshot.snapshot()
        n_bad = sum(1 for v in snap.get("groups", {}).values() if v.get("state") == "error")
        print(f"orbits {snap.get('day')}: {len(snap.get('groups', {})) - n_bad}/"
              f"{len(snap.get('groups', {}))} groups ok", flush=True)
    except Exception as e:  # noqa: BLE001 — no network must not stop the Science run
        print(f"! orbit snapshot: {type(e).__name__}: {e}", flush=True)
    failed = 0
    for z in targets:
        tid = z["id"]
        if free_bytes() < MIN_FREE_BYTES:
            print(f"STOP disk guard: under 60 GB free before {tid}; clean stop.", flush=True)
            return 3
        t0 = time.time()
        _write_status(tid, "running", name=z["name"], started_utc=C.Time.now().isot)
        print(f"@@WL 0.0 {tid} 0/{z['plan']['n_total']}", flush=True)
        try:
            if not z["plan"]["master"]:
                raise RuntimeError("no solved master in siril/<id>/output")
            stats = {}
            if z["plan"]["n_ircut"]:
                stats["ircut"] = measure.measure_target(
                    tid, filter_name="IRCUT", accept_legacy=(tid == "m31"),
                    limit=limit, force=force)
            if z["plan"]["n_lp"]:
                stats["lp"] = measure.measure_target(
                    tid, filter_name="LP", accept_legacy=False,
                    limit=limit, force=force)
            # Trail log: only subs with a detector hit, incremental. Then the
            # orbit match (site used in memory only) and pass rebuilding.
            try:
                tdoc = trails.build_target(tid, force=force)
                if int(tdoc.get("n_trails") or 0):
                    sat_match.match_target(tid, force=force)
            except Exception as te:  # noqa: BLE001 — trails must not fail photometry
                print(f"! trails {tid}: {type(te).__name__}: {te}", flush=True)
            if z["plan"]["n_ircut"]:
                cal = catalogue.calibrate(tid, force_gaia=False)
                cat = cal.get("catalogue") or {}
                if not cat.get("n_stars"):
                    raise RuntimeError("no stars in the catalogue after calibration")
            else:
                # LP-only fields have astrometry/time/sky but no Gaia-G
                # photometry. Write the small catalogue/calibration shells the
                # window and tags expect, and skip the pointless Gaia query.
                field = C.field_info(tid)
                cat = {
                    "target": z["name"], "id": tid, "catalogue": "Gaia DR3",
                    "field": field, "n_subs": 0, "n_subs_used": 0,
                    "n_nights": 0, "nights": [], "n_stars": 0, "n_gaia": 0,
                    "gaia_fraction": 0.0, "stars": {}, "only_lp": True,
                    "n_lp": z["plan"]["n_lp"],
                }
                C.write_json(C.DATA / f"catalogue_{tid}.json", cat)
                C.write_json(C.DATA / f"calib_{tid}.json",
                             {"target": tid, "generated_utc": C.Time.now().isot, "subs": []})
            sky.build(tid)
            # The night gate needs this target's sky file; run it before the
            # tags so transit vetting can reject a cloudy night.
            night_gate.main()
            tags_doc = tags.build(tid)
            # Transit timelapse (BRIEF 2026-12-09): a new flagged candidate gets
            # its small Barebones crop video on this same Science run, with no
            # one asking. Already-current videos are skipped by their signature.
            try:
                from tools.science import transit_timelapse
                transit_timelapse.main(["--auto", "--target", tid])
            except Exception as te:  # noqa: BLE001 — a video must not fail the measurement
                print(f"! timelapse {tid}: {type(te).__name__}: {te}", flush=True)
            target_data.build(tid)
            # Crosshair rows for the Variables & transits page. Precomputed
            # here because the browser should not load every catalogue and
            # every solved JPEG; a failure never fails the measurement.
            try:
                from tools.science import crosshairs
                crosshairs.build_target(tid)
            except Exception as ce:  # noqa: BLE001 — overlay rows are optional
                print(f"! crosshairs {tid}: {type(ce).__name__}: {ce}", flush=True)
            try:
                previews.preview(tid)
                previews.cutouts(tid)
            except Exception as pe:  # noqa: BLE001 — a preview must not fail good measurements
                print(f"! preview {tid}: {type(pe).__name__}: {pe}", flush=True)
            elapsed = time.time() - t0
            counts = tags_doc.get("counts", {})
            _write_status(
                tid, "ok", error=None, elapsed_s=round(elapsed, 1),
                n_ircut=z["plan"]["n_ircut"], n_lp=z["plan"]["n_lp"],
                n_stars=cat.get("n_stars"), n_gaia=cat.get("n_gaia"),
                n_subs_used=cat.get("n_subs_used"),
                n_tags=sum(counts.values()) if counts else 0,
                n_credible=tags_doc.get("n_credible", 0),
                seconds_ircut=stats.get("ircut", {}).get("seconds"),
                seconds_lp=stats.get("lp", {}).get("seconds"),
            )
            print(f"@@WL 100.0 {tid} {z['plan']['n_total']}/{z['plan']['n_total']}  "
                  f"{elapsed:.1f} s  stars={cat.get('n_stars')} "
                  f"tags={sum(counts.values()) if counts else 0} "
                  f"credible={tags_doc.get('n_credible', 0)}", flush=True)
        except Exception as e:  # noqa: BLE001 — one target must never stop the album
            failed += 1
            elapsed = time.time() - t0
            reason = f"{type(e).__name__}: {e}"
            _write_status(tid, "failed", error=reason, elapsed_s=round(elapsed, 1),
                          n_ircut=z["plan"]["n_ircut"], n_lp=z["plan"]["n_lp"])
            print(f"! {tid}: {reason}", flush=True)
        try:
            build_index.build()
        except Exception as e:  # noqa: BLE001 — the index is rebuilt at the end anyway
            print(f"! index after {tid}: {type(e).__name__}: {e}", flush=True)
    build_index.build()
    # Day Score calibration hook (owner 2026-12-08): the subs that just came
    # back measure what the sky was, so update the night's `measured` block and
    # then refit the forecast -> score calibration. Both are light (JSON only;
    # the cheap raw fallback touches a frame only when nothing measured it) and
    # emit @@WL lines for the album's progress strip. A failure here must never
    # fail the Science run.
    try:
        from tools import day_score_calibrate, day_score_measure
        print("@@WL 0.0 day-score measure", flush=True)
        nights = day_score_measure.measure_all()
        print(f"@@WL 50.0 day-score measured {len(nights)} night(s)", flush=True)
        cal = day_score_calibrate.calibrate()
        print(f"@@WL 100.0 day-score calibrated {cal.get('nights_used', 0)} night(s)", flush=True)
    except Exception as e:  # noqa: BLE001 — calibration must not stop the album
        print(f"! day score: {type(e).__name__}: {e}", flush=True)
    # Combined All-objects file (owner 2026-12-08): small enough for the Science
    # window to load every object at once; a failure here never fails the run.
    try:
        from tools.science import combine
        print("@@WL 0.0 combine", flush=True)
        combine.combine()
        print("@@WL 100.0 combined", flush=True)
    except Exception as e:  # noqa: BLE001 — the All view must not stop the album
        print(f"! combine: {type(e).__name__}: {e}", flush=True)
    # Compact All-objects list for the crosshair panel (small JSON only;
    # the per-target overlays were written above). Failure is cosmetic.
    try:
        from tools.science import crosshairs
        print("@@WL 0.0 crosshair index", flush=True)
        crosshairs.build_index()
        print("@@WL 100.0 crosshair index", flush=True)
    except Exception as e:  # noqa: BLE001 — never fail a run for the overlay index
        print(f"! crosshair index: {type(e).__name__}: {e}", flush=True)
    # Satellite globe positions (BRIEF 2026-12-09): one sub-satellite point per
    # matched trail, from the same orbit snapshots sat_match used. A failure
    # never fails the measurement run; the card shows its empty state instead.
    try:
        from tools.science import sat_globe
        print("@@WL 0.0 satellite globe", flush=True)
        sat_globe.build()
        print("@@WL 100.0 satellite globe", flush=True)
    except Exception as e:  # noqa: BLE001 — the globe is optional decoration
        print(f"! satellite globe: {type(e).__name__}: {e}", flush=True)
    dirs = [C.SUBS / z["id"] for z in targets if z["id"] != "m31"]
    mb, per_k, n_files = mb_per_1000(dirs)
    print(f"RUN DONE {len(targets) - failed}/{len(targets)} targets ok, {failed} failed; "
          f"{mb:.1f} MB over {n_files} new sub files, {per_k:.0f} MB per 1,000 subs",
          flush=True)
    return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure every album target, resumably.")
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--all", action="store_true", help="every scoped target")
    g.add_argument("--targets", default=None, help="comma-separated target ids")
    g.add_argument("--selftest", action="store_true", help="run the runner/vetting self-test")
    ap.add_argument("--dry-run", action="store_true", help="plan and counts only")
    ap.add_argument("--limit", type=int, default=None, help="measure only the first N subs per target")
    ap.add_argument("--force", action="store_true", help="re-measure even records at this code version")
    a = ap.parse_args()
    targets = scope.scoped_targets()
    if a.selftest:
        from tools.science import selftest
        rc = selftest.main()
        if rc != 0:
            return rc
        print(f"PASS runner scope: {len(targets)} targets with subs", flush=True)
        return 0
    if a.targets:
        want = [s.strip() for s in a.targets.split(",") if s.strip()]
        by_id = {z["id"]: z for z in targets}
        missing = [w for w in want if w not in by_id]
        if missing:
            print(f"not in scope: {', '.join(missing)}", file=sys.stderr)
            return 2
        chosen = [by_id[w] for w in want]
    elif a.all:
        chosen = targets
    else:
        ap.print_help()
        return 2
    if not chosen:
        print("nothing to do: no targets with subs", file=sys.stderr)
        return 2
    if a.dry_run:
        return dry_run(chosen)
    return run(chosen, limit=a.limit, force=a.force)


if __name__ == "__main__":
    sys.exit(main())
