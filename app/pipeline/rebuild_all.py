#!/usr/bin/env python3
"""Rebuild every target from subs, in parallel. Nothing is shipped.

Why this exists: the 2026-08-20 murk work changed the STACK (CFA drizzle,
experiments/MURK.md), so every master and every split has to be rebuilt to
benefit — not just re-finished. Serially that is ~6 min x 35 targets, and
most of it is one core waiting on GraXpert or StarNet while fifteen others
idle.

Each target is independent: its own subs, its own work dir, its own Siril
process. So the whole thing is embarrassingly parallel and the only real
limits are cores and peak disk.

Stages per target:
  1 stack        CFA drizzle pf0.7, reference frame pinned (framing is
                 reproducible; see _pinned_ref in pipelines.py)
  2 bgext        GraXpert background extraction
  3 condition    the protected chain with this target's class knobs

Disk: stacking writes ~5 GB of sequences per target and deletes them as soon
as the master exists, so peak usage is about 5 GB x --jobs, not 5 GB x 35.

Usage:
  python pipeline/rebuild_all.py --dry-run            # what would run, and why
  python pipeline/rebuild_all.py --jobs 4             # everything
  python pipeline/rebuild_all.py m17 ngc891 --jobs 2  # just these
  python pipeline/rebuild_all.py --skip-stack         # re-condition only
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


RENDER_ANYWAY = False      # --render-anyway: a re-stack that cannot run renders the existing master


def _one(tid: str, skip_stack: bool, out_root: str | None, render_anyway: bool = False) -> dict:
    """Run one target end to end. Imported fresh in each worker process."""
    import pipelines as P
    import progress
    progress.watch_prints(tid)                              # "frame i/n" from the stack -> the panel
    import resources
    _peak = resources.PeakMem()                             # this photo's peak RAM, for the next scheduling
    t = P.TARGETS[tid]
    r = {"tid": tid, "preset": t.preset, "ok": False, "stages": {}}
    t0 = time.time()
    # 12-13: the pool REUSES worker processes, and the node trace is inherited through os.environ (ASIP_NODE_TRACE).
    # NGC 6871's trace was still set when the same worker took IC 434, so IC 434's stack and render stamped into it
    # (ic434full_protected.trace.json: seed ngc6871, output "ngc6871full_protected.jpg"). Each target starts its own.
    try:
        _pname, _ids = P.NT.expected_for_preset(t.preset)
        P.NT.begin(f"{tid}|{time.strftime('%Y%m%d_%H%M%S')}|condition", _ids,
                   HERE.parent / "siril" / tid / "output" / f"{tid}full_protected.trace.json")
    except Exception as e:                                    # noqa: BLE001 -- the trace never stops a render
        P.NT.os.environ.pop(P.NT.ENV, None)
        print(f"  {tid}: node trace not started ({type(e).__name__}: {e})", flush=True)
    try:
        local = HERE.parent / "siril" / tid
        subs = local / "subs"
        master = local / "output" / f"{tid}_master.fits"

        if not skip_stack:
            s0 = time.time()
            progress.stage(tid, "stack")
            if getattr(t, "master_from", ""):
                # The telescope's own stack is the master; see
                # pipelines.master_from_stack.
                master = P.master_from_stack(t)
            else:
                if not subs.exists() or not any(subs.glob("*.fit*")):
                    r["error"] = "no subs"
                    return r
                try:
                    master = P.stack(t, subs, classic=False)
                except (Exception, SystemExit) as e:          # noqa: BLE001
                    # the plan's album run (owner 2026-11-28): the four largest targets need more
                    # scratch than the disk has; they keep their master until a batched re-stack
                    if not (render_anyway and master.exists()):
                        raise
                    r["note"] = f"re-stack did not run ({type(e).__name__}: {str(e)[:160]}); rendered from the existing master"
                    r["keep_masters"] = True
                    print(f"  {tid}: {r['note']}", flush=True)
            r["stages"]["stack"] = time.time() - s0
        if not master.exists():
            r["error"] = "no master"
            return r
        # The master's FILTER keyword decides its colour calibration (SPCC's filter curve) and the dual-band
        # node, and Siril copies it from ONE frame: NGC 6871's said IRCUT over 777 LP subs of 792
        # (2026-12-01). The label is the majority of its staged subs.
        if not getattr(t, "master_from", ""):
            try:
                import re as _re
                from collections import Counter
                from astropy.io import fits as _fits
                tags = Counter(m.group(1) for q in subs.glob("*.fit*") if (m := _re.search(r"_(LP|IRCUT)_", q.name)))
                if tags:
                    major = tags.most_common(1)[0][0]
                    cur = str(_fits.getheader(str(master)).get("FILTER", "")).strip()
                    if cur.upper() != major:
                        _fits.setval(str(master), "FILTER", value=major)
                        print(f"  {tid}: master FILTER {cur or '(none)'} -> {major} (its subs: {dict(tags)})", flush=True)
            except Exception as e:                          # noqa: BLE001
                print(f"  {tid}: FILTER label not checked ({type(e).__name__}: {e})", flush=True)

        bgext = local / "work_prot" / f"{tid}full_bgext.fits"
        bgext.parent.mkdir(parents=True, exist_ok=True)
        s0 = time.time()
        progress.stage(tid, "bgext")
        P.graxpert_bgext(master, bgext)
        r["stages"]["bgext"] = time.time() - s0
        if not bgext.exists():
            r["error"] = "bgext produced nothing"
            return r

        s0 = time.time()
        progress.stage(tid, "condition")
        import supersample
        keep = r.get("keep_masters") and not supersample.current(t)   # no new 2x for a kept master
        preview = P.condition(t, bgext, recipe="galaxy-protected",
                              extra_args=["--no-supersample"] if keep else None)
        r["stages"]["condition"] = time.time() - s0
        r["preview"] = str(preview)

        if out_root:
            dst = Path(out_root) / f"{tid}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import bins as _bins
            if dst.parent.resolve() == _bins.REVIEW.resolve():
                # owner 2026-12-13 10:10: "Make sure they are all ASIP 3 so I can give them a proper rate." This render
                # ran the album's production pipeline (no Gaia star colour, no filter nodes), so it does NOT go to
                # review: main() renders the target with ASIP 3 once the batch's stacking is done and places that
                r["review_asip3"] = True
                print(f"  {tid}: review waits for its ASIP 3 render (the production render stays in output/)", flush=True)
            else:
                shutil.copy2(preview, dst)
        r["ok"] = True
        try:
            import step_timer
            for k, v in r["stages"].items():                  # stack, bgext, condition
                step_timer.record(tid, k, v)
            step_timer.record(tid, "peak_mem_gb", _peak.stop())
        except Exception:                                      # noqa: BLE001
            pass
    except (Exception, SystemExit) as e:                    # noqa: BLE001
        # SystemExit too: stack() REFUSES with it (e.g. "re-stack needs ~204 GB of
        # scratch ... only 156 GB is free"), and SystemExit is not an Exception, so one
        # target's refusal aborted the whole run and the targets after it went
        # unconditioned (NGC 7293 vs NGC 1055 / NGC 253, 2026-11-25). A refusal is
        # that target's red row, not the night's end.
        r["error"] = f"{type(e).__name__}: {e}"
        r["trace"] = traceback.format_exc()[-1200:]
    r["secs"] = time.time() - t0
    return r


def _record_pass(tid: str, stacked: bool, why: str) -> None:
    """A fresh master records the checksums it was built from, and every
    finished render is marked shippable. ship_rebuilt ships only marked
    renders, so nothing made without the gate's evidence reaches photos/."""
    sys.path.insert(0, str(HERE.parent / "tools"))
    from new_data_gate import mark_shippable, write_manifest
    if stacked:
        write_manifest(tid, HERE.parent / "siril" / tid / "subs")
    mark_shippable(tid, why)


def main() -> int:
    import pipelines as P

    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="default: every target with subs")
    ap.add_argument("--preset", action="append", default=None,
                    choices=["galaxy", "nebula", "cluster"],
                    help="only targets of this class; repeatable. Default: "
                         "all three. This is the album's Condition button: "
                         "the panel offers exactly these because Target.preset "
                         "is exactly these, so the choice on screen and the "
                         "filter here cannot drift apart")
    ap.add_argument("--jobs", type=int, default=4,
                    help="targets in flight. GraXpert and StarNet are already "
                         "multi-threaded, so this is not cores/1 — 4 on a "
                         "16-core box keeps them all busy without thrashing. "
                         "Peak disk is ~5 GB x jobs while stacking")
    ap.add_argument("--skip-stack", action="store_true",
                    help="reuse the existing master (re-condition only)")
    ap.add_argument("--restack-sky-stale", action="store_true",
                    help="also restack targets whose master was built with an older frame sky "
                         "version, when a version since then changed their class "
                         "(frame_sky.CHANGED_FOR). Frame sky runs at stack time, so a "
                         "re-render alone never applies it")
    ap.add_argument("--restack-new", action="store_true",
                    help="with --skip-stack: any target whose stash holds "
                         "subs captured AFTER its master was built is stacked "
                         "in full anyway, everything else is re-conditioned. "
                         "This is what lets the Condition button pick up a "
                         "night. Without it --skip-stack reuses the old "
                         "master, so a deposit lands in the stash and never "
                         "reaches a render")
    ap.add_argument("--out", default=None,
                    help="also copy each finished preview here, for review")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-confirmed", action="store_true",
                    help="also re-render the owner's CONFIRMED photos (shipping_review/confirm). Off: they are banked")
    ap.add_argument("--skip-in-out", action="store_true",
                    help="with --out: skip a target whose render is already in the --out folder (a resumed run)")
    ap.add_argument("--adaptive", action="store_true",
                    help="start the next photo only while the machine has room (owner 2026-11-29): CPU and "
                         "RAM under --start-below %%, its expected peak RAM within --budget %%, at most "
                         "--max-jobs at once, and a resource line in the log every 2 min")
    ap.add_argument("--budget", type=float, default=95.0)
    ap.add_argument("--start-below", type=float, default=60.0)
    ap.add_argument("--max-jobs", type=int, default=2)
    ap.add_argument("--smallest-first", action="store_true",
                    help="fewest subs first (the default is biggest first)")
    ap.add_argument("--render-anyway", action="store_true",
                    help="a target whose re-stack refuses or fails is rendered from its existing "
                         "master (the note says so) instead of being skipped")
    a = ap.parse_args()

    ids = a.targets or [t.id for t in P.TARGETS.values()]
    # The owner's CONFIRMED photos are banked (2026-12-01: "Bank these and work on the rest"): never re-rendered
    # unless asked by name with --include-confirmed.
    conf_json = Path(__file__).resolve().parent.parent / "shipping_review" / "confirm" / "confirmed.json"   # tools/bins.py
    if conf_json.exists() and not a.include_confirmed:
        import json as _json
        banked = set(_json.loads(conf_json.read_text(encoding="utf-8")).get("photos", {}))
        if banked & set(ids):
            print(f"CONFIRMED, left alone: {len(banked & set(ids))} ({' '.join(sorted(banked & set(ids)))})", flush=True)
        ids = [i for i in ids if i not in banked]
    # A preset filter narrows whatever `ids` already is, so naming targets
    # explicitly AND passing --preset means the intersection rather than one
    # silently winning over the other.
    want_presets = set(a.preset) if a.preset else None

    # Which targets the deposit actually gave new frames to. Computed BEFORE
    # the eligibility loop, because a target being re-stacked must not be
    # skipped by the "--skip-stack but no master" test — it is about to build
    # the master it lacks.
    restack: set[str] = set()
    evidence: dict[str, dict] = {}
    if a.restack_new:
        # THE GATE (2026-09-11). Nothing is stacked or conditioned without
        # evidence that its data differs from what its render was built from:
        # subs that cover the target's field and whose checksums are not in
        # its master's manifest (or, for a master older than manifests, were
        # captured after it and duplicate nothing before it). Every other
        # target is LEFT ALONE, not re-conditioned "while we are here". That
        # was the old behaviour, and on 2026-09-11 it spent 80 minutes
        # re-rendering 43 targets nothing had been added to. Re-rendering
        # after a recipe change is its own stage, `recondition`.
        #
        # The old test also asked whether the STAGED set changed after the
        # master (subs-dir mtime, count > STACKCNT x 1.4). A working folder
        # emptied and re-filled with the same files passes that test, which
        # is how M10 was restacked from 90 July subs it already had. The
        # manifest now answers the case that test was for (a master rebuilt
        # without staging) by content. See tools/new_data_gate.py.
        sys.path.insert(0, str(HERE.parent / "tools"))
        from new_data_gate import gate
        evidence = gate(ids)
        restack = {tid for tid, v in evidence.items() if v.get("pass")}

        print(f"--restack-new: {len(restack)} target(s) need their stack "
              f"rebuilt" + (f" — {', '.join(sorted(restack))}"
                            if restack else " (nothing new to fold in)"))

        # There is deliberately NO "staged vs available" guard here.
        #
        # One was tried and it refused three healthy targets: it compared the
        # staged count against every sub in the folder, but a folder's subs
        # are not all a target's. m17 stages 30 of 523 because it YIELDS the
        # rest to ngc6605, and m24 and sadr hold frames that point elsewhere
        # and are correctly left behind. The counts differ in normal
        # operation, so the comparison cannot mean what it needs to mean.
        #
        # The failure it was aimed at — staging dying and this restacking the
        # old subs anyway — belongs to the stage runner, which now stops the
        # Condition stage when a step fails instead of carrying on to the
        # next one (Stage.stop_on_fail in tools/deposit_stage.py).

    if a.restack_sky_stale:
        import json as _json
        import re as _re
        import frame_sky as _FS
        stale = set()
        for tid in ids:
            t = P.TARGETS.get(tid)
            if t is None or not P.uses_frame_sky(tid):
                continue
            man = HERE.parent / "siril" / tid / "output" / f"{tid}_master.subs.json"
            try:
                rec = _json.loads(man.read_text(encoding="utf-8")).get("recipe") or ""
            except (OSError, ValueError):
                continue
            mm = _re.search(r"sky=frame(\d+)", rec)
            built = int(mm.group(1)) if mm else 0
            if any(t.preset in _FS.CHANGED_FOR.get(v, set()) for v in range(built + 1, _FS.VERSION + 1)):
                stale.add(tid)
        restack |= stale
        print(f"--restack-sky-stale: {len(stale)} target(s) built with an older frame sky that "
              f"changed for their class" + (f" — {', '.join(sorted(stale))}" if stale else ""))

    todo, skipped = [], []
    for tid in ids:
        if tid not in P.TARGETS:
            skipped.append((tid, "not a known target"))
            continue
        if want_presets and P.TARGETS[tid].preset not in want_presets:
            skipped.append((tid, f"preset {P.TARGETS[tid].preset} not selected"))
            continue
        if a.restack_new and tid not in restack:
            v = evidence.get(tid) or {}
            skipped.append((tid, "gate: " + (v.get("why")
                                             or "no data its master lacks")))
            continue
        subs = HERE.parent / "siril" / tid / "subs"
        n = len(list(subs.glob("*.fit*"))) if subs.exists() else 0
        master = HERE.parent / "siril" / tid / "output" / f"{tid}_master.fits"
        stacking = not a.skip_stack or tid in restack
        if not stacking and not master.exists():
            skipped.append((tid, "--skip-stack but no master"))
        elif stacking and n == 0 and not getattr(P.TARGETS[tid], "master_from", ""):
            skipped.append((tid, "no subs"))
        else:
            todo.append((tid, n))

    print(f"{len(todo)} to rebuild, {len(skipped)} skipped, --jobs {a.jobs}")
    for tid, why in skipped:
        print(f"  skip {tid:10} {why}")
    if a.dry_run:
        for tid, n in todo:
            pinned = (HERE.parent / "siril" / tid / "reference_frame.txt").exists()
            how = "RESTACK" if (not a.skip_stack or tid in restack) else "condition"
            print(f"  {tid:10} {n:4d} subs  preset={P.TARGETS[tid].preset:8}"
                  f"  ref {'pinned' if pinned else 'will be recorded'}"
                  f"  {how}")
        return 0
    if not todo:
        # nothing to rebuild is a finished stage, not a failure: every target with new subs can be CONFIRMED
        # (2026-12-11: rc 1 here made Condition report "FAILED -- stage stopped" after staging 2,625 subs)
        print("nothing to rebuild")
        return 0

    # Parallelism the DISK can carry. The 5 GB-per-target figure above is a
    # re-condition; a re-STACK converts and registers every sub, and the
    # registered sequence is 3-channel float: P.SCRATCH_PER_SUB_BYTE, about
    # nine times the subs (a 1,700-sub target is ~240 GB). Guessing three
    # times filled 285 GB with four stacks on 2026-11-15, then the whole disk
    # with three. Biggest first, and only as many at once as fit with a margin.
    jobs = a.jobs
    needs = []
    for tid, n in todo:
        if not a.skip_stack or tid in restack:
            subs = HERE.parent / "siril" / tid / "subs"
            needs.append(P.stack_scratch_bytes(subs) if subs.exists() else 0.0)
    if needs:
        free = shutil.disk_usage(str(HERE))[2] - 20e9
        needs.sort(reverse=True)
        fit = 0
        for k in range(min(a.jobs, len(needs))):
            if sum(needs[:k + 1]) <= free:
                fit = k + 1
        jobs = max(1, fit)
        if jobs < a.jobs:
            print(f"  --jobs {a.jobs} -> {jobs}: the largest re-stacks need "
                  + ", ".join(f"{x / 1e9:.0f}" for x in needs[:a.jobs])
                  + f" GB of scratch and {free / 1e9:.0f} GB is free beyond the margin")
    # biggest first, so a late refusal cannot strand it; --smallest-first (owner 2026-11-28, the
    # album run: "Flip the order") so the many quick photos land first and the giants run last
    todo.sort(key=lambda x: x[1] if a.smallest_first else -x[1])
    if a.skip_in_out and a.out:
        have = {p.stem for p in Path(a.out).glob("*.jpg")}
        todo = [x for x in todo if x[0] not in have]
        print(f"  resumed: {len(have)} render(s) already in {a.out} skipped; {len(todo)} to go", flush=True)

    # THE PIN NODE (owner 2026-11-30: "All eligible, the node should be automatic"; "If we were not
    # going to repin, that node would not be in there"). Before anything is stacked, here in the main
    # process (a pin must never change while its target stacks), every target about to stack has its
    # reference chosen by coverage: tools/choose_pin.py --auto re-pins only when the best candidate
    # covers >= 10 points more of the exposure. A re-pin forces that target's re-stack.
    if not a.dry_run:
        for tid, _n in todo:
            if a.skip_stack and tid not in restack:
                continue
            T = P.TARGETS[tid]
            if getattr(T, "master_from", None) or "mosaic" in str(getattr(T, "usb_folder", "")).lower():
                continue                                    # the telescope's own stack: no pin to choose
            try:
                r = subprocess.run([sys.executable, str(HERE.parent / "tools" / "choose_pin.py"), tid, "--auto"],
                                   capture_output=True, text=True, timeout=1800)
                out = r.stdout.splitlines()
                said = next((x for x in out if x.startswith("auto:") or x.startswith("no candidate")),
                            next((x for x in out if x.startswith("pinned")), (out or ["(no output)"])[-1]))
                print(f"  pin node {tid}: {said.strip()}", flush=True)
                if "RE-PIN" in r.stdout or ("pinned ->" in r.stdout and "auto: kept" not in r.stdout):
                    restack.add(tid)
            except Exception as e:                          # noqa: BLE001
                print(f"  pin node {tid}: not run ({type(e).__name__}: {e})", flush=True)

    t0 = time.time()
    done, failed = [], []
    try:                                                    # THE APP's System panel (progress.py)
        import progress
        try:
            hist = json.loads((HERE.parent / "data" / "step_timings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            hist = {}
        def _est(tid):                                      # last time's stack + background + condition
            h = hist.get(tid) or {}
            v = sum(float(h[k]) for k in ("stack", "bgext", "condition") if k in h)
            return round(v, 1) if v > 0 else None
        progress.run_start([{"id": tid, "name": P.TARGETS[tid].obj_name, "preset": P.TARGETS[tid].preset,
                             "est": _est(tid)} for tid, _ in todo], jobs=jobs,
                           note=("re-render from masters" if a.skip_stack else "re-stack and re-render"))
    except Exception:                                       # noqa: BLE001
        progress = None
    if a.adaptive:
        jobs = max(1, a.max_jobs)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        # skip_stack is decided PER TARGET, not once for the run: the ones
        # the deposit gave new frames to are stacked in full, the rest reuse
        # their master. That is the whole point of --restack-new.
        futs = ({} if a.adaptive else
                {ex.submit(_one, tid, a.skip_stack and tid not in restack, a.out, a.render_anyway): tid
                 for tid, _ in todo})

        def adaptive():
            # owner 2026-11-29: run two at once when the machine has room. A photo starts only when CPU
            # and RAM are under --start-below, its expected peak (resources.est_mem_gb: its own last
            # peak, else from its subs) fits inside --budget of the RAM, and its re-stack scratch fits
            # the disk beside the ones running. GPU steps take turns anyway (tools/gpu_lock.py).
            import resources
            from collections import deque
            pend = deque(todo)
            run: dict = {}
            last = 0.0
            base = resources.usage()["ram_used"]             # the machine's own use before any photo
            while pend or run:
                while pend and len(run) < jobs:
                    tid, n = pend[0]
                    need = resources.est_mem_gb(tid, n)
                    subs = HERE.parent / "siril" / tid / "subs"
                    scratch = (P.stack_scratch_bytes(subs) if subs.exists() and
                               (not a.skip_stack or tid in restack) else 0.0)
                    if run:
                        # MEASURED rule (tools/measure_load.py, 2026-11-29): RAM is the limit -- small photos
                        # peak at 11-17 GB each over a ~14 GB idle machine; two at once reached 98% of 33 GB
                        # for a 1.35x gain. Admit only if the idle baseline + every running photo's PEAK + this
                        # one's peak fit inside --budget of the RAM (peaks, not the current use: a photo in a
                        # quiet phase still reaches its peak later). CPU stayed 22-29%, so it is not a limit.
                        u = resources.usage()
                        free_disk = shutil.disk_usage(str(HERE))[2] - 20e9 - sum(x[2] for x in run.values())
                        peaks = base + sum(x[1] for x in run.values()) + need
                        if peaks > a.budget / 100.0 * u["ram_total"] or scratch > free_disk:
                            break
                    f = ex.submit(_one, tid, a.skip_stack and tid not in restack, a.out, a.render_anyway)
                    run[f] = (tid, need, scratch)
                    pend.popleft()
                    print(f"  started {tid} (expected peak RAM {need:.1f} GB; {len(run)} running)", flush=True)
                ready, _ = wait(list(run), timeout=30, return_when=FIRST_COMPLETED)
                if time.time() - last >= 120:
                    last = time.time()
                    print(resources.line(resources.usage(), [x[0] for x in run.values()]), flush=True)
                for f in ready:
                    run.pop(f, None)
                    yield f

        def finished():
            # A heartbeat while targets are in flight. A 2x stack (supersample.py) can run
            # over an hour, the stage's idle watchdog stops a run that prints nothing for
            # one, and the workers' own output does not always reach this pipe.
            pending = set(futs)
            while pending:
                ready, pending = wait(pending, timeout=600, return_when=FIRST_COMPLETED)
                if not ready:
                    print(f"  ... {len(pending)} target(s) still in flight "
                          f"({(time.time() - t0) / 60:.0f} min)", flush=True)
                yield from ready

        for i, f in enumerate(adaptive() if a.adaptive else finished(), 1):
            r = f.result()
            el = time.time() - t0
            rate = el / i
            eta = rate * (len(todo) - i)
            if progress is not None:
                progress.run_result(r["tid"], r["ok"], r.get("secs", 0.0), r.get("stages"), r.get("error", ""))
            if r["ok"]:
                done.append(r)
                stacked = not a.skip_stack or r["tid"] in restack
                _record_pass(r["tid"], stacked,
                             (evidence.get(r["tid"]) or {}).get("basis")
                             or ("explicit re-condition" if a.skip_stack
                                 else "full rebuild"))
                st = "  ".join(f"{k} {v/60:.1f}m" for k, v in r["stages"].items())
                print(f"[{i}/{len(todo)}] {r['tid']:10} OK {r['secs']/60:5.1f}m "
                      f"({st})   ETA {eta/60:.0f}m")
            else:
                failed.append(r)
                print(f"[{i}/{len(todo)}] {r['tid']:10} FAILED — {r['error']}")

    el = time.time() - t0
    if progress is not None:
        progress.run_end("finished" if not failed else "finished with failures")
    if done:
        per = el / len(done)
        print(f"{per/60:.1f} min per target at --jobs {jobs}")
        # NOT sum(secs)/wall. Every per-target time here was measured WHILE
        # the others ran, so that ratio just restates --jobs and always looks
        # like a perfect speedup: the first 3-target run reported "3.0x" when
        # the true gain was about 1.2x. GraXpert and StarNet are already
        # multi-threaded, so concurrent targets divide the same cores rather
        # than adding any.
        print("  (for the real speedup compare against a --jobs 1 run; do not "
              "divide summed per-target times by the wall clock)")
    failed += _review_asip3([r["tid"] for r in done if r.get("review_asip3")])
    for r in failed:
        print(f"\n--- {r['tid']}: {r['error']}\n{r.get('trace','')}")
    return 1 if failed else 0


def _review_asip3(tids: list[str]) -> list[dict]:
    """Owner 2026-12-13: every photo in review is an ASIP 3 render. One at a time, after the batch (one heavy job at a
    time): png_chain_gate renders the target through the app with the ASIP 3 pipeline into dev_review/ASIP 3.0.0/<NAME>/
    (failing if its stack is older than a staged sub), then asip3_folders forwards it to review (crop + signature;
    an unrated photo already there goes to review/_older). A target whose ASIP 3 render fails gets NO review photo."""
    if not tids:
        return []
    import pipelines as P
    root = HERE.parent
    gate, folders = root / "experiments/asip3_render/png_chain_gate.py", root / "experiments/asip3_render/asip3_folders.py"
    epoch = "Condition " + time.strftime("%Y-%m-%d")
    bad = []
    print(f"\nreview: {len(tids)} ASIP 3 render(s) -- {', '.join(tids)}", flush=True)
    for i, tid in enumerate(tids, 1):
        name = P.TARGETS[tid].obj_name
        print(f"  [{i}/{len(tids)}] {tid}: ASIP 3 render for review", flush=True)
        s0 = time.time()
        r = subprocess.run([sys.executable, "-u", str(gate), tid, name, "--epoch", epoch, "--need-restack"],
                           cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            r = subprocess.run([sys.executable, "-u", str(folders), tid], cwd=str(root),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            sent = "sent to review (" in r.stdout
        else:
            sent = False
        if sent:
            print(f"  [{i}/{len(tids)}] {tid}: ASIP 3 render in review ({(time.time() - s0) / 60:.1f} min)", flush=True)
        else:
            tail = (r.stdout + r.stderr)[-600:]
            print(f"  [{i}/{len(tids)}] {tid}: ASIP 3 review render FAILED -- no review photo\n{tail}", flush=True)
            bad.append({"tid": tid, "error": "ASIP 3 review render failed (owner 12-13: review holds ASIP 3 only)",
                        "trace": tail})
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
