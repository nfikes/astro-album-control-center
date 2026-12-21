#!/usr/bin/env python3
"""Run one stage of a deposit, with a log kept and a status file to poll.

    python tools/deposit_stage.py --list
    python tools/deposit_stage.py --stage preflight
    python tools/deposit_stage.py --stage ingest --since 2026-09-04
    python tools/deposit_stage.py --stage data
    python tools/deposit_stage.py --status

WHY A STAGE RUNNER
------------------
A night used to be twenty-odd hand-typed commands, and every hand-typed
command is a chance to type the wrong one. On 2026-09-05 that cost a spun CPU
core, two orphaned servers, and three JSON files reformatted wholesale.

So each stage is named, re-runnable, and identical every time. Two rules
follow from how a real night actually goes:

  * **A failure does not stop the run.** One target dying must never block a
    deposit — the skill has said so since the beginning ("If a stage fails on
    one target, ship its Seestar stack and say so"). The failure is recorded
    and the run carries on to the next thing.
  * **The log is the artifact.** Every stage keeps its complete output under
    `data/deposit_logs/<run>/`, forever, whether it passed or failed. A
    summary tells you something went wrong; only the log tells you what.

Every child runs under tools/run_watched.py, so no stage can spin forever or
leave an orphan behind — which is the specific thing that went wrong the day
this was written.

READ-ONLY STAGES are marked below and are always safe to run.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
LOG_ROOT = ROOT / "data" / "deposit_logs"
WATCH = [PY, str(ROOT / "tools" / "run_watched.py")]


class Stage:
    def __init__(self, key, title, steps, *, writes=False, timeout=3600,
                 idle=900, note="", stop_on_fail=False):
        self.key, self.title, self.steps = key, title, steps
        self.writes, self.timeout, self.idle, self.note = writes, timeout, idle, note
        # Stop the stage at the first failed step instead of running the rest.
        #
        # The default is to record and carry on, because one failure must not
        # cost the night. That is right when the steps are independent — the
        # data stage's seven tools each do their own job. It is wrong when a
        # later step consumes what an earlier one produced: on 2026-09-09
        # stage_subs died on an argparse error and rebuild_all then restacked
        # ngc6605 from the PREVIOUS night's subs, spending the same hours to
        # produce a master at the old depth, with every log green.
        self.stop_on_fail = stop_on_fail


def _t(*parts) -> list[str]:
    return [PY, str(ROOT / Path(*parts))]


ALL_PRESETS = ["galaxy", "nebula", "cluster"]


def observing_night() -> str:
    """The date a night's captures carry: noon to noon, local time.

    The calendar date is wrong for every press after midnight. On 2026-09-11
    at 00:16 "Categorize images" failed with "no captures on or after
    2026-09-11", because the night being categorised began at 21:03 on the
    10th and every sub is stamped 20260910-. A night is observed across
    midnight, so the default has to be too.
    """
    from datetime import datetime, timedelta
    return (datetime.now() - timedelta(hours=12)).date().isoformat()


def data_steps() -> list[list[str]]:
    """The data layer's tools, in order. Shared by `data` and `ship`, so
    shipping a render and re-indexing it cannot drift apart: a render copied
    into photos/ is not shipped until the album has re-read it, re-counted
    its depth, re-solved it and re-grouped its families."""
    return [_t("src", "rescan.py"), _t("tools", "frame_depth.py"),
            _t("tools", "view_index.py"),
            _t("tools", "build_photo_options.py"),
            # Measures only what changed (cached by path, mtime and
            # size), so a night costs seconds and a first run a minute.
            _t("tools", "score_clarity.py") + ["--quiet", "--top", "0"],
            _t("src", "sync_manifest.py"), _t("src", "solve_missing.py"),
            # AFTER the solves (2026-12-04): a raw the Raw pipeline just made can only be matched to its photo once
            # both are plate-solved (pair_framing), and a row once marked "shown alone" was never revisited -- 17
            # photos had a matching raw and no slider. --refresh re-derives only the generated single-button rows
            # (framing-checked); --prune drops rows whose photo was deleted (NGC 6866's Aug 1 duplicate).
            _t("tools", "build_photo_options.py") + ["--refresh", "--prune"],
            # LAST, and only here: it needs both the integration times
            # frame_depth writes and the plate solves solve_missing writes,
            # because it decides what is a family by projecting the catalogue
            # into each frame. Run earlier and a night's new deep mosaic is
            # silently not seen, and ships filed under whichever single object
            # its filename named.
            _t("tools", "build_families.py"),
            # the Collection box's milestones (hours, nights, sky covered): after the solves,
            # which its sky coverage reads (owner 2026-11-29)
            _t("tools", "milestones.py"),
            # Tonight's Best "needs more time": each master's subject SNR (only masters that changed)
            _t("tools", "integration_needs.py"),
            # Collection -> Inventory (owner 2026-12-11): what each master holds against its benchmark; reads the SNR
            # just measured, so after integration_needs
            _t("tools", "inventory_table.py"),
            # After the solves and the catalogue work it reads: the crop
            # box comes from each object's own plate solve. Only cuts what
            # is missing, so a night costs seconds.
            _t("tools", "build_closeups.py") + ["--quiet"],
            # After the solves too: a planet's marker is projected through
            # its frame's own plate solve. Hand-placed callouts are never
            # overwritten, so this can run every night.
            _t("tools", "build_planet_callouts.py"),
            # LAST in the data layer: it reads the solves, the callouts,
            # the close-ups and the view numbers, and describes what each
            # published image can actually offer.
            _t("tools", "build_capabilities.py") + ["--quiet"],
            # owner 2026-12-11: the Day Score is measured against the subs that came back and re-calibrated after
            # every deposit ("so the calculation can be tuned"); nothing ran these before
            _t("tools", "day_score_measure.py"), _t("tools", "day_score_calibrate.py")]


def drop_night() -> str:
    """The night this run should categorise.

    The clock's answer (noon to noon) is right whenever the telescope is
    emptied the same night it shot, which is most nights. It is wrong when it
    is emptied later: on 2026-09-20 the drive was plugged in at midday
    carrying the evening of the 18th, and both Categorize and the cloud
    report failed with "no captures on or after 2026-09-20" — a red button
    for data that was sitting right there.

    So the clock proposes and the stash disposes. If nothing in the stash is
    as new as the clock's night, the newest night the stash actually holds is
    used instead (deposit_inventory.newest_night, bounded to a fortnight).
    """
    tonight = observing_night()
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import deposit_inventory
        newest = deposit_inventory.newest_night()
    except Exception:                       # never let this break a press
        return tonight
    if newest and newest < tonight:
        print(f"note: nothing in the stash from {tonight}; its newest night "
              f"is {newest} — categorising from there")
        return newest
    return tonight


def stages(args) -> dict[str, Stage]:
    since = args.since or drop_night()
    # All three by default, which is what the panel shows pre-ticked: the
    # normal night conditions everything, and narrowing is the exception.
    presets = [p for p in (getattr(args, "preset", None) or ALL_PRESETS)
               if p in ALL_PRESETS] or ALL_PRESETS
    import re as _re
    targets = [t for t in (getattr(args, "target", None) or []) if _re.fullmatch(r"[a-z0-9_]{1,40}", t)]
    return {s.key: s for s in [
        # owner 2026-12-04: "It should be through the APPs API to do targeted restacking." POST /system-run
        # {"stages": ["restack-targets"], "targets": ["ngc7000"]}: those photos re-stacked from their subs with each
        # fork's own Stack settings (shared sky in the nebula fork), re-rendered by today's pipeline, the render
        # copied into the review folder. CONFIRMED photos are skipped (rebuild_all); nothing ships.
        Stage("restack-targets", "Re-stack and re-render the named photos (targeted)",
              [_t("tools", "stage_subs.py") + ["--only-new"],
               # no --skip-in-out (12-18): a NAMED photo is re-rendered even when a copy already sits in review --
               # that copy is the one being replaced (it goes to review/_older); skipping it made the press a no-op
               _t("pipeline", "rebuild_all.py") + targets + ["--adaptive", "--render-anyway",
                                                              "--out", "shipping_review/review"]] if targets else
              [[sys.executable, "-c", "raise SystemExit('restack-targets: no targets named (POST targets: [...])')"]],
              writes=True, timeout=86400, idle=14400,
              note=f"targets: {', '.join(targets) or 'none'} -- one at a time; writes siril/<id>/output and the "
                   "review folder only; Ship to album is still its own press"),
        Stage("preflight", "Preflight — everything checkable before the drive",
              [_t("tools", "deposit_preflight.py")],
              timeout=600, idle=300,
              note="read-only; exit 1 on any failure"),

        # --source only when a folder was actually chosen. Passing it
        # unconditionally would hand deposit_ingest.py an empty string and
        # defeat its auto-detect, which is the path that works when the
        # Seestar is simply plugged in.
        Stage("ingest", "Deposit from telescope — copy to two archives, verify",
              [_t("tools", "deposit_ingest.py") + ["--progress"]
               + (["--source", args.source] if getattr(args, "source", None)
                  else []),
               # owner 12-20: a banked plan says what this deposit should hold; what came in and what did not is
               # written beside the plan (tools/banked_plan.py). Informational: it never fails the deposit.
               _t("tools", "banked_plan.py") + ["check"]],
              writes=True, timeout=7200, idle=1800,
              note="does NOT wipe the drive. It proves the archive holds "
                   "exactly what the telescope holds; wiping stays yours."),

        # The cloud report rides along here because its verdict is needed
        # BEFORE Condition: a hazy night is a decision (stack it or not, merge
        # that night's telescope stack or not), and for a master_from target it
        # is the only lever there is — the device did the stacking.
        Stage("inventory", "Categorize — what the night delivered, and its route",
              [_t("tools", "deposit_inventory.py") + ["--since", since],
               _t("tools", "cloud_report.py") + ["--since", since]],
              timeout=3600, idle=900, note="read-only"),

        # owner 2026-12-14: "the APP could keep a dome for someone and compute the dome on every deposit"
        # owner 2026-12-16: "Make sure that the app when doing science will be able to do it on unmarked subs." The dome
        # step plate-solves EVERY sub, album target or not, so the transit light curves ride on its solves right after it.
        # owner 2026-12-17: "I feel like this is something the APP could set up itself" -- a video of every measured
        # transit night (the live star with a crosshair beside the stack, the light curve as it builds, the result)
        Stage("dome", "Sky dome — the night's subs added to it; known transits in frame measured",
              [_t("tools", "dome_deposit.py"),
               _t("tools", "science", "fields.py"),
               _t("tools", "science", "transit_video.py") + ["--auto"]],
              writes=True, timeout=21600, idle=3600,
              note="only the new subs and the sections they touch; a light curve per transit host and night; "
                   "a video of each night that caught a crossing"),

        Stage("qc", "QC — gross per-image failures across the drop",
              [_t("tools", "check_shipped.py") + ["--since", since]],
              timeout=1800, idle=900, note="read-only"),

        Stage("data", "Rebuild the data layer",
              data_steps(),
              writes=True, timeout=7200, idle=1800,
              note="view_index BEFORE the build, or published URLs renumber"),

        # Two checkers, and they answer different questions. deposit_check
        # asks whether the data layer is CONSISTENT — do the files agree
        # with each other and with the disk. check_objects asks whether the
        # album keeps its own EDITORIAL rules: a deep object has a showcase,
        # a solved image can be circled, an object with several photographs
        # names one master. A night can be perfectly consistent and still
        # break every one of those.
        Stage("check", "Verify the data layer — invariants, then the rules",
              [_t("tools", "deposit_check.py"),
               _t("tools", "check_objects.py")],
              timeout=1800, idle=900, note="read-only; exit 1 on any failure"),

        # Read-only, and placed HERE because it answers the question the
        # next stage is about to act on: which renders no longer reflect the
        # data on disk. It flags; it never re-conditions on its own, because
        # a re-stack is hours and that choice stays the operator's.
        Stage("stale", "Stale renders — which masters the new data outgrew",
              [_t("tools", "stale_renders.py")],
              timeout=1800, idle=900,
              note="read-only. Exit 2 = new data no master contains, act "
                   "before publishing. Exit 1 = under-stacked, deferrable. "
                   "A red row here does not block Run All."),

        # The heaviest stage in the night, and the one that was missing: it
        # is what turns a stack into a picture. `presets` comes from the
        # panel's three checkboxes and is passed straight through, because
        # Target.preset in pipeline/pipelines.py is exactly galaxy | nebula |
        # cluster — the choice on screen and the filter in the runner are
        # the same three strings, so they cannot drift.
        #
        # --skip-stack: this re-conditions from each target's existing
        # master. Re-stacking every target from subs is a different and much
        # longer job (~5 GB of scratch per target) and is not what a night's
        # deposit wants; pipeline/rebuild_all.py without the flag is still
        # there for when the STACK itself changed.
        # Condition is ALWAYS run after Deposit, so it has to be the stage
        # that turns a night into pictures. It did not used to be. Two links
        # were missing and both failed silently:
        #
        #   1. nothing staged the new subs. The stash filled up and
        #      siril/<id>/subs/ kept last night's frames, so even a re-stack
        #      would have restacked the old data.
        #   2. --skip-stack reused each existing master, so the deposit
        #      landed in the stash and never reached a render at all.
        #
        # Now: stage what is new, then THE GATE (tools/new_data_gate.py):
        # only a target with subs that cover its field and whose checksums
        # its master was not built from is re-stacked and conditioned.
        # Everything else is left alone. It used to be re-conditioned on
        # every press, which on 2026-09-11 was 80 minutes spent re-rendering
        # 43 targets nothing had been added to.
        Stage("condition", "Condition images — run the pipelines",
              [_t("tools", "stage_subs.py") + ["--only-new"],
               _t("pipeline", "rebuild_all.py") + ["--skip-stack",
                                                "--restack-new",
                                                # 2026-12-12: "--jobs 4" put four re-stacks in flight at once and
                                                # all three big ones died together of "paging file too small"
                                                # (NGC 752, M 35, M 46). Admit by measured peak RAM instead, as
                                                # the other re-stack stages already do.
                                                "--adaptive",
                                                # owner 2026-12-13: "Condition new images go to the review, you
                                                # confirm or deny them" -- each fresh render, finished for the album
                                                "--out", "shipping_review/review"]
               + [x for p in presets for x in ("--preset", p)],
               _t("tools", "render_inventory.py")],
              writes=True, timeout=36000, idle=3600, stop_on_fail=True,
              note=f"presets: {', '.join(presets)} — gated: only targets "
                   "with new data (by checksum) that covers their field are "
                   "stacked and conditioned; the rest are left alone"),

        # The deliberate override of the gate: re-render EVERY target from
        # its existing master. For a conditioning-recipe change only, never
        # for new data. Every render it makes is marked shippable.
        # Different from recondition in the one way that matters: this
        # RE-STACKS. Every stack drops clouded subs already
        # (pipelines.detect_and_reject_clouds runs before a frame is
        # converted), so the targets still carrying cloud are the ones
        # stacked before that existed — and re-conditioning them would
        # reuse the same clouded master. Which targets is read from
        # tools/cloud_sweep.py's verdict, never a hand-written list.
        # The sweep runs FIRST, every time. restack_cloudy reads its verdict
        # out of data/cloud_sweep.json and never refreshes it, so the button
        # was deciding from whatever sweep last happened to be written by
        # hand — on 2026-09-23 that file was three days old, covered 87 of
        # the 133 folders the stash now holds, and predated the fix that let
        # the gate judge IC 1287 at all. A stage whose input can be stale is
        # a stage that quietly does the wrong work.
        Stage("restack-cloud", "Re-stack what the cloud sweep says is mostly cloud",
              [_t("tools", "cloud_sweep.py") + ["--json", "data/cloud_sweep.json"],
               _t("tools", "restack_cloudy.py") + ["--run", "--jobs", "3"]],
              writes=True, timeout=86400, idle=5400,
              note="HOURS. Sweeps the stash, then re-stacks only targets the "
                   "sweep flags, skipping any whose master already holds "
                   "about the clean count. Writes siril/<id>/output only — "
                   "Ship still has to run"),

        # THE PLAN's full album run (owner 2026-11-28: "start, token efficiently, doing all the
        # renders for all photos in the album, I will choose what to include"). Re-stacks every
        # target (cloud-weighted, on the median reference, 2x incl. small subjects) and renders it
        # with the plan; every finished render is ALSO copied into the album review folder so the
        # owner picks. Nothing ships: Ship stays its own button (and its hold list). One target
        # at a time: a re-stack's scratch is up to ~8.7x its subs, two at once could fill the disk.
        # A target whose re-stack cannot fit renders from its existing master (rebuild_all).
        Stage("restack-all", "Re-stack and re-render every target (the plan)",
              # the deposit's subs staged first (2026-11-29: new targets and re-shot IC 434 / NGC 246
              # had subs in the stash but none in siril/<id>/subs, so the re-stack would have skipped them)
              [_t("tools", "stage_subs.py") + ["--only-new"],
               _t("pipeline", "rebuild_all.py") + ["--adaptive", "--render-anyway", "--smallest-first", "--skip-in-out",
                                                "--out", "shipping_review/review"]],
              writes=True, timeout=604800, idle=14400,
              note="DAYS. Needs pipelines.USE_PLAN. Writes siril/<id>/output and the review "
                   "folder only; Ship to album is still its own press"),

        # The owner's redo (2026-12-01: "I'm making you redo all the ones that are left in ...
        # 2026-11-30_full_rerender"): every target NOT confirmed re-rendered from its existing master with
        # today's recipe, each finished render copied into the review folder for the owner to pick from.
        # CONFIRMED photos are never touched (rebuild_all skips them). Nothing ships.
        Stage("redo-review", "Re-render every photo not CONFIRMED into the review folder",
              [_t("pipeline", "rebuild_all.py") + ["--skip-stack", "--jobs", "2",
                                                "--out", "shipping_review/review"],
               _t("tools", "render_inventory.py")],          # the review folder's inventory
              writes=True, timeout=172800, idle=7200,
              note="HOURS. From existing masters; CONFIRMED photos are left alone. Writes siril/<id>/output "
                   "and the review folder only; Ship to album is still its own press"),

        Stage("recondition", "Re-condition every target (recipe change only)",
              [_t("pipeline", "rebuild_all.py") + ["--skip-stack", "--restack-sky-stale",
                                                "--jobs", "4"],
               # registration (star-matched plate solve of every sub) for any master
               # that has none kept: crop and reference are counted from it. No images change.
               _t("tools", "record_registration.py")],
              writes=True, timeout=86400, idle=3600,
              note="NOT for new data (Condition does that, gated). Re-renders "
                   "all targets after a conditioning-recipe change. A target "
                   "without a current 2x master gets one stacked first "
                   "(pipeline/supersample.py), so the first run after 2x was "
                   "adopted takes most of a day"),

        # Clearing the telescope had no button, so it could only be typed.
        # deposit_ingest re-verifies both copies byte for byte and deletes
        # nothing on anything but a clean verdict.
        Stage("offload", "Clear the telescope — re-verify both copies, then wipe it",
              [_t("tools", "deposit_ingest.py") + ["--offload", "--progress"]],
              writes=True, timeout=7200, idle=1800,
              note="DESTRUCTIVE: deletes the files on the telescope, only "
                   "after both copies verify byte for byte. Never in Run All"),

        # Condition never shipped anything: rebuild_all writes into
        # siril/<id>/output/ and says so ("Nothing is shipped"), so a night
        # could be conditioned, built and published with every render still
        # the previous one. Shipping had no button, which left a command typed
        # in a shell as the only way to finish a night.
        #
        # ship_rebuilt REPLACES published renders in place, and ADDS one only
        # with --add-new, because which photographs an album contains is a
        # decision rather than a consequence of a render existing.
        #
        # --add-new is passed here as of 2026-09-21, when that decision was
        # made in general terms: "you can condition as many photos as you
        # would like. They must be Galaxy, Nebula/supernova/planetary, star
        # clusters/starfields, to earn a condition." The 21 targets authored
        # that night are exactly those, and nothing else can slip through —
        # a target only reaches this stage if it HAS a rebuilt render, and
        # only the gate makes those.
        #
        # Then the data layer, from the same list the `data` stage uses.
        Stage("ship", "Ship rebuilt renders into the album",
              # fix_pairs AFTER the data layer: it compares plate solves, and a
              # preview ship_rebuilt has just regenerated is only solved there.
              # Then the data layer again, for anything fix_pairs exported.
              [_t("pipeline", "ship_rebuilt.py") + ["--add-new"]] + data_steps()
              + [_t("tools", "fix_pairs.py")] + data_steps()
              + [_t("tools", "render_inventory.py")],      # the album's (and staging pile's) inventories
              writes=True, timeout=7200, idle=1800,
              note="ships the Confirm bin (the photos you confirmed, as rated) and empties it"),

        # Every showcase whose master is newer than it gets rebuilt, then
        # build_families again: a family's showcase is a COPY of its member's
        # and would otherwise keep the old rungs — FAM-M16-M17 held a 3 h
        # ladder beside a 4.7 h render on 2026-09-08 exactly that way.
        Stage("showcase", "Rebuild the showcases the new stacks outgrew",
              [_t("tools", "rebuild_showcases.py"),
               _t("tools", "build_families.py")],
              writes=True, timeout=36000, idle=3600,
              note="one target at a time; refuses a rung that will not fit "
                   "the disk rather than filling it"),

    ]}


def run_stage(st: Stage, run_id: str, dry: bool) -> dict:
    log_dir = LOG_ROOT / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{st.key}.log"

    result = {"stage": st.key, "title": st.title, "started": time.time(),
              "steps": [], "ok": True, "log": str(log.relative_to(ROOT))}
    write_status(run_id, st.key, result)

    print(f"\n=== {st.title} ===")
    if st.note:
        print(f"    ({st.note})")
    if dry:
        for cmd in st.steps:
            print(f"    would run: {' '.join(shlex.quote(str(c)) for c in cmd)}")
        result["ok"] = True
        result["dry_run"] = True
        return result

    with log.open("w", encoding="utf-8") as fh:
        fh.write(f"# {st.title}\n# run {run_id}  started "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for i, cmd in enumerate(st.steps, 1):
            # Everything goes through the watchdog, including the steps that
            # are themselves quick: a stage that cannot hang is worth more
            # than the milliseconds the wrapper costs.
            wrapped = (cmd if cmd[:2] == WATCH else
                       WATCH + ["--timeout", str(st.timeout),
                                "--idle", str(st.idle), "--"] + cmd)
            label = " ".join(str(c) for c in cmd[1:3])
            print(f"  [{i}/{len(st.steps)}] {label}", flush=True)
            fh.write(f"\n$ {' '.join(str(c) for c in wrapped)}\n")
            fh.flush()
            t0 = time.time()
            proc = subprocess.Popen(wrapped, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace",
                                    bufsize=1, cwd=str(ROOT))
            for line in proc.stdout:            # type: ignore[union-attr]
                if line.startswith("SUMMARY_JSON "):
                    # what the step delivered, for the System panel's row (the deposit's
                    # "what was added", owner 2026-11-29); kept out of the log's prose
                    try:
                        result["summary"] = json.loads(line[len("SUMMARY_JSON "):])
                    except ValueError:
                        pass
                    continue
                # Flush EVERY line. The stage log is what the drawer shows
                # while a step runs, and an unflushed file holds 8 KB back:
                # a 2026-09-10 deposit ran 20 minutes with its log stuck at
                # the header while the ingest printed progress the whole
                # time, so neither the drawer nor anyone reading the log
                # could tell a long verify from a hang.
                fh.write(line)
                fh.flush()
                sys.stdout.write("      " + line)
                sys.stdout.flush()
            rc = proc.wait()
            fh.flush()
            step = {"cmd": label, "rc": rc, "seconds": round(time.time() - t0, 1)}
            result["steps"].append(step)
            if rc != 0:
                result["ok"] = False
                if st.stop_on_fail:
                    # This stage's steps feed each other, so carrying on
                    # would run the next one against what the failed one did
                    # not produce.
                    print(f"      ! rc={rc} — STOPPING this stage; the "
                          f"remaining step(s) depend on it. "
                          f"Full output: {log.relative_to(ROOT)}")
                    fh.write(f"\n# FAILED rc={rc} — stage stopped\n")
                    write_status(run_id, st.key, result)
                    break
                # Recorded, NOT raised. One failure must not cost the night;
                # the log holds everything needed to work out why.
                print(f"      ! rc={rc} — recorded, continuing. "
                      f"Full output: {log.relative_to(ROOT)}")
                fh.write(f"\n# FAILED rc={rc}\n")
            write_status(run_id, st.key, result)

    result["finished"] = time.time()
    result["seconds"] = round(result["finished"] - result["started"], 1)
    write_status(run_id, st.key, result)
    return result


def write_status(run_id: str, key: str, result: dict) -> None:
    """One JSON the panel polls. Written atomically — a half-file read as a
    hung stage would be its own false alarm."""
    d = LOG_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True)
    p = d / "status.json"
    try:
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        cur = {}
    cur[key] = result
    cur["_updated"] = time.time()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    tmp.replace(p)


def prune_from(run_id: str, requested: list[str], table: dict) -> None:
    """Drop status for the requested stages and everything after them."""
    p = LOG_ROOT / run_id / "status.json"
    if not p.exists():
        return
    try:
        cur = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return
    order = list(table)
    idx = [order.index(s) for s in requested if s in order]
    if not idx:
        return
    stale = set(order[min(idx):])
    kept = {k: v for k, v in cur.items() if k not in stale}
    if len(kept) == len(cur):
        return
    kept["_updated"] = time.time()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept, indent=1), encoding="utf-8")
    tmp.replace(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", action="append", default=[],
                    help="stage key; repeatable, run in the order given")
    ap.add_argument("--since", default=None,
                    help="first date of the drop, for the stages that need it")
    ap.add_argument("--run", default=None,
                    help="run id (default: today). Names the log directory")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--source", default=None,
                    help="for the ingest stage: the telescope folder, when "
                         "the panel's chooser picked one. Omit to auto-detect.")
    ap.add_argument("--target", action="append", default=None,
                    help="for the restack-targets stage: a photo's id (repeatable)")
    ap.add_argument("--preset", action="append", default=None,
                    choices=ALL_PRESETS,
                    help="for the condition stage: which classes to run. "
                         "Repeatable; default all three.")
    ap.add_argument("--pipeline", default=None,
                    help="for the condition stage: the pipeline (data/user_pipelines.json key) every class it reaches "
                         "runs with, instead of the one ticked 'use it for' in Pipelines (owner 2026-12-10)")
    ap.add_argument("--status", action="store_true",
                    help="print the latest run's status")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.pipeline:
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        if a.pipeline not in allp:
            print(f"unknown pipeline {a.pipeline!r}; known: {', '.join(allp)}")
            return 2
        os.environ["ASIP_PIPELINE"] = a.pipeline       # inherited by every stage's processes; read by chosen_recipe
        print(f"pipeline for this run: {a.pipeline}", flush=True)

    table = stages(a)

    if a.list:
        print(f"{'stage':14s} {'writes':7s} {'title'}")
        print("-" * 78)
        for st in table.values():
            print(f"{st.key:14s} {'YES' if st.writes else 'no':7s} {st.title}")
            if st.note:
                print(f"{'':22s}{st.note}")
        return 0

    if a.status:
        runs = sorted(LOG_ROOT.glob("*/status.json"))
        if not runs:
            print("no runs recorded yet")
            return 0
        latest = runs[-1]
        print(f"run {latest.parent.name}")
        for k, v in json.loads(latest.read_text(encoding="utf-8")).items():
            if k.startswith("_"):
                continue
            mark = "ok " if v.get("ok") else "FAIL"
            print(f"  [{mark}] {k:14s} {v.get('seconds', '?')}s  "
                  f"-> {v.get('log', '')}")
        return 0

    if not a.stage:
        ap.error("give --stage (repeatable), or --list")
    unknown = [s for s in a.stage if s not in table]
    if unknown:
        ap.error(f"unknown stage(s): {', '.join(unknown)}. "
                 f"Known: {', '.join(table)}")

    run_id = a.run or observing_night()
    print(f"deposit run {run_id} — logs under "
          f"{(LOG_ROOT / run_id).relative_to(ROOT)}")

    # A run id defaults to today's date, and write_status merges, so a second
    # run on the same day would otherwise inherit every green row from the
    # first. That is worst exactly when it matters most: deposit tonight's
    # drop and the panel still shows this morning's Categorize and Publish
    # ticks, claiming work that never touched this data.
    #
    # Pruning by pipeline order is the honest rule, because it is also true:
    # re-running a stage invalidates everything downstream of it. Re-ingesting
    # means the old categorize result no longer describes what is on disk.
    # Stages BEFORE the earliest one in this invocation keep their marks, so
    # pressing the five workflow buttons in order still reads as progress.
    prune_from(run_id, a.stage, table)

    results = [run_stage(table[k], run_id, a.dry_run) for k in a.stage]

    print("\n" + "=" * 60)
    bad = [r for r in results if not r["ok"]]
    for r in results:
        print(f"  [{'ok ' if r['ok'] else 'FAIL'}] {r['stage']:14s} "
              f"{r.get('seconds', 0)}s")
    if bad:
        print(f"\n{len(bad)} stage(s) had a failing step. The run continued "
              f"deliberately; read the logs:")
        for r in bad:
            print(f"    {r['log']}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
