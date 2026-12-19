#!/usr/bin/env python3
"""Which conditioned renders no longer reflect the data on disk.

    python tools/stale_renders.py            # the report
    python tools/stale_renders.py --json     # machine-readable, for the panel

WHY THIS EXISTS
---------------
`rebuild_all.py --skip-stack` — the Condition button — re-conditions each
target from the master it already has. Nothing in the deposit flow notices
that a night has arrived which that master was never built from, so a
target can be deposited, verified, categorised and published while its
photograph silently still shows the older, thinner stack.

TWO DIFFERENT FAULTS, AND ONLY ONE OF THEM IS EXACT
---------------------------------------------------
**stale** — the stash holds subs CAPTURED AFTER the master was built. A
frame that did not exist when the master was stacked cannot be in it, so
this is exact: no threshold, no false positives, nothing to tune. Siril
writes the build time into the master's `DATE` card and every sub carries
`DATE-OBS`, so the comparison is already available.

**under-stacked** — the master used far fewer frames than the stash holds,
with every sub predating the build. That means it was stacked from a
partial staging and never revisited. Measured 2026-09-08: `sadr` used 33 of
100, `m10` 26 of 90, `m24` 59 of 101.

This second one CANNOT be exact, and the reason is worth stating: Siril
rejects frames on `-filter-round=3k -filter-wfwhm=3k`, so a perfectly
current master legitimately stacks fewer subs than exist. NGC 6605 rejects
19% of its 857 and is up to date. A count comparison alone cannot tell that
apart from `sadr`'s 67%, so this reports a RATIO and leaves the judgement to
a human rather than pretending to a certainty it does not have.

WHAT WAS TRIED AND DOES NOT WORK
--------------------------------
Comparing the master's mtime against each sub's mtime: `robocopy /COPY:DAT`
preserves capture timestamps, so every stash sub always looks older than any
freshly built master. It reports nothing, ever.

Comparing staged subs against the stash: subs are deleted after stacking to
reclaim ~9.5 GB per target, so 34 of 45 targets have none staged and the
comparison says everything is stale.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

# How far past its own STACKCNT a master may sit before it is worth a look.
# Siril's quality filter alone reached 19% on NGC 6605's 857 subs, measured,
# so the bar is set well above that: this is a prompt to check, not a verdict.
REJECTION_ALLOWANCE = 1.40


def _parse(s):
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", ""))
    except Exception:
        return None


def scan() -> list[dict]:
    from astropy.io import fits
    import pipelines as P

    out = []
    items = sorted(P.TARGETS.items())

    def done(rec: dict, k: int) -> None:
        """One line per photo with what was checked and the verdict (owner 2026-11-29: "It should
        probably print per image and show exactly what it has validated"); the [k/N] also drives the
        System panel's bar."""
        out.append(rec)
        name = P.TARGETS[rec["target"]].obj_name
        if "stacked" in rec:
            what = (f"master {rec['stacked']} subs ({rec.get('master_min', 0):g} min) built "
                    f"{(rec.get('built') or '?')[:10]}; archive {rec.get('available', 0)} available")
        else:
            what = "no master"
        verdict = "; ".join(rec["reasons"]) if rec["reasons"] else "up to date"
        if rec.get("ownedBy"):
            verdict += f" (its folder belongs to {rec['ownedBy']})"
        print(f"[{k}/{len(items)}] {name}: {what} -> {verdict}", flush=True)

    for k, (tid, t) in enumerate(items, 1):
        master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        # The same folders stage_subs will stage, or this disagrees with the
        # thing it drives. A Target may claim extra stash folders holding
        # more of its own field (the Eagle-and-Omega field arrives as both
        # "NGC 6605_sub" and "M 17_sub"), and a claimed folder belongs to its
        # OWNER: without this, "new data" was reported against m17, which
        # yields those subs, while ngc6605 — the target that actually
        # restacks them — looked up to date and would not have been rebuilt.
        folders = [t.usb_folder] + list(getattr(t, "also_folders", ()) or ())
        owner = next((o for o, ot in P.TARGETS.items()
                      if o != tid
                      and t.usb_folder in tuple(getattr(ot, "also_folders", ()) or ())),
                     None)
        if owner:
            folders.remove(t.usb_folder)
        rec = {"target": tid, "reasons": [], "ownedBy": owner}
        if not master.exists():
            rec["reasons"].append("no master")
            done(rec, k)
            continue
        h = fits.getheader(str(master))
        built = _parse(h.get("DATE"))
        used = int(h.get("STACKCNT") or 0)
        live = float(h.get("LIVETIME") or 0.0)
        rec.update(built=built.isoformat() if built else None,
                   stacked=used, master_min=round(live / 60, 1))
        subs = []
        if getattr(t, "field_radius_deg", 0):
            # Only the subs stage_subs would actually stage. This target
            # claims a MOSAIC folder and stacks just the subs covering its
            # pinned frame; counting the whole folder reported ngc6604 as
            # 219 new subs against a master that can only ever hold ~25 of
            # them, and Condition would have restacked it every night.
            sys.path.insert(0, str(ROOT / "tools"))
            from stage_subs import plan
            subs = sorted(f for f, _n, _e in plan(tid, t)["chosen"])
        else:
            for f in folders:
                d = ROOT / "seestar_stash" / f
                if d.is_dir():
                    subs += sorted(d.glob("*.fit*"))
        rec["available"] = len(subs)
        if not subs:
            done(rec, k)
            continue

        # NEW DATA is the Condition gate's verdict, not a test of its own:
        # this button and the Condition button must agree on what is new, or
        # one reports work the other will not do. See new_data_gate.
        sys.path.insert(0, str(ROOT / "tools"))
        from new_data_gate import verdict
        v = verdict(tid, t)
        rec["newer_than_master"] = v.get("new", 0) if v.get("pass") else 0
        rec["extra_min"] = v.get("new_min", 0.0) if v.get("pass") else 0.0
        rec["basis"] = v.get("basis")
        if v.get("held"):
            # the owner's hold (data/gate_holds.json): reported, deferrable, not urgent
            rec["held"] = v.get("why")
            rec["reasons"].append(v.get("why"))
        if v.get("pass"):
            rec["reasons"].append(
                f"{v['new']} sub(s) its master was not built from "
                f"(+{v['new_min']:.1f} min; {v['basis']})")

        if used and len(subs) > used * REJECTION_ALLOWANCE:
            rec["reasons"].append(
                f"stacked {used} of {len(subs)} available "
                f"({100*used/len(subs):.0f}%) — likely a partial staging")
        done(rec, k)
    return out


def targets_needing_restack() -> set[str]:
    """Targets whose STAGED subs were added after their master was built.

    `siril/<id>/subs` gains files only when stage_subs copies some in, so the
    directory's own mtime is the moment the stackable set last changed. A
    master built before that cannot contain what was added, whatever its
    header says. The filesystem already records this, which is the point:

      * it survives a no-op staging run, where a bookkeeping file written
        each time gets overwritten with nothing and the fact is lost;
      * it cannot be defeated by rebuilding the master, the way the
        stash-vs-master timestamp test can — that test compares against
        CAPTURE times, so a master rebuilt after a deposit becomes newer
        than frames it does not contain and the target reads current
        forever. ngc6605 did exactly that: 1,374 subs staged, 697 in the
        master, and the capture-time test said nothing was wrong.

    Deliberately not a count comparison. Siril rejects frames on quality, so
    "stacked fewer than staged" is normal; "staged changed after the build"
    is not.
    """
    from astropy.io import fits
    import pipelines as P
    out = set()
    for tid in P.TARGETS:
        subs = ROOT / "siril" / tid / "subs"
        master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        if not subs.is_dir() or not any(subs.glob("*.fit*")):
            continue
        if not master.exists():
            out.add(tid)
            continue
        try:
            built = _parse(fits.getheader(str(master)).get("DATE"))
        except Exception:
            continue
        if built is None:
            continue
        changed = dt.datetime.utcfromtimestamp(subs.stat().st_mtime)
        if changed <= built:
            continue
        # ...and the change has to be worth hours of stacking. The mtime says
        # the set changed, not that it changed materially: m8 was given ONE
        # sub, and restacking its 1,886 frames to fold in 20 seconds of
        # exposure is not a fix, it is a night spent. 37 of 45 targets trip
        # the mtime alone; requiring the staged set to exceed what the master
        # actually stacked, by more than Siril's own quality rejection can
        # explain, leaves the ones whose depth genuinely moved.
        used = int(fits.getheader(str(master)).get("STACKCNT") or 0)
        staged = len(list(subs.glob("*.fit*")))
        if used and staged > used * REJECTION_ALLOWANCE:
            out.add(tid)
    return out


def targets_with_new_data() -> set[str]:
    """Targets whose stash holds subs captured AFTER their master was built.

    The exact half of the report, as a set, for callers that need to act on
    it rather than print it. This is what makes the Condition button able to
    pick up a night: `rebuild_all.py --restack-new` re-stacks exactly these
    and re-conditions everything else, so new subs reach a render instead of
    sitting in the stash behind an untouched master.
    """
    return {r["target"] for r in scan() if r.get("newer_than_master")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    rows = scan()
    flagged = [r for r in rows if r["reasons"]]
    if a.json:
        print(json.dumps({"generated": dt.datetime.now().isoformat(),
                          "rejectionAllowance": REJECTION_ALLOWANCE,
                          "targets": flagged}, indent=1))
        return 0

    exact = [r for r in flagged if r.get("newer_than_master")]
    print(f"{len(rows)} target(s) checked\n")
    print("NEW DATA the master was never built from (exact):")
    if exact:
        for r in sorted(exact, key=lambda r: -r["extra_min"]):
            print(f"  {r['target']:12s} +{r['extra_min']:6.1f} min  "
                  f"{r['newer_than_master']} sub(s)")
    else:
        print("  none — every master postdates every sub it could hold")

    held = [r for r in flagged if r.get("held")]
    if held:
        print("\nHeld by the owner (data/gate_holds.json) — new data waits, no re-stack:")
        for r in held:
            print(f"  {r['target']:12s} {r['held']}")
    others = [r for r in flagged if not r.get("newer_than_master") and not r.get("held")]
    if others:
        print("\nWorth a look — stacked far fewer than the stash holds")
        print(f"(threshold {REJECTION_ALLOWANCE:.2f}x; the quality filter alone "
              f"reaches 1.23x, so these are not proof):")
        for r in sorted(others, key=lambda r: r.get("stacked", 0) / max(1, r.get("available", 1))):
            if r.get("available"):
                print(f"  {r['target']:12s} {r.get('stacked',0):5d} of "
                      f"{r['available']:5d}  ({100*r.get('stacked',0)/r['available']:3.0f}%)")
            else:
                print(f"  {r['target']:12s} {', '.join(r['reasons'])}")
    # NON-ZERO when there is anything outstanding, because the panel reads
    # exactly this: `if rc != 0: result["ok"] = False`. A report that lists
    # four under-stacked targets and then exits 0 shows a GREEN row, and a
    # green row is how m10 stayed at 26 of 90 subs without anyone noticing.
    #
    # The runner records a failure and carries on ("One failure must not cost
    # the night"), so a red row here does NOT block Run All. That is what
    # makes it safe to stay red across nights while a deferred re-stack
    # waits: it keeps nagging without ever holding up a deposit.
    #
    # Two codes because the findings carry different urgency, even though the
    # panel treats both as not-ok:
    #   2 = new data exists that no master contains. Act BEFORE publishing,
    #       or the site ships a photograph that is not the best one held.
    #   1 = a master looks under-stacked. Outstanding work, not urgent, and
    #       explicitly deferrable — it has already shipped as it is.
    print(f"\n{len(exact)} stale, {len(held)} held, {len(others)} worth a look")
    if exact:
        print("EXIT 2 — new data is in no master; re-stack before publishing")
        return 2
    if others or held:
        print("EXIT 1 — outstanding (held or under-stacked) targets, deferrable")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
