#!/usr/bin/env python3
"""Render a target with THE PLAN (pipelines.PLAN_ARGS) into experiments/, beside the shipped render.

    python tools/render_plan.py m33 [m31 ...] [--compare NAME=path.jpg]

Exactly as production would render it (pipelines.condition's protected chain): the same 1x
master through DBE (pipelines.graxpert_bgext), the pipeline's own 2x path when the target has a
current 2x master (supersample.current), the class preset + the target's PER_TARGET_ARGS, and
then PLAN_ARGS[class] appended. A plan flag the target already sets in PER_TARGET_ARGS keeps the
target's own value (that plan flag is dropped for it), except the end disk lift, which the plan
retires (--end-lift-off). Every file is written under experiments/plan_renders/<id>/; production
outputs (siril/<id>/output, work_prot, the album) are never touched. Heavy steps go through
tools/gpu_lock.py.

Writes shipping_review/2026-11-27_plan_<id>/:
  <obj>__1_now.jpg            the shipped render
  <obj>__2_plan.jpg           the plan render
  <obj> (<spot>, 1-1)__N.jpg  400x400 px at 1:1 of the subject core, the subject's edge, deep sky
  _measures.txt               the plan flags used, and the no-degradation table
                              (experiments/candidates_2026-11-27/plan_measures.py)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "pipeline" / "presets"))
sys.path.insert(0, str(ROOT / "experiments" / "candidates_2026-11-27"))
import pipelines as P  # noqa: E402
import plan_measures as PM  # noqa: E402
import zone_lift as Z  # noqa: E402

DATE = "2026-11-27"
S = 400


def groups(args: list[str]) -> list[list[str]]:
    out: list[list[str]] = []
    for x in args:
        if x.startswith("--") and not _is_num(x):
            out.append([x])
        elif out:
            out[-1].append(x)
    return out


def _is_num(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def plan_args_for(tid: str) -> tuple[list[str], list[str], list[str]]:
    """(production args, plan args appended, plan flags dropped because the target sets them)."""
    t = P.TARGETS[tid]
    per = list(P.PER_TARGET_ARGS.get(tid) or [])
    own = {g[0] for g in groups(per)}
    plan, dropped = [], []
    for g in groups(list(P.PLAN_ARGS.get(t.preset, []))):
        if g[0] in own and g[0] != "--end-lift-off":
            dropped.append(g[0])
            continue
        plan += g
    return list(P.PROTECTED_PRESET_ARGS[t.preset]) + per, plan, dropped


def lock(what: str, cmd: list[str], log: Path) -> int:
    r = subprocess.run([PY, str(ROOT / "tools" / "gpu_lock.py"), "run", "--what", what, "--"] + cmd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=14400)
    log.write_text(r.stdout + r.stderr, encoding="utf-8")
    return r.returncode


def spots(tid: str, A: np.ndarray) -> dict[str, tuple[int, int]]:
    h, w = A.shape[:2]
    L = cv2.GaussianBlur(A.mean(axis=2), (0, 0), 16)
    r, _a, _w = Z.r_map(tid, A.shape[:2])
    hp = A.mean(axis=2) - cv2.GaussianBlur(A.mean(axis=2), (0, 0), 4)
    if r is not None:
        rr = r[::-1]
        cy, cx = np.unravel_index(int(np.argmin(rr)), rr.shape)
        gy, gx = np.gradient(L)
        g = np.hypot(gy, gx)
        g[(rr < 0.85) | (rr > 1.15)] = 0
        ey, ex = np.unravel_index(int(np.argmax(g)), g.shape)
        far = rr > 2.0
    else:
        cy, cx = np.unravel_index(int(np.argmax(L)), L.shape)
        ey, ex = cy, min(w - 1, cx + w // 6)
        far = L <= np.percentile(L, 40)
    best, bs = None, None
    for y in range(S // 2 + 20, h - S // 2 - 20, S // 2):
        for x in range(S // 2 + 20, w - S // 2 - 20, S // 2):
            if not far[y, x]:
                continue
            n = float((hp[y - S // 2:y + S // 2, x - S // 2:x + S // 2] > 0.05).sum())
            if bs is None or n < bs:
                best, bs = (y, x), n
    return {"subject core": (cy, cx), "subject edge": (ey, ex), "deep sky": best or (S // 2 + 20, S // 2 + 20)}


def black_match(new: Path, ref: Path) -> str:
    """Plan v2 (owner 2026-11-28: the plan's sky was a little brighter, faint stars vanished): one
    global offset so the final's sky level (darkest 40% at 40 px) is not above the shipped render's."""
    rd = lambda p: cv2.imdecode(np.fromfile(str(p), np.uint8), 1).astype(np.float32) / 255
    A, B = rd(ref), rd(new)
    lvl = lambda im: float(np.median((b := cv2.GaussianBlur(im.mean(axis=2), (0, 0), 40))[b <= np.percentile(b, 40)]))
    d = lvl(B) - lvl(A)
    if d <= 0:
        return f"sky level {255 * lvl(B):.2f} <= today's {255 * lvl(A):.2f}: no change"
    out = np.clip(B - d, 0, 1)
    cv2.imencode(".jpg", (out * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(new))
    return f"sky level {255 * lvl(B):.2f} -> {255 * (lvl(B) - d):.2f} (= today's), one global offset -{255 * d:.2f}"


V2 = False          # --v2: shipping_review/2026-11-28_plan2_<id>, __3_plan2 beside v1's __2_plan
V3 = False          # --v3: shipping_review/2026-11-28_plan3_<id>, __3_plan3 beside v2's __2_plan2


def one(tid: str, compare: dict[str, Path], measure_only: bool = False) -> str:
    t = P.TARGETS[tid]
    W = ROOT / "experiments" / "plan_renders" / (tid + ("_" + os.environ["PLAN_TAG"] if os.environ.get("PLAN_TAG") else ""))
    if not measure_only:
        shutil.rmtree(W, ignore_errors=True)
        W.mkdir(parents=True)
    base, plan, dropped = plan_args_for(tid)
    plan = plan + os.environ.get("PLAN_EXTRA", "").split()      # tuning only: appended, last wins
    m1 = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    m2 = ROOT / "siril" / tid / "output" / f"{tid}_master_2x.fits"
    import supersample
    two = m2.exists() and supersample.current(t)
    if os.environ.get("PLAN_FAST"):
        # a quick preview (owner 2026-11-29: "render preview images super fast skipping some long steps"):
        # 1x only from the current master -- no 2x pass (the 2x path is 2/3 of a render); every step the
        # owner judges still runs. The full re-render does the 2x.
        two = False
    bg1, bg2 = W / f"{tid}full_bgext.fits", W / f"{tid}full_bgext_2x.fits"
    code = (f"import sys; sys.path.insert(0, r'{ROOT / 'pipeline'}'); import pipelines as P; from pathlib import Path; "
            f"P.graxpert_bgext(Path(r'{m1}'), Path(r'{bg1}'), method=P.PLAN_BGEXT if {V3} else '')"
            + (f"; P.graxpert_bgext(Path(r'{m2}'), Path(r'{bg2}'), method=P.PLAN_BGEXT if {V3} else '')" if two else ""))
    if not measure_only:
        lock(f"plan {tid}: DBE", [PY, "-c", code], W / "dbe.log")
    cmd = [PY, str(ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"), "--label", f"{tid}full",
           "--work", str(W / "work"), "--out", str(W / "out"), f"--ra={t.ra}", f"--dec={t.dec}",
           "--input-fits", str(bg1), *base, *plan, "--no-stage-previews"] + (["--supersample", str(bg2)] if two else [])
    rc = 0 if measure_only else lock(f"plan {tid}: render ({'2x' if two else '1x'})", cmd, W / "render.log")
    new = W / "out" / f"{tid}full_protected.jpg"
    now = ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
    F = ROOT / "shipping_review" / (f"2026-11-28_plan3_{tid}" if V3 else f"2026-11-28_plan2_{tid}" if V2
                                    else f"{DATE}_plan_{tid}")
    if os.environ.get("PLAN_REVIEW_DIR"):                       # a review folder of its own (2026-11-29 album fixes)
        F = Path(os.environ["PLAN_REVIEW_DIR"]) / f"{t.obj_name}"
    if os.environ.get("PLAN_TAG"):                              # tuning only: a scratch folder
        F = ROOT / "experiments" / "plan2_tuning" / f"{tid}_{os.environ['PLAN_TAG']}"
    tag_new = "3_plan3" if V3 else "3_plan2" if V2 else "2_plan"
    bm = black_match(new, ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg") if (V2 or V3) and new.exists() else ""
    F.mkdir(parents=True, exist_ok=True)
    name = t.obj_name
    if not new.exists():
        (F / "_measures.txt").write_text(f"plan render failed (rc {rc}); see {W / 'render.log'}\n", encoding="utf-8")
        return f"{name}: plan render FAILED (see {W / 'render.log'})"
    shutil.copy2(now, F / f"{name}__1_now.jpg")
    v1 = ROOT / "shipping_review" / f"{DATE}_plan_{tid}" / f"{name}__2_plan.jpg"
    if V2 and v1.exists():
        shutil.copy2(v1, F / f"{name}__2_plan.jpg")
        compare = {"plan v1": v1, **compare}
    v2img = ROOT / "shipping_review" / f"2026-11-28_plan2_{tid}" / f"{name}__3_plan2.jpg"
    if V3 and v2img.exists():
        shutil.copy2(v2img, F / f"{name}__2_plan2.jpg")
        compare = {"plan v2": v2img, **compare}
    shutil.copy2(new, F / f"{name}__{tag_new}.jpg")
    rd = lambda p: cv2.imdecode(np.fromfile(str(p), np.uint8), 1).astype(np.float32) / 255
    A, B = rd(now), rd(new)
    imgs = {"today (shipped)": A}
    for k, p in compare.items():
        if not Path(p).exists():
            continue
        im = rd(p)
        if im.shape == A.shape:
            imgs[k] = im
    imgs["plan3" if V3 else "plan2" if V2 else "plan"] = B
    h, w = A.shape[:2]
    for spot, (y, x) in spots(tid, A).items():
        y0, x0 = min(max(y - S // 2, 0), h - S), min(max(x - S // 2, 0), w - S)
        for tag, img in (("1_now", A), (tag_new, B)):
            crop = (np.clip(img[y0:y0 + S, x0:x0 + S], 0, 1) * 255 + 0.5).astype(np.uint8)
            cv2.imencode(".png", crop)[1].tofile(str(F / f"{name} ({spot}, 1-1)__{tag}.png"))
    log = (W / "render.log").read_text(encoding="utf-8", errors="replace")
    notes = [ln.strip() for ln in log.splitlines() if any(k in ln for k in (
        "neutral sky zone", "pre-stretch colour", "pre-saturation", "one-step balance", "zone lift",
        "star colour (star layer", "star cores:", "star layer:", "end-of-pipeline disk lift", "background: ",
        "star dynamic range", "core shoulder"))]
    head = [f"{name} with THE PLAN (pipelines.PLAN_ARGS['{t.preset}']), rendered as production would "
            f"({'2x' if two else '1x'} path, DBE, its own settings), beside the shipped render.",
            "__1_now = the shipped render; __2_plan = the plan. '(subject core / subject edge / deep sky, 1-1)' =",
            "400x400 px at 1:1, PNG (lossless), same spot in both.", "",
            "PLAN FLAGS APPENDED: " + " ".join(plan)]
    if dropped:
        head.append("kept the target's own value for: " + ", ".join(dropped))
    head += ["", "WHAT EACH STEP DID (render log):"] + [f"  {n}" for n in notes[:40]]
    if bm:
        head += ["", "SKY BLACK-LEVEL MATCH: " + bm]
    if V2 or V3:
        bs = PM.boundary_steps(tid, A, B)
        head += ["", "BOUNDARY CHECK (plan2 minus now; change across 64 px, p99 / max; a ring or wall shows as a max far "
                 "above its p99):"] + [f"  {k:12s} {v[0]:7.3f} / {v[1]:7.3f}" for k, v in bs.items()]
    head += ["", "NO-DEGRADATION TABLE (0-255 levels; zone = inside the catalogue size; stars out):"]
    head += PM.table(tid, imgs, out_json=F / "_measures.json")
    (F / "_measures.txt").write_text("\n".join(head) + "\n", encoding="utf-8")
    for f in list((W / "work").rglob("*.fit*")) + [bg1, bg2]:
        f.unlink(missing_ok=True)
    # close-ups for flipping (owner 2026-11-27): stars, deep sky, subject core and edge, 1:1 and 2x, PNG
    if not os.environ.get("PLAN_FAST"):
        subprocess.run([PY, str(ROOT / "tools" / "make_closeups.py"), str(F)], capture_output=True, timeout=1800)
    return f"{name}: {F}"


def main() -> int:
    ids, compare = [], {}
    args = sys.argv[1:]
    mo = "--measure-only" in args
    global V2, V3
    V2 = "--v2" in args
    V3 = "--v3" in args
    args = [x for x in args if x not in ("--measure-only", "--v2", "--v3")]
    i = 0
    while i < len(args):
        if args[i] == "--compare" and i + 1 < len(args):
            k, v = args[i + 1].split("=", 1)
            compare[k] = Path(v)
            i += 2
        else:
            ids.append(args[i])
            i += 1
    for tid in ids:
        try:
            print(one(tid, compare, measure_only=mo), flush=True)
        except Exception as e:                       # noqa: BLE001
            print(f"{tid}: FAILED ({type(e).__name__}: {e})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
