#!/usr/bin/env python3
"""
stages.py — M1 stage decomposition of the run_preset.sh pipeline.

The old run_preset.sh was a monolithic bash script. This module decomposes
it into six individually-invokable Python functions with explicit output
artifacts, so:
  • Each stage can be skipped if its outputs already exist ("resume")
  • Gates can run BETWEEN stages (not just at the end)
  • Failed stages can be re-run without re-running everything else

Stage list:
    link     symlink raw subs → sub_001.fit, sub_002.fit, ...
    stack    siril convert + register + stack + crop + save master
    bge      GraXpert AI background extraction
    denoise  GraXpert AI denoise (strength varies by preset)
    render   siril PCC + stretch + chroma + satu + save preview
    finish   Python post-process (cluster_finish.py or nebula_finish.py)
             + iterN snapshot copies

Each stage function takes a Context and returns a StageResult with
metadata (inputs, outputs, duration, exit code, log tail).

Public API:
    STAGES          — ordered list of stage_ids
    Context         — dataclass with all paths + preset config
    StageResult     — return type of each stage function
    STAGE_FUNCS     — dict mapping stage_id → callable
    STAGE_OUTPUTS   — dict mapping stage_id → list of expected output paths
    STAGE_GATES     — dict mapping stage_id → gate name (or None)
    is_stage_complete(stage_id, ctx)
    run_stage(stage_id, ctx)
    run_pipeline(ctx, resume_from, stop_after, gates)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


# ── Config ─────────────────────────────────────────────────────────────────

STAGES = ["ingest", "link", "stack", "bge", "denoise", "render", "finish"]

# GraXpert denoise strength per preset. Overridable via Context.overrides.
DENOISE_STRENGTH_BY_PRESET = {
    "cluster": 0.10,  # iter 39A: less denoise = fewer puddles
    "nebula":  0.50,
    "galaxy":  0.30,
}


# ── Types ──────────────────────────────────────────────────────────────────

@dataclass
class Context:
    """All state for one pipeline run."""
    preset:      str
    label:       str
    subs_dir:    Path
    ra:          str
    dec:         str
    work_dir:    Path
    out_dir:     Path
    presets_dir: Path
    log_path:    Path
    overrides:   dict = field(default_factory=dict)  # per-stage overrides
    # M3: mode detection results — populated by stage_ingest
    mode:        str = "stack"      # stack | single_fit | single_tif | single_jpg
    skip_stages: list = field(default_factory=list)   # stages to skip (from mode hint)
    pre_processed: bool = False

    def __post_init__(self):
        for p in (self.work_dir, self.out_dir):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class StageResult:
    stage_id:    str
    started_at:  float
    duration_s:  float
    exit_code:   int
    inputs:      list[str]
    outputs:     list[str]
    log_tail:    str
    skipped:     bool = False


# ── Stage functions ────────────────────────────────────────────────────────

def _run(cmd: list, log_path: Path, cwd: Optional[Path] = None) -> int:
    """Run a subprocess, append output to log_path. Returns exit code."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n# {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                              cwd=str(cwd) if cwd else None)
    return proc.returncode


def _log_tail(log_path: Path, n_lines: int = 20) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[-n_lines:])


def stage_ingest(ctx: Context) -> StageResult:
    """M3: classify input as stack / single-image, set mode + skip_stages
    on the Context, and (for single-image mode) copy the input to a
    canonical location where downstream stages expect it.

    Emits a mode.json alongside for downstream visibility.
    """
    t0 = time.time()
    from image_inspect import detect_mode, pre_processed_probe
    detection = detect_mode(ctx.subs_dir)
    ctx.mode = detection["mode"]
    ctx.skip_stages = detection.get("pipeline_hint", {}).get("skip_stages", [])

    # For single-image modes, also probe pre-processing so PCC/BGE can be softened
    outputs = []
    if ctx.mode == "single_jpg":
        # Load and probe
        from image_inspect import load_rgb
        try:
            rgb = load_rgb(detection["input_path"])
            probe = pre_processed_probe(rgb)
            ctx.pre_processed = bool(probe["is_pre_processed"])
        except Exception:
            probe = {"error": "could not load"}
        # Copy the single image to out_dir/<label>_preview.jpg so downstream
        # stages (finish) can process it in place.
        import shutil
        src = Path(detection["input_path"])
        dst = ctx.out_dir / f"{ctx.label}_preview.jpg"
        if src != dst:
            shutil.copy2(src, dst)
        outputs.append(str(dst))
    elif ctx.mode == "single_fit":
        # Copy the single FIT to work_dir/<label>_denoised.fits so render can pick it up
        # (single fits skips stack + bge + denoise per the mode hint)
        import shutil
        src = Path(detection["input_path"])
        dst = ctx.work_dir / f"{ctx.label}_denoised.fits"
        if src != dst:
            shutil.copy2(src, dst)
        outputs.append(str(dst))

    # Write mode.json for humans and downstream tools
    mode_path = ctx.work_dir / "mode.json"
    mode_path.write_text(json.dumps({
        **detection,
        "mode":          ctx.mode,
        "skip_stages":   ctx.skip_stages,
        "pre_processed": ctx.pre_processed,
    }, indent=2), encoding="utf-8")
    outputs.append(str(mode_path))

    dur = time.time() - t0
    return StageResult("ingest", t0, dur, 0,
                        [str(ctx.subs_dir)], outputs,
                        f"mode={ctx.mode} skip={ctx.skip_stages}")


def stage_link(ctx: Context) -> StageResult:
    """Symlink raw subs into sequential sub_001.fit, sub_002.fit, ..."""
    t0 = time.time()
    # Skip if subs_dir is a file (M3 single-image mode) — should have been
    # caught by ctx.skip_stages, but guard defensively.
    if not ctx.subs_dir.is_dir():
        return StageResult("link", t0, 0, 0, [str(ctx.subs_dir)], [],
                            "(single-image mode — no subs to link)", skipped=True)
    # Clear existing links
    for f in ctx.work_dir.glob("sub_*.fit"):
        f.unlink()
    subs = sorted(ctx.subs_dir.glob("*.fit"))
    if not subs:
        return StageResult("link", t0, 0, 2, [str(ctx.subs_dir)], [],
                            f"no *.fit files in {ctx.subs_dir}")
    outputs = []
    for i, sub in enumerate(subs, start=1):
        target = ctx.work_dir / f"sub_{i:03d}.fit"
        target.symlink_to(sub.resolve())  # absolute path — siril cd's into work_dir
        outputs.append(str(target))
    dur = time.time() - t0
    return StageResult("link", t0, dur, 0, [str(ctx.subs_dir)], outputs,
                        f"linked {len(subs)} subs")


def stage_stack(ctx: Context) -> StageResult:
    """Siril convert + register + stack + crop + save master."""
    t0 = time.time()
    # Loosen findstar so short exposures with faint stars still register:
    # -sigma=0.7 catches ~2-3x more candidates than the 1.0 default;
    # -relax=on lets siril fall back to fewer star matches when needed.
    ssf = f"""requires 1.4.0
setext fit
cd "{ctx.work_dir}"
convert light -debayer
setfindstar -sigma=0.7 -radius=10 -roundness=0.60 -relax=on
register light
stack r_light rej w 3 3 -norm=addscale -output_norm -out={ctx.label}_master
load {ctx.label}_master
mirrorx
crop 100 100 1960 3640
savetif {ctx.label}_for_graxpert
save ../output/{ctx.label}_master
close
"""
    ssf_path = ctx.work_dir / f"{ctx.label}_stack.ssf"
    ssf_path.write_text(ssf, encoding="utf-8")
    rc = _run(["siril-cli", "-d", str(ctx.work_dir), "-s", str(ssf_path)],
              ctx.log_path, cwd=ctx.work_dir)
    dur = time.time() - t0
    outputs = [str(ctx.work_dir / f"{ctx.label}_for_graxpert.tif")]
    return StageResult("stack", t0, dur, rc,
                        [f"{ctx.work_dir}/sub_*.fit"], outputs,
                        _log_tail(ctx.log_path))


def stage_bge(ctx: Context) -> StageResult:
    """GraXpert AI background extraction."""
    t0 = time.time()
    input_tif = ctx.work_dir / f"{ctx.label}_for_graxpert.tif"
    output = ctx.work_dir / f"{ctx.label}_bgext.fits"
    rc = _run(["graxpert", "-cli", "-cmd", "background-extraction",
                "-output", str(output),
                "-gpu", "false",
                str(input_tif)],
               ctx.log_path)
    dur = time.time() - t0
    return StageResult("bge", t0, dur, rc,
                        [str(input_tif)], [str(output)],
                        _log_tail(ctx.log_path))


def stage_denoise(ctx: Context) -> StageResult:
    """GraXpert AI denoise. Strength depends on preset config."""
    t0 = time.time()
    # M2: read strength from config (preset YAML) instead of hard-coded map
    cfg_strength = (ctx.overrides
                      .get("stages", {})
                      .get("denoise", {})
                      .get("strength"))
    strength = float(cfg_strength if cfg_strength is not None
                     else DENOISE_STRENGTH_BY_PRESET.get(ctx.preset, 0.30))
    input_fits = ctx.work_dir / f"{ctx.label}_bgext.fits"
    output = ctx.work_dir / f"{ctx.label}_denoised.fits"
    rc = _run(["graxpert", "-cli", "-cmd", "denoising",
                "-output", str(output),
                "-gpu", "false",
                "-strength", str(strength),
                str(input_fits)],
               ctx.log_path)
    dur = time.time() - t0
    return StageResult("denoise", t0, dur, rc,
                        [str(input_fits)], [str(output)],
                        f"strength={strength}")


def stage_render(ctx: Context) -> StageResult:
    """Siril preset script — PCC + stretch + chroma + satu + save preview."""
    t0 = time.time()
    template = ctx.presets_dir / f"{ctx.preset}.ssf"
    if not template.exists():
        return StageResult("render", t0, 0, 2, [str(template)], [],
                            f"preset template not found: {template}")
    body = template.read_text(encoding="utf-8")
    body = (body.replace("{{WORK}}", str(ctx.work_dir))
                .replace("{{OUT}}", str(ctx.out_dir))
                .replace("{{LABEL}}", ctx.label)
                .replace("{{TARGET_RA}}", ctx.ra)
                .replace("{{TARGET_DEC}}", ctx.dec))
    ssf_path = ctx.work_dir / f"{ctx.label}_final.ssf"
    ssf_path.write_text(body, encoding="utf-8")
    rc = _run(["siril-cli", "-d", str(ctx.work_dir), "-s", str(ssf_path)],
              ctx.log_path, cwd=ctx.work_dir)
    dur = time.time() - t0
    outputs = [str(ctx.out_dir / f"{ctx.label}_preview.jpg"),
               str(ctx.out_dir / f"{ctx.label}_16bit.tif")]
    return StageResult("render", t0, dur, rc,
                        [str(ctx.work_dir / f"{ctx.label}_denoised.fits")],
                        outputs, _log_tail(ctx.log_path))


def stage_finish(ctx: Context) -> StageResult:
    """Post-processing: preset-specific.
       nebula → GraXpert AI end-pass + siril export + nebula_finish.py
       cluster → cluster_finish.py (chroma + BM3D + warm shift + brightness)
       galaxy → no-op (M31's 60-min integration doesn't need it)
    """
    t0 = time.time()
    preview = ctx.out_dir / f"{ctx.label}_preview.jpg"
    tif = ctx.out_dir / f"{ctx.label}_16bit.tif"
    outputs = [str(preview), str(tif)]
    rc = 0

    if ctx.preset == "nebula":
        # GraXpert AI end-pass
        endpass_out = ctx.work_dir / f"{ctx.label}_endpass"
        rc = _run(["graxpert", "-cli", "-cmd", "denoising",
                    "-output", str(endpass_out),
                    "-gpu", "false",
                    "-strength", "0.6",
                    str(tif)],
                   ctx.log_path)
        if rc == 0:
            # Re-export via siril
            export_ssf = f"""requires 1.4.0
setext fits
cd "{ctx.work_dir}"
load {ctx.label}_endpass
savetif {ctx.out_dir}/{ctx.label}_16bit
savejpg {ctx.out_dir}/{ctx.label}_preview
close
"""
            ssf_path = ctx.work_dir / f"{ctx.label}_endpass_export.ssf"
            ssf_path.write_text(export_ssf, encoding="utf-8")
            rc = _run(["siril-cli", "-d", str(ctx.work_dir), "-s", str(ssf_path)],
                      ctx.log_path, cwd=ctx.work_dir)
        if rc == 0:
            rc = _run(["python3", str(ctx.presets_dir / "nebula_finish.py"),
                        str(preview), str(preview)], ctx.log_path)

    elif ctx.preset == "cluster":
        # M2: pass finish-stage env vars from config (preset YAML overrides
        # cluster_finish.py hardcoded defaults)
        env = os.environ.copy()
        finish_env = (ctx.overrides
                        .get("stages", {})
                        .get("finish", {})
                        .get("env", {}))
        for k, v in finish_env.items():
            env[k] = str(v)
        with open(ctx.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n# cluster_finish.py {preview} {preview}  env={finish_env}\n")
            proc = subprocess.run(
                ["python3", str(ctx.presets_dir / "cluster_finish.py"),
                  str(preview), str(preview)],
                stdout=f, stderr=subprocess.STDOUT, env=env,
            )
            rc = proc.returncode

    elif ctx.preset == "galaxy":
        # galaxy_finish.py — extended-body treatment: body-mask +
        # sky-only chroma neutralization (star synth + halo denoise coming).
        env = os.environ.copy()
        finish_env = (ctx.overrides
                        .get("stages", {})
                        .get("finish", {})
                        .get("env", {}))
        for k, v in finish_env.items():
            env[k] = str(v)
        with open(ctx.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n# galaxy_finish.py {preview} {preview}  env={finish_env}\n")
            proc = subprocess.run(
                ["python3", str(ctx.presets_dir / "galaxy_finish.py"),
                  str(preview), str(preview)],
                stdout=f, stderr=subprocess.STDOUT, env=env,
            )
            rc = proc.returncode

    # Auto-numbered iterN snapshot
    if rc == 0 and preview.exists():
        next_n = _next_iter_number(ctx.out_dir, ctx.label)
        iter_preview = ctx.out_dir / f"{ctx.label}_iter{next_n}_preview.jpg"
        shutil.copy2(preview, iter_preview)
        if tif.exists():
            shutil.copy2(tif, ctx.out_dir / f"{ctx.label}_iter{next_n}_16bit.tif")
        outputs.append(str(iter_preview))

    dur = time.time() - t0
    return StageResult("finish", t0, dur, rc,
                        [str(preview)], outputs, _log_tail(ctx.log_path))


def _next_iter_number(out_dir: Path, label: str) -> int:
    """Scan for existing <label>_iterN_preview.jpg, return next N."""
    import re
    pattern = re.compile(rf"{re.escape(label)}_iter(\d+)_preview\.jpg$")
    existing = [int(m.group(1)) for m in
                (pattern.search(str(p)) for p in out_dir.glob(f"{label}_iter*_preview.jpg"))
                if m]
    return (max(existing) + 1) if existing else 1


# ── Registry ───────────────────────────────────────────────────────────────

STAGE_FUNCS: dict[str, Callable[[Context], StageResult]] = {
    "ingest":  stage_ingest,
    "link":    stage_link,
    "stack":   stage_stack,
    "bge":     stage_bge,
    "denoise": stage_denoise,
    "render":  stage_render,
    "finish":  stage_finish,
}

STAGE_OUTPUTS_TEMPLATE: dict[str, Callable[[Context], list[Path]]] = {
    "ingest":  lambda ctx: [ctx.work_dir / "mode.json"],
    "link":    lambda ctx: sorted(ctx.work_dir.glob("sub_*.fit")),
    "stack":   lambda ctx: [ctx.work_dir / f"{ctx.label}_for_graxpert.tif"],
    "bge":     lambda ctx: [ctx.work_dir / f"{ctx.label}_bgext.fits"],
    "denoise": lambda ctx: [ctx.work_dir / f"{ctx.label}_denoised.fits"],
    "render":  lambda ctx: [ctx.out_dir / f"{ctx.label}_preview.jpg"],
    "finish":  lambda ctx: [],   # finish overwrites render outputs — tracked via state file
}

# Which gate (from image_inspect.GATES) runs after each stage.
STAGE_GATES: dict[str, Optional[str]] = {
    "ingest":  "mode",     # informational — reports pre-processing signals
    "link":    None,
    "stack":   None,       # future: registration_health, stack_snr_gain
    "bge":     None,       # future: background_flatness
    "denoise": "puddle",   # denoise output is the first place puddles can be measured
    "render":  "stretch_headroom",  # stretch quality gate
    "finish":  "final",    # composite: all M0 gates
}


# ── Orchestration ──────────────────────────────────────────────────────────

def is_stage_complete(stage_id: str, ctx: Context) -> bool:
    """A stage is complete if all its expected outputs exist and are readable."""
    if stage_id == "finish":
        # finish overwrites render's outputs → track via state file
        state = _load_state(ctx)
        return state.get("finish_completed", False)
    outputs = STAGE_OUTPUTS_TEMPLATE[stage_id](ctx)
    if not outputs:
        return False
    return all(o.exists() for o in outputs)


def _state_path(ctx: Context) -> Path:
    return ctx.work_dir / ".stage_state.json"


def _load_state(ctx: Context) -> dict:
    p = _state_path(ctx)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_state(ctx: Context, state: dict) -> None:
    _state_path(ctx).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _mark_stage_complete(stage_id: str, ctx: Context, result: StageResult) -> None:
    state = _load_state(ctx)
    state[f"{stage_id}_completed"] = True
    state[f"{stage_id}_at"] = int(result.started_at)
    state[f"{stage_id}_duration_s"] = round(result.duration_s, 1)
    _save_state(ctx, state)


def run_stage(stage_id: str, ctx: Context) -> StageResult:
    """Run one stage. Marks state file on success."""
    fn = STAGE_FUNCS[stage_id]
    result = fn(ctx)
    if result.exit_code == 0:
        _mark_stage_complete(stage_id, ctx, result)
    return result


def run_pipeline(ctx: Context, resume_from: Optional[str] = None,
                 stop_after: Optional[str] = None,
                 force_rerun: bool = False,
                 on_stage_complete: Optional[Callable] = None) -> list[StageResult]:
    """Run stages in order. Skip if complete unless resume_from or force_rerun.

    Args:
        ctx: pipeline context (label, paths, preset, ...)
        resume_from: stage_id to force re-run from (all later stages also re-run)
        stop_after: stage_id to halt after
        force_rerun: ignore completion state, re-run everything
        on_stage_complete: callback(stage_id, result) after each stage completes

    Returns:
        list of StageResult, one per stage attempted (including skipped).
    """
    results = []
    reached_resume = resume_from is None
    for stage_id in STAGES:
        if stage_id == resume_from:
            reached_resume = True

        # M3: skip stages the ingest classifier said don't apply to this input
        if stage_id in ctx.skip_stages:
            r = StageResult(stage_id, time.time(), 0.0, 0, [], [],
                             f"(skipped — mode={ctx.mode})", skipped=True)
            results.append(r)
            if on_stage_complete:
                on_stage_complete(stage_id, r)
            if stage_id == stop_after:
                break
            continue

        # Skip logic
        if resume_from is None:
            skip = not force_rerun and is_stage_complete(stage_id, ctx)
        else:
            if not reached_resume:
                skip = is_stage_complete(stage_id, ctx)
            else:
                skip = False

        if skip:
            r = StageResult(stage_id, time.time(), 0.0, 0, [], [],
                             "(skipped — outputs exist)", skipped=True)
        else:
            r = run_stage(stage_id, ctx)
        results.append(r)
        if on_stage_complete:
            on_stage_complete(stage_id, r)
        if r.exit_code != 0:
            break
        if stage_id == stop_after:
            break
    return results
