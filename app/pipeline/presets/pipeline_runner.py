#!/usr/bin/env python3
"""
pipeline_runner.py — M1 staged pipeline orchestrator.

Decomposes the pipeline into 6 named stages (link, stack, bge, denoise,
render, finish), each individually invokable. Every stage's outputs are
tracked so:
  • Completed stages are skipped on re-runs (resume for free)
  • --resume-from <stage_id> forces re-run of that stage and later
  • --stop-after <stage_id> halts after that stage
  • Gates run BETWEEN stages, not just at the end

Backwards-compatible with M0:
  • --analyze <image.jpg> still works (runs M0 gates on an existing image)
  • --legacy invokes the old monolithic run_preset.sh unchanged

Usage:
    # Full pipeline run (staged, with resume + per-stage gates):
    pipeline_runner.py cluster m56_iter40 <subs_dir> <ra> <dec>

    # Resume from a specific stage (skips completed earlier stages):
    pipeline_runner.py cluster m56_iter40 <subs_dir> <ra> <dec> \\
        --resume-from finish

    # Halt after a stage (e.g. only build the master, don't render):
    pipeline_runner.py cluster m56_iter40 <subs_dir> <ra> <dec> \\
        --stop-after stack

    # Run just M0 gates on an existing image:
    pipeline_runner.py --analyze <image.jpg>

    # Legacy mode (call unchanged run_preset.sh):
    pipeline_runner.py --legacy cluster m56_iter40 <subs> <ra> <dec>

Stages:
    link     symlink raw subs
    stack    siril convert + register + stack + crop
    bge      GraXpert background extraction
    denoise  GraXpert AI denoise
    render   siril PCC + stretch + chroma + save preview
    finish   Python post-process (cluster_finish.py or nebula_finish.py)

Exit codes:
    0 — all stages ran, all gates passed
    1 — pipeline ran but at least one gate failed
    2 — pipeline crashed (bad config, missing tool, siril error)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
from PIL import Image

from image_inspect import GATES, load_rgb
from stages import (
    STAGES, Context, StageResult,
    STAGE_GATES, run_pipeline, is_stage_complete,
)
from config_loader import load_pipeline_config
from tuning_engine import (
    plan_retry, apply_plan, is_retry_enabled, max_attempts, RetryPlan,
)


# ── ANSI colors ────────────────────────────────────────────────────────────

RED    = "\033[91m" if sys.stdout.isatty() else ""
GREEN  = "\033[92m" if sys.stdout.isatty() else ""
YELLOW = "\033[93m" if sys.stdout.isatty() else ""
BLUE   = "\033[94m" if sys.stdout.isatty() else ""
BOLD   = "\033[1m"  if sys.stdout.isatty() else ""
RESET  = "\033[0m"  if sys.stdout.isatty() else ""


# ── Config loading (M0-compat) ─────────────────────────────────────────────

def load_config(path: Optional[Path], preset: Optional[str] = None) -> dict:
    """M2 config loader — preset-aware with inheritance.
       Merge order: base.yaml → presets/<preset>.yaml → pipeline.yaml → <path>.
    """
    return load_pipeline_config(preset=preset,
                                 pipeline_yaml=None,
                                 extra_config=path)


def _default_config() -> dict:
    return {
        "gates": {
            "puddle_gate":           {"max_puddle_area_frac": 0.15, "max_largest_puddle_px": 2500},
            "sky_neutrality_gate":   {"max_dark_rb_delta": 0.005, "max_dark_rg_delta": 0.005},
            "stretch_headroom_gate": {"min_stretch_gap": 0.05, "sky_max_y": 0.15,
                                       "signal_min_y": 0.25, "safe_bp_margin": 0.010},
        },
    }


def _parse_minimal_yaml(text: str) -> dict:
    lines = [line.rstrip() for line in text.splitlines()
             if line.strip() and not line.strip().startswith("#")]
    root: dict = {}
    stack = [(0, root)]
    for line in lines:
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        val = val.strip().split("#", 1)[0].strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1] if stack else root
        if val == "":
            parent[key] = {}
            stack.append((indent, parent[key]))
        else:
            if val.replace(".", "", 1).replace("-", "", 1).isdigit():
                parent[key] = float(val) if "." in val else int(val)
            elif val.lower() in ("true", "false"):
                parent[key] = val.lower() == "true"
            elif val.lower() in ("null", "none", "~"):
                parent[key] = None
            else:
                parent[key] = val.strip("\"'")
    return root


# ── Gate execution (M0-compat) ─────────────────────────────────────────────

def run_all_gates(rgb: np.ndarray, config: dict) -> dict:
    """Run all M0 gates. Returns aggregate report."""
    gates_cfg = config.get("gates", {})
    results = []
    all_passed = True
    for gate_name, gate_fn in GATES.items():
        cfg_key = f"{gate_name}_gate"
        res = gate_fn(rgb, gates_cfg.get(cfg_key, {}))
        results.append(res)
        # Gates return "verdict" ("PASS"/"FAIL"); some also set "passed" bool.
        passed = res.get("passed", res.get("verdict") == "PASS")
        if not passed:
            all_passed = False
    return {
        "all_passed": all_passed,
        "gates":      results,
        "n_gates":    len(results),
        "n_passed":   sum(1 for r in results
                          if r.get("passed", r.get("verdict") == "PASS")),
    }


def run_stage_gate(gate_name: str, rgb: np.ndarray, config: dict) -> dict:
    """Run a single named gate. For per-stage gate execution."""
    if gate_name == "final":
        return run_all_gates(rgb, config)
    gate_fn = GATES.get(gate_name)
    if gate_fn is None:
        return {"gate": gate_name, "passed": True, "verdict": "SKIP",
                "measurements": {}, "thresholds": {},
                "suggestions": [{"parameter": "gate not implemented",
                                 "action": "n/a", "from_value": "", "to_value": "",
                                 "rationale": f"gate '{gate_name}' not in image_inspect.GATES"}]}
    cfg_key = f"{gate_name}_gate"
    res = gate_fn(rgb, config.get("gates", {}).get(cfg_key, {}))
    return {"all_passed": res["passed"], "gates": [res],
            "n_gates": 1, "n_passed": int(res["passed"])}


# ── Report rendering ───────────────────────────────────────────────────────

def render_gate_report_text(report: dict) -> str:
    """ANSI-colored gate summary."""
    lines = []
    for r in report["gates"]:
        color = GREEN if r["passed"] else RED
        lines.append(f"    {color}{r['verdict']:>5s}{RESET}  {BOLD}{r['gate']:<24s}{RESET}")
        for k, v in r["measurements"].items():
            lines.append(f"             {k:<25s} = {v}")
        if not r["passed"] and r["suggestions"]:
            for s in r["suggestions"]:
                lines.append(f"             {YELLOW}→ {s['parameter']}{RESET}: "
                             f"{s['action']} `{s['from_value']}` → `{s['to_value']}`")
                lines.append(f"               (rationale: {s['rationale']})")
    return "\n".join(lines)


def render_stage_result(r: StageResult) -> str:
    """One-line summary of a stage result."""
    if r.skipped:
        return f"  {BLUE}SKIP{RESET}  {r.stage_id:<10s}  {r.log_tail}"
    color = GREEN if r.exit_code == 0 else RED
    verdict = "OK" if r.exit_code == 0 else f"FAIL(exit={r.exit_code})"
    return f"  {color}{verdict:>6s}{RESET}  {r.stage_id:<10s}  {r.duration_s:>6.1f}s"


# ── Entrypoints ────────────────────────────────────────────────────────────

def analyze_only(image_path: Path, config: dict) -> int:
    """M0 mode: run all gates on a single image."""
    if not image_path.exists():
        print(f"[pipeline_runner] ERROR: {image_path} not found", file=sys.stderr)
        return 2
    rgb = load_rgb(image_path)
    report = run_all_gates(rgb, config)
    report["input"] = str(image_path)
    report["ts"] = int(time.time())
    report_path = image_path.with_name(image_path.stem + "_gate_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[pipeline_runner] Gate report: {report_path}\n")
    print(render_gate_report_text(report))
    verdict = f"{GREEN}ALL GATES PASSED{RESET}" if report["all_passed"] \
              else f"{RED}{report['n_gates'] - report['n_passed']} of {report['n_gates']} GATES FAILED{RESET}"
    print(f"\n  {BOLD}Summary:{RESET} {verdict}")
    return 0 if report["all_passed"] else 1


def run_staged(preset: str, label: str, subs_dir: str, ra: str, dec: str,
                config: dict, resume_from: Optional[str] = None,
                stop_after: Optional[str] = None, force: bool = False,
                skip_gates: bool = False,
                auto_retry: bool = True) -> int:
    """M2 staged mode with tuning-engine auto-retry."""
    project_root = _HERE.parent.parent
    presets_dir  = _HERE
    label_dir    = project_root / f"siril/{label}"
    work_dir     = label_dir / "work"
    out_dir      = label_dir / "output"
    log_path     = work_dir / f"{label}_run.log"
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"# pipeline_runner @ {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")

    print(f"\n{BOLD}== pipeline_runner (M2 staged + auto-retry) =={RESET}")
    print(f"  preset:      {preset}")
    print(f"  label:       {label}")
    print(f"  subs:        {subs_dir}")
    print(f"  work_dir:    {work_dir}")
    print(f"  resume_from: {resume_from or 'none (auto-skip completed)'}")
    print(f"  stop_after:  {stop_after or 'none (run all)'}")
    print(f"  auto_retry:  {auto_retry and is_retry_enabled(config)} "
          f"(max_attempts={max_attempts(config)})")
    print(f"  config denoise strength: {config.get('stages', {}).get('denoise', {}).get('strength')}")
    print()

    attempt_history: list[RetryPlan] = []
    current_config = config
    current_resume = resume_from

    max_iters = 1 + (max_attempts(current_config) if auto_retry else 0)
    for iteration in range(max_iters):
        if iteration > 0:
            print(f"\n{BOLD}== auto-retry attempt {iteration} =={RESET}")

        # Fresh ctx per iteration (overrides come from current_config)
        ctx = Context(
            preset=preset, label=label, subs_dir=Path(subs_dir), ra=ra, dec=dec,
            work_dir=work_dir, out_dir=out_dir, presets_dir=presets_dir,
            log_path=log_path,
            overrides=current_config,
        )

        # Track per-run gate reports so tuning engine can plan next iteration
        stage_gate_reports: list[dict] = []
        stage_results: list[StageResult] = []

        def on_stage_complete(stage_id: str, result: StageResult):
            stage_results.append(result)
            print(render_stage_result(result), flush=True)
            if result.exit_code != 0 or result.skipped or skip_gates:
                return
            gate_name = STAGE_GATES.get(stage_id)
            if gate_name is None:
                return
            artifact = _stage_artifact_for_gate(stage_id, ctx)
            if artifact is None or not artifact.exists():
                return
            try:
                rgb = load_rgb(artifact)
            except Exception as e:
                print(f"           {YELLOW}(gate '{gate_name}' skipped: {e}){RESET}")
                return
            gr = run_stage_gate(gate_name, rgb, current_config)
            print(render_gate_report_text(gr))
            stage_gate_reports.extend(gr["gates"])

        run_pipeline(ctx, resume_from=current_resume,
                     stop_after=stop_after, force_rerun=force,
                     on_stage_complete=on_stage_complete)
        pipeline_ok = all(r.exit_code == 0 for r in stage_results)
        if not pipeline_ok:
            print(f"  {RED}Pipeline halted. See {log_path}.{RESET}")
            return 2

        all_passed = all(g["passed"] for g in stage_gate_reports) if stage_gate_reports else True
        if all_passed:
            print(f"\n  {GREEN}All stages ran, all gates passed.{RESET}")
            if attempt_history:
                _print_retry_history(attempt_history)
            return 0

        if not auto_retry or iteration == max_iters - 1:
            print(f"\n  {RED}Gates failed and auto-retry {'disabled' if not auto_retry else 'exhausted'}.{RESET}")
            if attempt_history:
                _print_retry_history(attempt_history)
            return 1

        # Plan next iteration
        plan = plan_retry(current_config, stage_gate_reports, attempt_history)
        if plan is None:
            print(f"\n  {YELLOW}No matching tuning rule for failing gates. Stopping.{RESET}")
            if attempt_history:
                _print_retry_history(attempt_history)
            return 1

        print(f"\n  {YELLOW}Applying rule '{plan.rule_id}':{RESET}")
        print(f"    {plan.stage}.{plan.param}: {plan.current_val} → {plan.new_val}  ({plan.op})")
        print(f"    Re-running from stage '{plan.rerun_from}'")
        current_config = apply_plan(current_config, plan)
        current_resume = plan.rerun_from
        force = True   # force re-run of the affected stage
        attempt_history.append(plan)

    return 1


def _print_retry_history(history: list[RetryPlan]) -> None:
    print(f"\n  {BOLD}Retry history:{RESET}")
    for i, p in enumerate(history, start=1):
        print(f"    {i}. rule '{p.rule_id}': "
              f"{p.stage}.{p.param}  {p.current_val:.4f} → {p.new_val:.4f}  ({p.op})")


def _stage_artifact_for_gate(stage_id: str, ctx: Context) -> Optional[Path]:
    """Which file does the gate for a given stage inspect?

    For most stages the final preview.jpg is the right target (it's what
    a viewer would see). For upstream stages that operate on FITS, we'd
    need to convert; for M1 we gate on the preview.jpg only, since it's
    only meaningful after render.
    """
    if stage_id in ("denoise", "render", "finish"):
        return ctx.out_dir / f"{ctx.label}_preview.jpg"
    return None


def run_legacy(preset: str, label: str, subs_dir: str, ra: str, dec: str,
                config: dict) -> int:
    """Fallback: invoke unchanged run_preset.sh."""
    project_root = _HERE.parent.parent
    runner = project_root / "pipeline/presets/run_preset.sh"
    if not runner.exists():
        print(f"[pipeline_runner] ERROR: legacy runner not found: {runner}",
              file=sys.stderr)
        return 2
    print(f"[pipeline_runner] invoking legacy: {runner.name}", flush=True)
    result = subprocess.run(["bash", str(runner), preset, label, subs_dir, ra, dec],
                             cwd=str(project_root))
    if result.returncode != 0:
        return 2
    preview = project_root / f"siril/{label}/output/{label}_preview.jpg"
    if preview.exists():
        return analyze_only(preview, config)
    return 0


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(
        description="Staged pipeline runner (M1 — stages + resume + per-stage gates)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 2)[2] if __doc__ else "",
    )
    p.add_argument("--config", type=Path, default=None,
                   help="path to pipeline.yaml (default: pipeline/presets/pipeline.yaml)")
    p.add_argument("--analyze", type=Path, default=None,
                   help="run M0 gates on an existing image and exit")
    p.add_argument("--print-config", action="store_true",
                   help="print resolved config as JSON and exit")
    p.add_argument("--legacy", action="store_true",
                   help="invoke unchanged run_preset.sh (M0 behavior)")
    p.add_argument("--resume-from", metavar="STAGE",
                   choices=STAGES, default=None,
                   help=f"force re-run from this stage. one of: {', '.join(STAGES)}")
    p.add_argument("--stop-after", metavar="STAGE",
                   choices=STAGES, default=None,
                   help=f"halt after this stage. one of: {', '.join(STAGES)}")
    p.add_argument("--force", action="store_true",
                   help="ignore stage completion state; re-run everything")
    p.add_argument("--no-gates", action="store_true",
                   help="skip per-stage gates (still runs the stages)")
    p.add_argument("--no-auto-retry", action="store_true",
                   help="disable M2 tuning-engine auto-retry (single pass)")
    p.add_argument("--input", type=Path, default=None,
                   help="M3 single-image mode: path to one image (JPEG/TIFF/FITS). "
                        "Overrides subs_dir positional. RA/Dec optional.")
    p.add_argument("args", nargs="*",
                   help="preset label subs_dir ra dec  (positional)")
    ns = p.parse_args()

    if ns.analyze:
        # M0 analyze mode — no preset context needed
        return analyze_only(ns.analyze, load_config(ns.config, preset=None))

    # M3 single-image mode: accept fewer positional args + auto-detect mode
    if ns.input is not None:
        if len(ns.args) < 2:
            print("ERROR: --input requires <preset> and <label> as positional args",
                  file=sys.stderr)
            return 2
        preset  = ns.args[0]
        label   = ns.args[1]
        subs_dir = str(ns.input)   # ingest stage treats file paths as single-image
        ra      = ns.args[2] if len(ns.args) > 2 else "00:00:00"
        dec     = ns.args[3] if len(ns.args) > 3 else "+00:00:00"
        config  = load_config(ns.config, preset=preset)
        if ns.print_config:
            print(json.dumps(config, indent=2))
            return 0
        if ns.legacy:
            print("ERROR: --legacy not supported in single-image mode", file=sys.stderr)
            return 2
        return run_staged(preset, label, subs_dir, ra, dec, config,
                           resume_from=ns.resume_from, stop_after=ns.stop_after,
                           force=ns.force, skip_gates=ns.no_gates,
                           auto_retry=not ns.no_auto_retry)

    if len(ns.args) != 5:
        if ns.print_config:
            print(json.dumps(load_config(ns.config, preset=None), indent=2))
            return 0
        p.print_help(sys.stderr)
        print("\nERROR: stack mode requires 5 positional args:\n"
              "       <preset> <label> <subs_dir> <ra> <dec>\n\n"
              "     for single-image mode use --input <file>",
              file=sys.stderr)
        return 2

    preset, label, subs_dir, ra, dec = ns.args
    config = load_config(ns.config, preset=preset)

    if ns.print_config:
        print(json.dumps(config, indent=2))
        return 0

    if ns.legacy:
        return run_legacy(preset, label, subs_dir, ra, dec, config)

    return run_staged(preset, label, subs_dir, ra, dec, config,
                       resume_from=ns.resume_from, stop_after=ns.stop_after,
                       force=ns.force, skip_gates=ns.no_gates,
                       auto_retry=not ns.no_auto_retry)


if __name__ == "__main__":
    raise SystemExit(main())
