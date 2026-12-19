#!/usr/bin/env python3
"""Static deliverable checks for acceptance.ps1; writes runs/<run>/static.json.

Checks (each says what makes it fail):
  * the six deliverables + metrics.py exist;
  * every .py compiles and is <= 600 lines;
  * no function is > 100 lines or has > 7 parameters (BRIEF 7);
  * the U-Net has >= 150 px receptive field and a sane parameter count (4.2);
  * the held-out targets never appear among the training targets (BRIEF 3);
  * the checkpoint loads and every cached training pair is G1-valid (G1).

    python tools/n2n/static_checks.py --run phase1
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dataset as D  # noqa: E402

FILES = ["dataset.py", "model.py", "train.py", "infer.py", "evaluate.py",
         "acceptance.ps1", "metrics.py"]
MAX_FILE_LINES = 600      # BRIEF 7
MAX_FUNC_LINES = 100      # BRIEF 7
MAX_PARAMS = 7            # BRIEF 7
MIN_RF = 150              # BRIEF 4.2


def _functions(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def check_source(path: Path) -> dict:
    """Line-count, compile, function-length and parameter limits.

    # fails when: a file > 600 lines, a function > 100 lines, or > 7 params.
    """
    text = path.read_text(encoding="utf-8")
    n_lines = text.count("\n") + 1
    tree = ast.parse(text, filename=str(path))
    long_funcs, many_params = [], []
    for fn in _functions(tree):
        length = (fn.end_lineno or fn.lineno) - fn.lineno + 1
        args = fn.args
        params = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
        n_params = len([p for p in params if p.arg not in ("self", "cls")])
        if length > MAX_FUNC_LINES:
            long_funcs.append(f"{fn.name}:{length}")
        if n_params > MAX_PARAMS:
            many_params.append(f"{fn.name}:{n_params}")
    return {"lines": n_lines, "long_functions": long_funcs,
            "too_many_params": many_params,
            "ok": n_lines <= MAX_FILE_LINES and not long_funcs and not many_params}


def check_model() -> dict:
    """# fails when: receptive field < 150 px or the parameter count is absurd."""
    import model as MOD
    m = MOD.ResidualUNet()
    rf, params = MOD.receptive_field(), MOD.count_params(m)
    ok = rf >= MIN_RF and 5_000_000 <= params <= 100_000_000
    return {"ok": ok, "receptive_field": rf, "parameters": params}


def check_split(run: str) -> dict:
    """# fails when: a held-out target is also a training target."""
    sp = D.RUNS_DIR / run / "split.json"
    if not sp.exists():
        return {"ok": False, "detail": f"{sp} missing"}
    split = json.loads(sp.read_text(encoding="utf-8"))
    overlap = sorted(set(split["train_targets"]) & set(split["held_out_targets"]))
    return {"ok": not overlap, "overlap": overlap,
            "train_targets": split["train_targets"],
            "held_out_targets": split["held_out_targets"],
            "missing_held_out_targets": split["missing_held_out_targets"]}


def check_cache() -> dict:
    """# fails when: a training pair in the cache is not G1-valid or unreadable."""
    p = D.CACHE_DIR / "index.json"
    if not p.exists():
        return {"ok": False, "detail": f"{p} missing"}
    index = json.loads(p.read_text(encoding="utf-8"))
    bad = [k for k, v in index["pairs"].items()
           if v.get("ok") and not (Path(v["cache_a"]).exists() and Path(v["cache_b"]).exists())]
    used = [p["key"] for p in D.valid_pairs(index, "train")]
    return {"ok": not bad and bool(used), "missing_cache_files": bad,
            "train_pairs": len(used), "held_out_pairs": len(D.valid_pairs(index, "held_out"))}


def check_ckpt(run: str) -> dict:
    """# fails when: latest.pt is missing or cannot be loaded."""
    import torch
    p = D.RUNS_DIR / run / "latest.pt"
    if not p.exists():
        return {"ok": False, "detail": f"{p} missing"}
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return {"ok": "model" in ck, "step": ck.get("step"),
                "elapsed_s": ck.get("elapsed_s"), "config": ck.get("config")}
    except Exception as exc:                                  # pragma: no cover
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="phase1")
    a = ap.parse_args()
    rd = D.run_dir(a.run)
    checks = {}
    missing = [f for f in FILES if not (HERE / f).exists()]
    checks["deliverables"] = {"ok": not missing, "missing": missing,
                              "files": FILES}  # fails when: a required file is absent
    src = {}
    for f in FILES:
        if f.endswith(".py"):
            try:
                src[f] = check_source(HERE / f)
            except SyntaxError as exc:
                src[f] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    checks["source_limits"] = {"ok": all(v["ok"] for v in src.values()), "files": src}
    checks["model"] = check_model()
    checks["split"] = check_split(a.run)
    checks["cache"] = check_cache()
    checks["checkpoint"] = check_ckpt(a.run)
    n_pass = sum(1 for c in checks.values() if c["ok"])
    n_fail = len(checks) - n_pass
    for name, c in checks.items():
        print(f"[static] {name}: {'PASS' if c['ok'] else 'FAIL'} | "
              f"{json.dumps({k: v for k, v in c.items() if k != 'files'})}", flush=True)
    (rd / "static.json").write_text(json.dumps(
        {"pass": n_pass, "fail": n_fail, "checks": checks}, indent=1), encoding="utf-8")
    print(f"[static] wrote {rd / 'static.json'}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
