#!/usr/bin/env python3
"""
tuning_engine.py — M2 auto-retry rule engine.

Maps failed gate diagnostics to concrete parameter deltas and triggers
re-runs of the affected stage. This is the piece that replaces manual
iteration: instead of "puddle_gate FAIL → user reads suggestion → edits
YAML → re-runs pipeline", the runner does the loop automatically.

Rule structure (from presets/base.yaml):
    - id:   short-identifier
      when: {gate: gate_name, condition: "measurement_key op threshold"}
      action:
        stage:  denoise|finish|render
        param:  parameter-name (either stage.strength or an env var)
        op:     multiply|add|subtract|set
        factor: scalar (for multiply)
        delta:  scalar (for add/subtract)
        value:  scalar (for set)
        min:    clamp lower bound
        max:    clamp upper bound
      rerun_from: which stage to re-run after applying the change

Public API:
    load_rules(config) -> list of Rule
    match_rules(rules, gate_report) -> list of matches (each with rule + measurements)
    apply_action(config, action, current_value) -> new_value
    plan_retry(config, gate_reports, attempt_history) -> RetryPlan | None
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class RetryPlan:
    """What to do on a failed gate: apply this change and re-run this stage."""
    rule_id:      str
    stage:        str          # which stage's parameter to change
    param:        str          # the parameter name
    op:           str          # multiply|add|subtract|set
    current_val:  float
    new_val:      float
    rerun_from:   str          # stage_id to resume pipeline from
    rationale:    str


# ── Config helpers ─────────────────────────────────────────────────────────

def load_rules(config: dict) -> list[dict]:
    """Get the rule list from config, or [] if unset."""
    return config.get("auto_retry", {}).get("rules", []) or []


def is_retry_enabled(config: dict) -> bool:
    return bool(config.get("auto_retry", {}).get("enabled", False))


def max_attempts(config: dict) -> int:
    return int(config.get("auto_retry", {}).get("max_attempts", 3))


# ── Rule matching ──────────────────────────────────────────────────────────

def _eval_condition(condition: str, gate_result: dict, gate_config: dict) -> tuple[bool, float]:
    """Evaluate a rule's `when.condition`.

    Condition grammar (minimal):
        "measurement_key OP threshold"     -- where OP is > < >= <= == !=
                                              threshold is either a number
                                              or the literal "threshold"
                                              (meaning "look it up in gate_config")

    Returns (matched, current_measurement_value).
    """
    parts = condition.strip().split()
    if len(parts) != 3:
        return False, 0.0
    key, op, rhs = parts
    m = gate_result.get("measurements", {})
    if key not in m:
        return False, 0.0
    lhs_val = float(m[key])
    # Resolve RHS
    if rhs == "threshold":
        # Use the gate's own threshold — e.g. for puddle_area_frac vs max_puddle_area_frac
        thresholds = gate_result.get("thresholds", {})
        # Heuristic: find a threshold key that contains the measurement key stem
        stem = key.replace("_", "")
        rhs_val = None
        for tk, tv in thresholds.items():
            if key in tk or stem in tk.replace("_", ""):
                rhs_val = float(tv)
                break
        if rhs_val is None:
            return False, lhs_val
    elif rhs == "-threshold":
        # Negated threshold (e.g. "r_minus_b < -threshold" → below negative threshold)
        thresholds = gate_result.get("thresholds", {})
        stem = key.replace("_", "").lstrip("-")
        rhs_val = None
        for tk, tv in thresholds.items():
            if "delta" in tk or stem in tk.replace("_", ""):
                rhs_val = -float(tv)
                break
        if rhs_val is None:
            return False, lhs_val
    else:
        try:
            rhs_val = float(rhs)
        except ValueError:
            return False, lhs_val

    ops = {
        ">": lhs_val > rhs_val,   "<":  lhs_val < rhs_val,
        ">=": lhs_val >= rhs_val, "<=": lhs_val <= rhs_val,
        "==": lhs_val == rhs_val, "!=": lhs_val != rhs_val,
    }
    return ops.get(op, False), lhs_val


def match_rules(rules: list[dict], gate_reports: list[dict],
                 gate_configs: dict) -> list[tuple[dict, dict, float]]:
    """Find all rules whose condition matches a failing gate.

    Returns list of (rule_dict, gate_result_dict, measurement_value)."""
    matches = []
    for rule in rules:
        when = rule.get("when", {})
        target_gate = when.get("gate")
        condition   = when.get("condition", "")
        for gr in gate_reports:
            if gr["gate"] != target_gate or gr["passed"]:
                continue
            gate_cfg = gate_configs.get(target_gate, {})
            matched, val = _eval_condition(condition, gr, gate_cfg)
            if matched:
                matches.append((rule, gr, val))
    return matches


# ── Action application ─────────────────────────────────────────────────────

def _get_param(config: dict, stage: str, param: str) -> Optional[float]:
    """Look up the current value of a parameter."""
    st = config.get("stages", {}).get(stage, {})
    if param in st:
        return float(st[param])
    # env-var params live under stages[stage].env[param]
    env = st.get("env", {})
    if param in env:
        try:
            return float(env[param])
        except (ValueError, TypeError):
            return None
    return None


def _set_param(config: dict, stage: str, param: str, value: float) -> None:
    """Set a parameter in the config (mutates)."""
    st = config.setdefault("stages", {}).setdefault(stage, {})
    if param in st:
        st[param] = value
    else:
        env = st.setdefault("env", {})
        env[param] = f"{value:.4f}"


def apply_action(current: float, action: dict) -> float:
    """Compute the new parameter value from the action spec."""
    op = action.get("op", "set")
    if op == "multiply":
        new = current * action.get("factor", 1.0)
    elif op == "add":
        new = current + action.get("delta", 0.0)
    elif op == "subtract":
        new = current - action.get("delta", 0.0)
    elif op == "set":
        new = float(action.get("value", current))
    else:
        return current
    lo = action.get("min", float("-inf"))
    hi = action.get("max", float("inf"))
    return max(lo, min(hi, new))


# ── Plan generation ────────────────────────────────────────────────────────

def plan_retry(config: dict, gate_reports: list[dict],
                attempt_history: list[RetryPlan]) -> Optional[RetryPlan]:
    """Given failing gates and prior attempts, decide next retry step.

    Returns None if:
        - auto_retry disabled
        - no rule matches any failing gate
        - max_attempts reached
        - the exact same rule was already applied (avoid oscillation)
    """
    if not is_retry_enabled(config):
        return None
    if len(attempt_history) >= max_attempts(config):
        return None

    rules = load_rules(config)
    gate_configs = config.get("gates", {})
    matches = match_rules(rules, gate_reports, gate_configs)
    if not matches:
        return None

    # Take the first match that hasn't been tried in exactly this direction.
    for rule, gr, meas_val in matches:
        rule_id = rule.get("id", "unnamed")
        action  = rule["action"]
        stage   = action["stage"]
        param   = action["param"]
        current = _get_param(config, stage, param)
        if current is None:
            continue
        new_val = apply_action(current, action)
        if abs(new_val - current) < 1e-9:
            continue   # would be a no-op (already at clamp bound)
        # Don't apply if we already tried this exact plan
        already_tried = any(
            p.rule_id == rule_id and abs(p.new_val - new_val) < 1e-6
            for p in attempt_history
        )
        if already_tried:
            continue
        return RetryPlan(
            rule_id=rule_id,
            stage=stage, param=param, op=action.get("op", "set"),
            current_val=current, new_val=new_val,
            rerun_from=rule.get("rerun_from", stage),
            rationale=f"gate '{gr['gate']}' failed ({gr['measurements'].get(rule['when']['condition'].split()[0])} triggered rule); "
                      f"applying {action.get('op')} → {new_val:.4f}",
        )
    return None


def apply_plan(config: dict, plan: RetryPlan) -> dict:
    """Return a new config with the plan's parameter change applied."""
    new_config = copy.deepcopy(config)
    _set_param(new_config, plan.stage, plan.param, plan.new_val)
    return new_config


# ── CLI (for standalone testing) ──────────────────────────────────────────

def _demo():
    """Quick demo showing rule matching + plan generation."""
    from image_inspect import puddle_gate, load_rgb
    from pathlib import Path

    config = {
        "auto_retry": {
            "enabled": True, "max_attempts": 3,
            "rules": [{
                "id": "puddle_high_area",
                "when": {"gate": "puddle_gate", "condition": "puddle_area_frac > threshold"},
                "action": {"stage": "denoise", "param": "strength",
                            "op": "multiply", "factor": 0.5, "min": 0.05, "max": 0.60},
                "rerun_from": "denoise",
            }],
        },
        "gates": {"puddle_gate": {"max_puddle_area_frac": 0.15,
                                    "max_largest_puddle_px": 2500}},
        "stages": {"denoise": {"strength": 0.25}},
    }
    img = Path(__file__).parent.parent.parent / "siril/m56/output/m56_preview.jpg"
    if not img.exists():
        print("(demo needs siril/m56/output/m56_preview.jpg)")
        return
    rgb = load_rgb(img)
    gr = puddle_gate(rgb, {"max_puddle_area_frac": 0.15, "max_largest_puddle_px": 2500})
    print(f"Gate result: {gr['verdict']} (area={gr['measurements']['puddle_area_frac']})")
    plan = plan_retry(config, [gr], [])
    if plan:
        print(f"Retry plan: {plan.rule_id}")
        print(f"  {plan.stage}.{plan.param}: {plan.current_val} → {plan.new_val}")
        print(f"  rerun from: {plan.rerun_from}")
        new_config = apply_plan(config, plan)
        print(f"  new config: stages.denoise.strength = {new_config['stages']['denoise']['strength']}")
    else:
        print("No retry plan generated")


if __name__ == "__main__":
    _demo()
