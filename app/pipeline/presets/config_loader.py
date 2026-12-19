#!/usr/bin/env python3
"""
config_loader.py — YAML config loader with preset inheritance.

Loads pipeline.yaml AND the preset-specific YAML (cluster.yaml, nebula.yaml,
galaxy.yaml), following `extends:` chains, and deep-merges the results.

Merge order (lowest to highest precedence):
    1. base.yaml           (shared defaults)
    2. <preset>.yaml       (preset-specific overrides)
    3. pipeline.yaml       (project-wide overrides)
    4. --config on CLI     (per-run overrides)
    5. runtime overrides   (from tuning engine retries)

The result is a single dict passed to every downstream component.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional


_HERE = Path(__file__).resolve().parent
_PRESETS_DIR = _HERE / "presets"


def _try_yaml_parse(text: str) -> dict:
    """Prefer PyYAML if installed; fall back to a minimal parser otherwise."""
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError:
        return _minimal_yaml(text)


def _minimal_yaml(text: str) -> dict:
    """Small YAML subset: nested keys, scalars, lists via `- `.
    Supports comments (#) and `null|~` values. Does NOT support flow-style,
    anchors, multiline strings, or type tags. Enough for our config files.
    """
    lines = []
    for raw in text.splitlines():
        # Strip inline comment (not inside quotes — good enough for our files)
        stripped = raw.split("#", 1)[0].rstrip()
        if stripped.strip() == "":
            continue
        lines.append(stripped)

    root: dict = {}
    stack = [(-1, root)]        # (indent, container) — root at indent -1

    def _coerce(val: str):
        val = val.strip()
        if val == "" or val.lower() in ("null", "none", "~"):
            return None
        if val.lower() in ("true", "false"):
            return val.lower() == "true"
        # Number
        try:
            f = float(val)
            i = int(f)
            return i if i == f and "." not in val and "e" not in val.lower() else f
        except ValueError:
            pass
        # Strip surrounding quotes
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            return val[1:-1]
        return val

    for line in lines:
        indent = len(line) - len(line.lstrip())
        content = line.strip()
        # Pop stack until we're at a parent with strictly smaller indent
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item_text = content[2:].strip()
            # Parent may be dict or list; if last-added key is unset, this
            # starts a list under it.
            if isinstance(parent, list):
                container = parent
            else:
                # Find the last dict key with an empty dict/None value → convert to list
                last_key = list(parent.keys())[-1] if parent else None
                if last_key is None or parent[last_key] not in (None, {}):
                    # No obvious parent — create anonymous list under this indent
                    continue
                parent[last_key] = []
                container = parent[last_key]

            if ":" in item_text:
                # Inline dict item — build a new dict and push onto stack
                k, _, v = item_text.partition(":")
                item_dict = {k.strip(): _coerce(v)}
                container.append(item_dict)
                stack.append((indent, item_dict))
            else:
                container.append(_coerce(item_text))
            continue

        if ":" in content:
            key, _, val = content.partition(":")
            key = key.strip()
            val = val.strip()
            if val == "":
                # Nested container; child indent will decide dict vs list
                parent[key] = {}
                stack.append((indent, parent[key]))
            else:
                parent[key] = _coerce(val)

    return root


def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return _try_yaml_parse(path.read_text(encoding="utf-8"))


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dicts. `override` wins on scalar conflicts.
    Lists are REPLACED, not concatenated (avoid surprise duplicates).
    """
    result = copy.deepcopy(base) if base else {}
    for k, v in (override or {}).items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _resolve_extends(cfg: dict, current_path: Path, seen: set) -> dict:
    """Follow `extends: <path>` chain, deep-merging each layer.
    Returns the merged config; child (current_path's cfg) wins over parent.
    """
    extends = cfg.get("extends")
    if extends is None or extends in seen:
        return cfg

    # Resolve extends path relative to current file
    parent_path = current_path.parent / extends
    if not parent_path.exists():
        # Try relative to presets/ dir
        parent_path = _PRESETS_DIR / extends
    if not parent_path.exists():
        return cfg

    seen.add(str(current_path.resolve()))
    parent_cfg = load_yaml(parent_path)
    parent_cfg = _resolve_extends(parent_cfg, parent_path, seen)
    # child (cfg) overrides parent
    merged = _deep_merge(parent_cfg, cfg)
    merged.pop("extends", None)  # already resolved
    return merged


def load_pipeline_config(preset: Optional[str] = None,
                          pipeline_yaml: Optional[Path] = None,
                          extra_config: Optional[Path] = None) -> dict:
    """Load the full merged config for a run.

    Merge chain:
        base.yaml → <preset>.yaml → pipeline.yaml → <extra_config>
    """
    result: dict = {}

    # Preset chain (base → preset)
    if preset:
        preset_path = _PRESETS_DIR / f"{preset}.yaml"
        if preset_path.exists():
            preset_cfg = load_yaml(preset_path)
            preset_cfg = _resolve_extends(preset_cfg, preset_path, set())
            result = _deep_merge(result, preset_cfg)

    # Project pipeline.yaml
    if pipeline_yaml is None:
        pipeline_yaml = _HERE / "pipeline.yaml"
    if pipeline_yaml.exists():
        result = _deep_merge(result, load_yaml(pipeline_yaml))

    # Per-run extra config
    if extra_config and extra_config.exists():
        result = _deep_merge(result, load_yaml(extra_config))

    return result


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser(description="Test the M2 config loader")
    p.add_argument("--preset", default="cluster")
    p.add_argument("--pipeline-yaml", type=Path, default=None)
    p.add_argument("--extra", type=Path, default=None)
    ns = p.parse_args()
    cfg = load_pipeline_config(preset=ns.preset,
                                pipeline_yaml=ns.pipeline_yaml,
                                extra_config=ns.extra)
    print(json.dumps(cfg, indent=2, default=str))
