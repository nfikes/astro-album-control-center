"""ASIP node framework -- phase 0: declared node interfaces + conformance rules (owner 2026-12-13).

Owner, verbatim: "We probably just have nodes in the wrong order and the code might be patchy and not follow real node
flow. We might need to do an oversight and make a concrete python package for ensuring that nodes made in the app
function exactly as designed and create many rules for nodes and streamline their architecture just like how ros2 nodes
are made."

The ROS 2 ideas this borrows, and what each means here:

    ROS 2                         ASIP
    ---------------------------   ----------------------------------------------------------------------------
    node                          a graph node ("stretch@galaxy"): one job, one implementation
    interface / message type      a pipe type: F P J HC OC SC M S D R, plus linear / nonlinear (asip.types)
    publisher / subscription      a node's declared outputs / inputs (asip.spec.NodeSpec.inputs / outputs)
    declare_parameter             every setting belongs to exactly ONE node, with one source (asip.spec.Param)
    launch file                   the pipeline graph in data/user_pipelines.json (asip.graph.Graph)
    executor                      phase 1+: runs the graph in topological order; the executor, not the node,
                                  records ran / skipped (docs/PLAN_asip_node_package.md)
    ros2 node info / topic echo   python tools/asip.py node <id> / (phase 1) stage images per pipe
    launch_testing                asip.rules: every rule a small function returning findings

Phase 0 is READ-ONLY: it changes no render. It builds each node's interface from what the app already declares
(tools/pipeline_recipe.py NODES + PIPE_IO, src/node_settings.py) and checks the real graph and code against it.

    python tools/asip.py check [--pipeline NAME] [--target m31] [--json out.json]
    python tools/asip.py nodes
    python tools/asip.py node stretch
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTAL = "ASIP — experimental (Claude)"
