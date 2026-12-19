# siril/

Pipeline code. Everything under here composes into an end-to-end
"raw Seestar subs → conditioned JPG in `photos/`" flow.

Main entry point:

```
python pipeline/pipelines.py <target-id> --preset galaxy
python pipeline/pipelines.py <target-id> --preset nebula
python pipeline/pipelines.py <target-id> --wait-for-usb           # wait for Seestar to finish capturing
python pipeline/pipelines.py <target-id> --skip-copy              # reuse existing subs
```

See `../HANDOFF.md` §4 for the full stage-by-stage explanation of
what conditioning does and why.

## Layout

| Path | Role |
|------|------|
| `pipelines.py` | ★ main entry point — target registry + orchestrator |
| `detect_tree_frames.py` | rejects subs where trees intruded on the field |
| `build_master_dark.py` | median-stacks dark subs into `darks/master_dark_Xs.fits` |
| `presets/` | reusable pipeline templates (`.ssf`, `.py`, `.yaml`) |
| `testing/` | scratch experiments — not production |
| `darks/` | master dark FITS files (per-machine, gitignored) |
| `flats/` | master flat FITS files (per-machine, gitignored) |

## Per-target work dirs (auto-created, gitignored)

Running `pipelines.py m81` creates `siril/m81/` containing `subs/`,
`work_full/`, and `output/`. These are all excluded from git — they're
regenerable from raw subs. Per-target recipes (`M81_RECIPE.md`) ARE
committed and belong at `siril/<id>/<ID>_RECIPE.md`.
