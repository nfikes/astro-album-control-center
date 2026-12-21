"""End-to-end pipeline drivers for the astrophotography workflow.
Replaces the platform-specific .sh scripts under experiments/ with
portable Python callable from any OS.

Each driver takes a target definition (name, RA, Dec, preset) and runs:
  1. Optional: copy raw subs from Seestar USB (config.SEESTAR_USB)
  2. Tree-frame rejection
  3. Siril stack (convert -debayer, register, weighted rej stack)
  4. GraXpert bg-extraction
  5. Full conditioning pipeline via run_galaxy_full.py
  6. Ship to photos/ as conditioned image

Command-line usage:
    python3 pipeline/pipelines.py m81
    python3 pipeline/pipelines.py m20 --preset nebula
    python3 pipeline/pipelines.py ngc7023 --wait-for-usb --preset nebula

Programmatic:
    from siril.pipelines import run_target, TARGETS
    run_target(TARGETS["m81"])
"""
from __future__ import annotations
import argparse
import math
import re
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ── Config import ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
from config import SIRIL_CLI, GRAXPERT, GRAXPERT_GPU, SEESTAR_USB
# this folder's own modules (node_trace, ...) resolve however pipelines is imported: as `pipeline.pipelines` from
# tools/science the folder is not on the path, and Science's runner died on this import from 12-11 (found 12-18)
if str(ROOT / "pipeline") not in sys.path:
    sys.path.append(str(ROOT / "pipeline"))
import node_trace as NT


# Photos the owner denied for an "edge_streak" whose thin stack edge shows along a side, not just in the signature corner:
# their review crop leaves out every visible thin edge (tools/thin_edges.edge_mask). Per photo, because album-wide it
# changed 5 of 31 crops for the worse (12-18). NGC 6791: denied 2026-12-18, the noisy wedge down the right side.
THIN_EDGES_EVERYWHERE = {"ngc6791"}

# ── Target registry ────────────────────────────────────────────────
@dataclass
class Target:
    id: str                          # short slug used for work dirs
    obj_name: str                    # human-readable, e.g. "M 81"
    ra: str                          # HH:MM:SS
    dec: str                         # ±DD:MM:SS
    usb_folder: str                  # Seestar folder name e.g. "M 81_sub"
    preset: str = "galaxy"           # galaxy | nebula | cluster
    ship_stem: str = ""              # base filename in photos/ (blank = obj_name)
    # Extra stash folders holding MORE OF THIS SAME FIELD.
    #
    # The Seestar names a folder after whatever it thinks it slewed to, so
    # one field can arrive under two names on two nights. The Eagle-and-Omega
    # field is the case that forced this: 2026-09-05/07 landed in
    # "NGC 6605_sub" and 2026-09-08/09 in "M 17_sub", solving 0.13 deg apart
    # — the same pointing, deliberately re-shot to go deeper. Left alone the
    # album builds two photographs of one field and neither gets the depth.
    #
    # Listing a folder here makes THIS target its owner: stage_subs reads it
    # too, and the folder's own target keeps only the subs this one does not
    # claim by field proximity. So the deep field gathers everything, and the
    # narrower target is left with whatever genuinely points elsewhere.
    also_folders: tuple[str, ...] = ()
    # How far a sub may point from THE PINNED REFERENCE FRAME and still be
    # stacked, in degrees. 0 = the default rule: stage_subs.SAME_FIELD_DEG
    # (1.0) around the centre of the nearest pointing group.
    #
    # The default is right for a field re-shot on purpose and wrong for a
    # MOSAIC folder. Its pointings sit ~0.45 deg apart and chain into one
    # group, so "1 deg from the group centre" takes tiles that cover a
    # corner of the frame — and a single-frame stack of those has depth
    # ranging 1 -> 117 across the picture. Measuring from the pinned frame's
    # own pointing keeps only the subs that actually cover it.
    field_radius_deg: float = 0.0
    # With field_radius_deg: the fraction of the pinned frame (the pipeline's
    # crop) a sub must COVER to be stacked, predicted from its header by
    # tools/footprint.py. 0 = no coverage test.
    #
    # Distance from the pin is not enough on an alt-az mount. NGC 6604's
    # 53-sub stack of 2026-09-11 took subs that each covered 81-85% of the
    # frame (a night turned 22 deg, a mosaic's neighbouring tiles), every one
    # left its own edge, and the render showed tilted wedges of different
    # depth. A rotation of 5 deg alone costs ~7% of a 2.2 x 3.9 deg frame.
    min_coverage: float = 0.0
    # A telescope-made stack to condition INSTEAD of stacking subs, relative to
    # seestar_stash/ (see master_from_stack). For a field whose framing is the
    # telescope's own mosaic canvas, which no sub shares.
    master_from: str = ""
    # More telescope stacks of the same field, registered onto master_from's
    # canvas by plate solve and averaged in by exposure (master_from_stack).
    # master_from sets the orientation; these add depth where they overlap.
    master_merge: tuple[str, ...] = ()
    # Nights whose own telescope stack is not worth merging — cloud ran through
    # it — but whose individual subs include good ones. Each entry is a stash
    # folder, optionally "@<night>": "NGC 6604_mosaic_sub@20260915". Only subs
    # that pass the cloud check are stacked onto the canvas, one at a time
    # (_merge_clean_subs). The device cannot do this: it stacks a mosaic itself
    # and its export carries the clouded frames with it.
    master_merge_subs: tuple[str, ...] = ()

    def __post_init__(self):
        # 12-21: the night plan's QR sent catalogue ids ("M81"), so the Seestar filed 226 subs under "M81_sub" beside the
        # album's "M 81_sub" (and IC1805_sub, NGC1647_sub's twins). A folder's no-space twin is the same field: read it too.
        have = (self.usb_folder, *self.also_folders)
        twins = tuple(dict.fromkeys(t for t in (re.sub(r"^([A-Za-z]+) (\d)", r"\1\2", fo) for fo in have) if t not in have))
        if twins:
            self.also_folders = tuple(self.also_folders) + twins


TARGETS: dict[str, Target] = {
    "m31":     Target("m31",  "M 31",  "00:42:44", "+41:16:09", "M 31_sub"),
    "m81":     Target("m81",  "M 81",  "09:55:33", "+69:03:55", "M 81_sub"),
    "m56":     Target("m56",  "M 56",  "19:16:36", "+30:11:04", "M 56_sub",       "cluster"),
    "m20":     Target("m20",  "M 20",  "18:02:23", "-23:01:48", "M 20_sub",       "nebula"),
    "m10":     Target("m10",  "M 10",  "16:57:09", "-04:05:58", "NGC 6254_sub",   "cluster"),
    "m16":     Target("m16",  "M 16",  "18:18:48", "-13:47:00", "M 16_sub",       "nebula"),
    "m63":     Target("m63",  "M 63",  "13:15:49", "+42:01:45", "M 63_sub"),
    "ngc7023": Target("ngc7023","NGC 7023","21:01:36","+68:10:10","NGC 7023_sub", "nebula"),
    "ngc6960": Target("ngc6960","NGC 6960","20:45:38","+30:42:30","NGC 6960_sub", "nebula"),
    "ngc7380": Target("ngc7380","NGC 7380","22:47:00","+58:07:54","NGC 7380_sub", "nebula"),

    # ── 2026-08-01 session ────────────────────────────────────────────
    # Coordinates are the ASTAP solve of each Seestar stack, not the
    # catalogue centre — they describe where the scope actually pointed.
    "ic1318b": Target("ic1318b","IC 1318B","20:27:55","+39:56:04","IC 1318B_sub", "nebula"),
    # 2x2 mosaic: solved field is 4.39 x 7.80 deg, exactly double a normal
    # frame on both axes. See the mosaic note under condition().
    "sadr":    Target("sadr",   "Sadr Region","20:20:10","+40:24:13","Sadr_mosaic_sub","nebula"),
    #
    # Open clusters. These use the `cluster` preset because it is the
    # closest class available, but be aware the preset was derived from
    # GLOBULARS (M56, M10) and one of its two premises does not transfer:
    # it skips StarNet on the measurement that 98% of a globular's light
    # stays in the starless layer. An open cluster IS a handful of
    # resolved bright stars, so StarNet would move the subject into the
    # star layer instead. Verify against the H1 gate before trusting a
    # render; at 15 subs these are 2.5 min captures either way.
    "ngc129":  Target("ngc129", "NGC 129", "00:30:11","+60:14:00","NGC 129_sub",  "cluster"),
    "ngc6755": Target("ngc6755","NGC 6755","19:07:54","+04:17:04","NGC 6755_sub", "cluster"),
    "ngc6834": Target("ngc6834","NGC 6834","19:51:58","+29:27:37","NGC 6834_sub", "cluster"),
    "ngc6866": Target("ngc6866","NGC 6866","20:03:57","+44:10:03","NGC 6866_sub", "cluster"),
    "ngc7063": Target("ngc7063","NGC 7063","21:24:27","+36:29:39","NGC 7063_sub", "cluster"),
    "ngc7209": Target("ngc7209","NGC 7209","22:05:00","+46:30:02","NGC 7209_sub", "cluster"),

    # ── 2026-08-04 session ────────────────────────────────────────────
    # Again, coordinates are each frame's own ASTAP solve.
    #
    # NGC 6946 (Caldwell 12, the Fireworks Galaxy) is the night's real
    # target: 90 subs on a 11.4' face-on spiral.
    "ngc6946": Target("ngc6946","NGC 6946","20:35:02","+60:09:30","C 12_sub",     "galaxy"),
    #
    # Planetary nebulae take the GALAXY preset, not the nebula one. The
    # galaxy chain was fitted to "a bright compact object on otherwise
    # empty sky", which is exactly a planetary — NGC 6543 is 0.9 across,
    # about 0.03% of the frame. The nebula preset assumes extended HII
    # whose detail sits low in the histogram; a planetary is the opposite,
    # small and bright. Verify against H1/H2 before trusting either.
    "ngc6543": Target("ngc6543","NGC 6543","17:59:09","+66:38:20","NGC 6543_sub", "galaxy"),
    "ngc6742": Target("ngc6742","NGC 6742","18:59:25","+48:26:08","NGC 6742_sub", "galaxy"),
    #
    # Clusters — six open, one globular (NGC 6712). Same caveat as the
    # 08-01 batch: the preset came from globulars, so for the OPEN ones
    # check the render rather than trusting it.
    "ngc188":  Target("ngc188", "NGC 188", "00:47:23","+85:15:58","NGC 188_sub",  "cluster"),
    "ngc654":  Target("ngc654", "NGC 654", "01:46:26","+61:12:25","NGC 654_sub",  "cluster"),
    "ngc6664": Target("ngc6664","NGC 6664","18:36:39","-07:47:49","NGC 6664_sub", "cluster"),
    "ngc6712": Target("ngc6712","NGC 6712","18:53:03","-08:47:32","NGC 6712_sub", "cluster"),
    "ngc6791": Target("ngc6791","NGC 6791","19:20:10","+37:19:10","NGC 6791_sub", "cluster"),
    "ngc7142": Target("ngc7142","NGC 7142","21:45:20","+65:46:28","NGC 7142_sub", "cluster"),
    "ngc7261": Target("ngc7261","NGC 7261","22:20:15","+58:09:01","NGC 7261_sub", "cluster"),
    # A star field rather than a catalogued deep-sky object; the cluster
    # preset is the closest fit (no extended subject, stars are the frame).
    "omicas":  Target("omicas", "Omicron Cassiopeiae","00:39:03","+48:19:38",
                      "Omicron Cassiopeiae_sub", "cluster"),

    # ── 2026-08-18 session ────────────────────────────────────────────
    # Unlike the two batches above, these coordinates are the OpenNGC
    # catalogue centres, not each frame's ASTAP solve — the stacks had
    # not been solved when the targets were registered. Re-point them at
    # the solve if a render ever lands off-centre.
    #
    # The night's only two real integrations; everything else it caught
    # was 6-15 subs and went into the album as the Seestar's own stack.
    #
    # IC 1848 (the Soul Nebula) is extended HII across most of the frame,
    # which is the case the nebula preset was fitted to.
    "ic1848":  Target("ic1848", "IC 1848", "02:51:11","+60:24:09","IC 1848_sub",  "nebula"),
    # NGC 891 is edge-on, so nearly all of its light sits in a thin lane
    # against empty sky with a hard dust cut down the middle. That is the
    # galaxy preset's home ground, but the dust lane is exactly what an
    # over-eager denoise erases — check it against H1 before trusting it.
    "ngc891":  Target("ngc891", "NGC 891", "02:22:33","+42:20:57","NGC 891_sub",  "galaxy"),

    # ── 2026-08-19/20 session ─────────────────────────────────────────
    # OpenNGC catalogue centres again, not per-frame ASTAP solves.
    #
    # A Sagittarius/Serpens night, low to the south — all four sit below
    # -12 deg, so they were shot through more atmosphere than anything else
    # in the registry and the extinction shows in the blue channel.
    #
    # M 17, the Omega. Extended HII across the frame, which is the case the
    # nebula preset was fitted to.
    "m17":     Target("m17",    "M 17",     "18:20:47","-16:10:18","M 17_sub",     "nebula"),
    # Two open clusters embedded in the same Serpens star-forming complex.
    # Same caveat as every other open cluster here: the cluster preset was
    # derived from GLOBULARS, and an open cluster IS its resolved stars
    # rather than a diffuse subject. Check the render, do not trust it.
    #
    # 2026-09-10 re-shot the field as a ~6 deg mosaic of 53 pointings. The
    # folder is claimed, but only subs within 0.5 deg of the pinned frame
    # are stacked. The pin was re-seeded on 2026-09-11 onto the first LP sub,
    # the frame of the Seestar's own 45-minute stack, which leaves M 16 out
    # of the picture. See field_radius_deg on Target.
    #
    # 2026-09-13: conditioned from the TELESCOPE'S OWN 45.7-minute stack
    # (master_from), as the user asked: "the conditioned photo does not use
    # what the raw stack is using". That stack is drawn on the Seestar's mosaic
    # canvas, 39 deg from every sub, so no pin could give its framing.
    # NEBULA by the owner's override 2026-12-01: "it basically is a nebula if you look at most of the
    # frame" (Sh2-54's hydrogen fills it; dual-band LP data, so the Dual-band bias node applies)
    "ngc6604": Target("ngc6604","NGC 6604","18:18:03","-12:14:35","NGC 6604_sub", "nebula",
                      also_folders=("NGC 6604_mosaic_sub",), field_radius_deg=0.5,
                      min_coverage=0.90,
                      # 2026-09-14, the user: combine both nights, "use the 2 hour
                      # one as the base for the orientation". Tonight's 2 h LP
                      # stack sets the canvas; 09-10's 45.7 min LP stack (0.49 deg
                      # and 7 deg away, 82% overlap) is merged in. 09-10's IRCUT
                      # stack is a different filter and stays out.
                      # 2026-09-15, the user: merge the third night's 1 h 55 m LP stack
                      # onto the same 2-hour canvas (plate solves: 0.16 deg and 4.3 deg
                      # away, 93% of the frame; M 16 stays out).
                      # 2026-09-16: the 09-15 night ran through cloud (59%
                      # transparency, 107 of 310 subs individually rejectable).
                      # Its telescope stack is NOT merged — doing so measured
                      # 64% worse large-scale background — but its clean subs
                      # are, which the user approved after comparing renders:
                      # 109 subs, 30 min of effective exposure, noise 0.953x,
                      # star flux and background unchanged.
                      master_from="NGC 6604_mosaic/Stacked_362_mosaic_NGC 6604_20.0s_LP_20260914-000811.fit",
                      master_merge=("NGC 6604_mosaic/Stacked_137_mosaic_NGC 6604_20.0s_LP_20260910-233547.fit",
                                    "NGC 6604_mosaic/Stacked_344_mosaic_NGC 6604_20.0s_LP_20260914-235603.fit"),
                      master_merge_subs=("NGC 6604_mosaic_sub@20260915",)),
    # Named for the 6.3' open cluster nearest the frame centre (0.8 deg),
    # which is not what the picture is of: M 16 and M 17 sit 1.20 deg out on
    # either side. "M 17_sub" is the same field re-shot on 09-08/09 — see
    # also_folders on Target.
    # NEBULA, not cluster — the class follows the PICTURE, not the catalogue.
    #
    # NGC 6605 is an open cluster and the class was taken from it, because it
    # is the catalogue object nearest the frame centre. It is not what the
    # frame is of: this is the Eagle (M 16) and the Omega (M 17), two HII
    # regions, and data/families.json already says as much — "filed under
    # NGC 6605 only because that is the catalogue object nearest the centre,
    # which is not what the picture is of".
    #
    # The cost of the wrong class is exactly what was reported by eye on
    # 2026-09-23: the Omega's core reading blown out. The cluster preset runs
    # `--finish minimal`, so NO tone solver runs at all, and it omits
    # `--subject-target 0.30`, which the nebula class exists for — "HII detail
    # sits lower in the histogram than a bulge, so the fixed curve compresses
    # it". It also denoises at 0.60 against the nebula's 0.40, justified there
    # by "no fine structure to protect that is not a star", which is false of
    # a nebula's filaments.
    "ngc6605": Target("ngc6605","NGC 6605","18:16:22","-15:00:55","NGC 6605_sub", "nebula",
                      also_folders=("M 17_sub",)),
    # Barnard's Galaxy — an irregular dwarf, and the one target here that is
    # genuinely low surface brightness. Already in the album as a Seestar
    # stack from 2026-08-18; tonight's 60 subs make it conditionable, and
    # because it is a re-shot the two nights must be stacked TOGETHER.
    "ngc6822": Target("ngc6822","NGC 6822","19:44:58","-14:48:12","NGC 6822_sub", "galaxy"),

    # ── 2026-08-20/21 session ─────────────────────────────────────────
    # The Lagoon at 238 subs is the deepest single-target capture in the
    # album after M 31.
    "m8":      Target("m8",     "M 8",      "18:03:41","-24:22:49","M 8_sub",      "nebula"),
    # M 24 is the Small Sagittarius Star Cloud (IC 4715) — a stellar
    # association, not a nebula, so it takes the CLUSTER preset: the stars
    # ARE the subject, which is the one premise of that preset that
    # genuinely transfers (skip-starnet keeps them out of the star layer).
    # Shot as an 8-tile mosaic; `deposit_inventory` lists the tiles.
    "m24":     Target("m24",    "M 24",     "18:16:56","-18:30:52","M 24_mosaic_sub","cluster"),

    # ── 2026-08-22/23 session ──────────────────────────────
    # A wide double star rather than a catalogued deep-sky object, so it
    # takes the CLUSTER preset for the same reason Omicron Cassiopeiae
    # does: there is no extended subject and the stars are the frame.
    #
    # These coordinates are the MOUNT's pointing out of the sub headers
    # (286.450005, -36.038056), not the catalogue centre — they sit about
    # a degree north of Gamma CrA proper, and the frames are where the
    # frames are, which is what a platesolve hint wants.
    #
    # Dec -36 is the furthest south anything in this album has been shot
    # from here; it never clears far off the horizon, so read H1/H2 as
    # acquisition before reaching for a recipe.
    "gammacra": Target("gammacra", "Gamma Coronae Australis",
                       "19:05:48", "-36:02:17",
                       "Gamma Coronae Australis_sub", "cluster"),

    # ── 2026-08-23/24 session ──────────────────────────────
    # The one deep target of a cloudy night: 61 subs and the only one that
    # held transparency throughout (star count within 1.05x across the run,
    # sky 1205 against 3300-4900 for the targets shot low in Sagittarius).
    #
    # A planetary nebula, so the NEBULA preset — but note it is a small,
    # high-surface-brightness ring about 1.8 arcmin across, not an extended
    # faint field, which is what that preset was fitted on.
    #
    # Coordinates are the MOUNT's pointing from the sub headers
    # (289.937505, +6.647222), per the convention above.
    "ngc6781": Target("ngc6781", "NGC 6781", "19:19:45", "+06:38:50",
                      "NGC 6781_sub", "nebula"),

    # Re-shot: 15 subs on 2026-08-22 plus 9 on 2026-08-23, stacked together
    # rather than conditioning tonight's 9 alone. Ships with --stack-preview
    # because the stack spans two nights and the compare slider would
    # otherwise credit conditioning with the extra frames.
    "ngc6229": Target("ngc6229", "NGC 6229", "16:47:56", "+47:28:16",
                      "NGC 6229_sub", "cluster"),

    # ── 2026-08-24 session ─────────────────────────────────
    # A Sagittarius/Ophiuchus run, all of it low in the south. Coordinates
    # are the MOUNT's pointing from the sub headers, per the convention
    # above.
    #
    # Re-shot: 18 subs on 2026-08-23 plus 30 on 2026-08-24, stacked
    # together rather than conditioning tonight's 30 alone — the album
    # already holds the 08-23 raw stack. Ships with --stack-preview
    # because the stack spans two nights.
    "ocl1039": Target("ocl1039", "OCl 1039", "17:50:40", "-28:20:03",
                      "OCl 1039_sub", "cluster"),

    # Part of the Rho Ophiuchi complex: a reflection nebula around 22 Sco,
    # so the NEBULA preset. Broad and low in surface brightness, and shot
    # at Dec -25 — expect H1/H2 to read as acquisition, not processing.
    "ic4605":  Target("ic4605",  "IC 4605",  "16:29:20", "-25:47:24",
                      "IC 4605_sub", "nebula"),

    # A globular, so the CLUSTER preset for the same reason M 56 and
    # NGC 6229 take it: the stars are the subject and skip-starnet keeps
    # them out of the star layer.
    "m62":     Target("m62",     "M 62",     "17:02:35", "-30:13:24",
                      "M 62_sub",   "cluster"),

    # ── 2026-08-29 session ─────────────────────
    # IC 4604, the rho Ophiuchi reflection nebula — the sibling of the
    # IC 4605 entry above, same complex, same NEBULA preset.
    #
    # KEPT FOR THE RECORD; NOTHING CONDITIONED SHIPS FROM IT YET. Two
    # separate faults, and they compound:
    #
    #  1. `usb_folder` cannot be trusted here. "IC 4604_sub" holds TWO
    #     pointings 1.55 deg apart — 18 subs on 08-24 centred on the
    #     nebula, 29 on 08-29 sitting 1.55 deg south of it — overlapping
    #     by only 43%. deposit_inventory flags it and says to use the
    #     current pointing alone. So siril/ic4604/subs was populated by
    #     hand with the 08-29 frames and this target is always run
    #     --skip-copy. Stacking the folder would register two largely
    #     different fields together.
    #  2. The 08-29 pointing alone is 29 subs / 9.7 min, and it conditions
    #     badly. Measured 2026-08-29, both ways from the same bgext master:
    #       preset  — 19 pass / 0 warn / 1 FAIL   (F4 chroma noise 2.593)
    #       derived — 18 pass / 2 warn / 0 fail   (F4 1.757, B1a 0.0991)
    #     The derived recipe really does fix the F4 failure the preset
    #     leaves — the first target where it beats the preset, and it fits
    #     the rule, because F4 is a COLOUR fault and that is what the
    #     recipe is for. But both renders carry heavy horizontal banding
    #     and a magenta light-pollution band along the bottom edge that no
    #     conditioning knob reaches, and the nebula itself sits at
    #     fractional (0.755, 0.141) — in a corner — because of fault 1.
    #     IC 4604 therefore shipped as the Seestar's own 29-sub stack.
    #
    # To finish this target: re-shoot on the 08-24 pointing, where the
    # nebula is centred at (0.485, 0.505), and stack those nights together.
    "ic4604":  Target("ic4604",  "IC 4604",  "16:27:44", "-25:00:16",
                      "IC 4604_sub", "nebula"),

    # ── 2026-09-02 session ────────────────────────────────────────────
    # RE-SHOT. 30 subs at 10 s on 2026-07-31, 15 more at 20 s tonight —
    # 45 subs but only 600 s, NOT the 15.0 min `deposit_inventory` reports.
    # That figure is tonight's 20 s exposure times the CUMULATIVE count, the
    # mixed-exposure blind spot the deposit doc warns about; here it is 50%
    # high. The album currently holds only the raw 07-31 Seestar export, so
    # conditioning the merged set is a promotion, not a demotion.
    "ngc6802": Target("ngc6802", "NGC 6802", "19:27:51", "+20:25:16",
                      "NGC 6802_sub", "cluster"),

    # ── 2026-09-21: objects that qualified and had no target ──────────
    # Galaxy, nebula (including supernova remnants and planetaries),
    # clusters and starfields "earn a condition". These 21 had frames in
    # the archive and no Target, so nothing could ever stack them. The
    # preset is read from the catalogue type, which is the same mapping
    # the targets above follow.
    "ic10": Target("ic10", "IC 10", "00:20:17.34", "+59:18:13.6",
                     "IC 10_sub", "galaxy"),   # Galaxy, 30 subs
    "ic1287": Target("ic1287", "IC 1287", "18:31:25.68", "-10:47:44.9",
                     "IC 1287_sub", "nebula"),   # Reflection Nebula, 338 subs
    "ic166": Target("ic166", "IC 166", "01:52:23.81", "+61:51:09.4",
                     "IC 166_sub", "cluster"),   # Open Cluster, 31 subs
    "m11": Target("m11", "M 11", "18:51:06.12", "-06:16:18.1",
                     "M 11_sub", "cluster"),   # Open Cluster, 15 subs
    "ngc281": Target("ngc281", "NGC 281", "00:52:48.00", "+56:37:32.2",
                     "NGC 281_sub", "nebula",   # Emission Nebula, 14 subs
                     # 12-12: the telescope named tonight's 222 LP subs "NGC 281W" (pointed 0:54:06 +56:33:46,
                     # 11' from the 14 old ones) -- the same Pacman field
                     also_folders=("NGC 281W_sub",)),
    "ngc4236": Target("ngc4236", "NGC 4236", "12:16:42.13", "+69:27:45.3",
                     "NGC 4236_sub", "galaxy"),   # Galaxy, 30 subs
    "ngc6383": Target("ngc6383", "NGC 6383", "17:34:48.00", "-32:34:00.0",
                     "NGC 6383_sub", "cluster"),   # Open Cluster, 30 subs
    "ngc6539": Target("ngc6539", "NGC6539", "18:06:19.01", "-07:34:00.1",
                     "NGC 6539_sub", "cluster"),   # Globular Cluster, 12 subs
    "ngc6624": Target("ngc6624", "NGC 6624", "18:23:57.48", "-30:16:54.1",
                     "NGC 6624_sub", "cluster"),   # Globular Cluster, 82 subs
    "ngc6645": Target("ngc6645", "NGC 6645", "18:32:37.90", "-16:53:02.0",
                     "NGC 6645_sub", "cluster"),   # Open Cluster, 16 subs
    "ngc6683": Target("ngc6683", "NGC 6683", "18:42:13.97", "-06:12:44.1",
                     "NGC 6683_sub", "cluster"),   # Open Cluster, 12 subs
    "ngc6743": Target("ngc6743", "NGC 6743", "19:01:20.68", "+29:16:38.9",
                     "NGC 6743_sub", "cluster"),   # Open Cluster, 15 subs
    "ngc6811": Target("ngc6811", "NGC 6811", "19:37:17.90", "+46:23:19.8",
                     "NGC 6811_sub", "cluster"),   # Open Cluster, 30 subs
    "ngc6819": Target("ngc6819", "NGC 6819", "19:41:18.10", "+40:11:12.3",
                     "NGC 6819_sub", "cluster"),   # Open Cluster, 15 subs
    "ngc6823": Target("ngc6823", "NGC 6823", "19:43:09.88", "+23:17:59.8",
                     "NGC 6823_sub", "nebula"),   # Cluster + Nebula, 15 subs
    "ngc6940": Target("ngc6940", "NGC 6940", "20:34:26.69", "+28:16:57.8",
                     "NGC 6940_sub", "cluster"),   # Open Cluster, 18 subs
    "ngc7160": Target("ngc7160", "NGC 7160", "21:53:40.27", "+62:36:11.9",
                     "NGC 7160_sub", "cluster"),   # Open Cluster, 30 subs
    "ngc7331": Target("ngc7331", "NGC 7331", "22:37:05.16", "+34:24:55.1",
                     "NGC 7331_sub", "galaxy"),   # Galaxy, 30 subs
    "ngc7789": Target("ngc7789", "NGC 7789", "23:57:54.00", "+56:43:00.1",
                     "NGC 7789_sub", "cluster"),   # Open Cluster, 15 subs
    "ngc884": Target("ngc884", "NGC 884", "02:22:23.88", "+57:08:60.0",
                     "NGC 884_sub", "cluster"),   # Open Cluster, 15 subs
    "tr34": Target("tr34", "TR34", "18:41:12.98", "-09:22:59.9",
                     "Trumpler 34_sub", "cluster"),   # Open Cluster, 13 subs


    # -- 2026-09-21, second pass: the thin ones -------------------------
    # Same eligibility rule as the pass above -- galaxy, nebula,
    # cluster, starfield -- with the sub floor dropped from 10 to 3.
    # The floor was mine and not the album's: what earns a condition
    # is what the object IS. These hold 3 to 9 subs, a minute or two
    # each, so their rejection statistics are weak and each render has
    # to be looked at against the telescope's own stack of the same
    # frames before it ships.
    "ic4592": Target("ic4592", "IC 4592", "16:11:58.67", "-19:27:16.8",
                     "IC 4592_sub", "nebula"),   # Reflection Nebula, 7 subs
    "ic4756": Target("ic4756", "IC 4756", "18:38:51.50", "+05:27:43.8",
                     "IC 4756_sub", "cluster"),   # Open Cluster, 3 subs
    "m22": Target("m22", "M 22", "18:36:24.12", "-23:54:16.9",
                     "M 22_sub", "cluster"),   # Globular Cluster, 9 subs
    "m25": Target("m25", "M 25", "18:31:40.08", "-19:15:00.0",
                     "M 25_sub", "cluster",
                     also_folders=("IC 4725_sub",)),   # Open Cluster, 4+14 subs
    "m39": Target("m39", "M 39", "21:32:06.00", "+48:25:59.9",
                     "M 39_sub", "cluster"),   # Open Cluster, 6 subs
    "m75": Target("m75", "M 75", "20:06:03.96", "-21:55:19.9",
                     "M 75_sub", "cluster"),   # Globular Cluster, 7 subs
    "ngc185": Target("ngc185", "NGC 185", "00:38:57.98", "+48:20:14.6",
                     "NGC 185_sub", "galaxy"),   # Galaxy, 9 subs
    "ngc457": Target("ngc457", "NGC 457", "01:19:36.12", "+58:21:00.0",
                     "NGC 457_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc6401": Target("ngc6401", "NGC 6401", "17:38:36.92", "-23:54:31.6",
                     "NGC 6401_sub", "cluster"),   # Globular Cluster, 6 subs
    "ngc6440": Target("ngc6440", "NGC 6440", "17:48:52.67", "-20:21:34.5",
                     "NGC 6440_sub", "cluster"),   # Globular Cluster, 6 subs
    "ngc6469": Target("ngc6469", "NGC 6469", "17:53:12.12", "-22:16:30.4",
                     "NGC 6469_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc6503": Target("ngc6503", "NGC 6503", "17:49:27.12", "+70:08:39.1",
                     "NGC 6503_sub", "galaxy"),   # Galaxy, 5 subs
    "ngc6535": Target("ngc6535", "NGC 6535", "18:03:50.69", "-00:17:48.9",
                     "NGC 6535_sub", "cluster"),   # Globular Cluster, 9 subs
    "ngc6625": Target("ngc6625", "NGC 6625", "18:22:47.32", "-11:57:18.0",
                     "NGC 6625_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc663": Target("ngc663", "NGC 663", "01:46:12.00", "+61:15:00.0",
                     "NGC 663_sub", "cluster"),   # Open Cluster, 9 subs
    "ngc6633": Target("ngc6633", "NGC 6633", "18:27:15.23", "+06:30:29.6",
                     "NGC 6633_sub", "cluster"),   # Open Cluster, 9 subs
    "ngc6642": Target("ngc6642", "NGC 6642", "18:31:54.23", "-23:28:34.1",
                     "NGC 6642_sub", "cluster"),   # Globular Cluster, 6 subs
    "ngc6704": Target("ngc6704", "NGC 6704", "18:50:45.78", "-05:12:19.5",
                     "NGC 6704_sub", "cluster"),   # Open Cluster, 9 subs
    "ngc6716": Target("ngc6716", "NGC 6716", "18:54:34.38", "-19:54:03.9",
                     "NGC 6716_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc6738": Target("ngc6738", "NGC 6738", "19:01:21.58", "+11:36:56.2",
                     "NGC 6738_sub", "cluster"),   # Stellar Association, 6 subs
    "ngc6760": Target("ngc6760", "NGC 6760", "19:11:12.05", "+01:01:49.7",
                     "NGC 6760_sub", "cluster"),   # Globular Cluster, 9 subs
    "ngc7039": Target("ngc7039", "NGC 7039", "21:10:47.78", "+45:37:18.5",
                     "NGC 7039_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc7082": Target("ngc7082", "NGC 7082", "21:29:17.74", "+47:07:34.6",
                     "NGC 7082_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc7686": Target("ngc7686", "NGC 7686", "23:30:07.38", "+49:08:02.8",
                     "NGC 7686_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc869": Target("ngc869", "NGC 869", "02:20:12.12", "+57:07:59.9",
                     "NGC 869_sub", "cluster"),   # Open Cluster, 9 subs

    # ── 2026-10-07: the deposit's first-time objects ─────────────────
    # Drafted by tools/untargeted_objects.py from the catalogue. NGC 7089
    # is M 2, so its folder joins m2 rather than making a duplicate.
    "ic1712": Target("ic1712", "IC 1712", "01:31:20.75", "-06:52:05.0",
                     "IC 1712_sub", "galaxy"),   # Galaxy, 15 subs
    "m2": Target("m2", "M 2", "21:33:27.00", "-00:49:23.9",
                     "M 2_sub", "cluster",
                     also_folders=("NGC 7089_sub",)),   # Globular Cluster, 9+6 subs
    "ngc246": Target("ngc246", "NGC 246", "00:47:03.37", "-11:52:19.0",
                     "NGC 246_sub", "nebula"),   # Planetary Nebula, 15 subs
    "ngc247": Target("ngc247", "NGC 247", "00:47:08.56", "-20:45:37.4",
                     "NGC 247_sub", "galaxy"),   # Galaxy, 15 subs
    "ngc24": Target("ngc24", "NGC 24", "00:09:56.56", "-24:57:47.3",
                     "NGC 24_sub", "galaxy"),   # Galaxy, 15 subs
    # ── 2026-10-30 drop (deposited 2026-11-01): first-time objects ───────
    # Drafted by tools/untargeted_objects.py; M 45 is not in its catalogue,
    # so its entry is by hand (the Pleiades, an open cluster).
    "m33": Target("m33", "M 33", "01:33:50.90", "+30:39:36.8",
                     "M 33_sub", "galaxy"),   # Galaxy, 60 subs
    "m42": Target("m42", "M 42", "05:35:16.48", "-05:23:22.8",
                     "M 42_sub", "nebula"),   # Cluster + Nebula, 185 subs
    "m45": Target("m45", "M 45", "03:47:24.00", "+24:07:00.0",
                     "M 45_sub", "nebula"),    # Open Cluster (Pleiades), 177 subs.
                     # NEBULA by the owner's override 2026-11-30: "Pleiades is a nebula so it
                     # should go through the nebula part of the pipeline to help stretch out
                     # nebula to be visible" (reflection nebula; red-excess 3.1 noise units)
    "ngc1055": Target("ngc1055", "NGC 1055", "02:41:45.24", "+00:26:35.4",
                     "NGC 1055_sub", "galaxy"),   # Galaxy, 23 subs
    "ngc1365": Target("ngc1365", "NGC 1365", "03:33:36.36", "-36:08:25.4",
                     "NGC 1365_sub", "galaxy"),   # Galaxy, 4 subs
    "ngc288": Target("ngc288", "NGC 288", "00:52:47.46", "-26:35:23.6",
                     "NGC 288_sub", "cluster"),   # Globular Cluster, 15 subs
    "ngc6218": Target("ngc6218", "NGC 6218", "16:47:14.53", "-01:56:52.2",
                     "NGC 6218_sub", "cluster"),   # Globular Cluster, 30 subs
    "ngc6494": Target("ngc6494", "NGC 6494", "17:57:04.79", "-18:59:07.2",
                     "NGC 6494_sub", "cluster"),   # Open Cluster, 21 subs
    "ngc6694": Target("ngc6694", "NGC 6694", "18:45:18.65", "-09:23:01.0",
                     "NGC 6694_sub", "cluster"),   # Open Cluster, 6 subs
    "ngc6913": Target("ngc6913", "NGC 6913", "20:23:57.77", "+38:30:27.6",
                     "NGC 6913_sub", "cluster"),   # Open Cluster, 15 subs
    "ngc7078": Target("ngc7078", "NGC 7078", "21:29:58.38", "+12:10:00.6",
                     "NGC 7078_sub", "cluster"),   # Globular Cluster, 9 subs
    "ngc7293": Target("ngc7293", "NGC 7293", "22:29:38.58", "-20:50:14.4",
                     "NGC 7293_sub", "nebula"),   # Planetary Nebula, 1336 subs
    "ngc7793": Target("ngc7793", "NGC 7793", "23:57:49.82", "-32:35:27.7",
                     "NGC 7793_sub", "galaxy"),   # Galaxy, 2 subs
    # ── 2026-11-23 drop (deposited 2026-11-24): first-time objects ───────
    # NGC 253 drafted by tools/untargeted_objects.py. NGC 520 is not in its
    # catalogue (an interacting galaxy pair); position by hand, and it falls
    # at pixel (1022, 1884) of the telescope's own 2160x3840 stack, i.e. dead
    # centre. Its folder also holds 9 "Magnitude_..." frames: same field,
    # exposure and filter, IMAGETYP Light, so they stack with the 39 lights.
    # Coverage-gated since 2026-11-25: one 11-04 sub, turned against the 11-23 night,
    # became the reference through a stale numeric pin and left magenta, half-covered
    # edges. Only subs covering >= 90% of the named pin's frame are stacked.
    "ngc253": Target("ngc253", "NGC 253", "00:47:33.11", "-25:17:17.6",
                     "NGC 253_sub", "galaxy", field_radius_deg=0.5,
                     min_coverage=0.90),   # Galaxy, 15 subs
    "ngc520": Target("ngc520", "NGC 520", "01:24:35.07", "+03:47:32.7",
                     "NGC 520_sub", "galaxy"),   # Galaxy pair, 48 subs
    # The telescope called this pointing "Unknown"; its plate solve puts
    # NGC 300 (the Sculptor Pinwheel) inside the frame, 1.3 deg from the
    # centre. Unknown_sub holds six unrelated fields from July-October too,
    # so the field is measured from a NAMED pin on tonight's subs and only
    # the 6 subs within 0.5 deg of it are stacked.
    "ngc300": Target("ngc300", "NGC 300", "00:54:53.48", "-37:41:03.8",
                     "Unknown_sub", "galaxy", field_radius_deg=0.5),   # Galaxy, 6 subs
    # ── 2026-11-24 night (deposited 2026-11-25): first-time object, the owner's
    # pick. Drafted by tools/untargeted_objects.py (OpenNGC position).
    "m27": Target("m27", "M 27", "19:59:36.38", "+22:43:15.7",
                  "M 27_sub", "nebula"),   # Planetary Nebula (Dumbbell), 91 subs
    # The Witch Head Nebula, identified by the owner in that night's "Unknown"
    # pointing at 01:07-01:41 (60 subs). The plate solve puts IC 2118's catalogued
    # centre at the frame's edge and its bright head well inside; Rigel lies ~900 px
    # outside. Unknown_sub also holds NGC 300 and unrelated fields, so as for NGC 300
    # the field is measured from a NAMED pin (choose_pin) within 0.5 deg. Not in
    # OpenNGC's magnitude-limited list: position by hand (catalog.json IC2118).
    # Owner 2026-12-08: "Psi Eridani is basically just the witch head nebula with a slightly different
    # framing." Its pointing (76.33, -7.45) is 0.70 deg from this master's centre, ~75% overlap, IRCUT
    # like the Unknown subs, so the radius reaches it (0.5 -> 0.8); the stack's coverage-step hold-out
    # decides frame by frame. IC 2118 is CONFIRMED: a re-stack is a TO-RATE, never the banked copy.
    "ic2118": Target("ic2118", "IC 2118", "05:02:00.00", "-07:54:00.0",
                     "Unknown_sub", "nebula", also_folders=("Psi Eridani_sub",),
                     field_radius_deg=0.8),   # Reflection Nebula, 60 + 36 subs
    # The Horsehead field (owner, 2026-11-25): IC 434 with Alnitak and the Flame Nebula.
    # Drafted by tools/untargeted_objects.py once "HII Region" counted as a nebula.
    "ic434": Target("ic434", "IC 434", "05:41:00.89", "-02:27:13.6",
                    "IC 434_sub", "nebula"),   # HII Region (Horsehead), 40 subs
    # The 2026-11-28/29 deposit's new objects (owner 2026-11-29: "Yes for the new targets"); lines
    # drafted by tools/untargeted_objects.py. NGC 2244 from its subs' own pointing (the catalogue does
    # not know "NGC 2244 Satellite Cluster"): RA 98.3042, Dec +4.955, in the Rosette, so a nebula.
    "ngc6871": Target("ngc6871", "NGC 6871", "20:05:59.42", "+35:46:38.1",
                      "NGC 6871_sub", "nebula"),    # Open Cluster, 264 subs (on the signature list).
                      # NEBULA by the owner's override 2026-11-30: "I know there is a bunch of
                      # nebula in that region" (Cygnus H-alpha, the Tulip). The cluster class's
                      # fixed curve never runs the tone solve; measured red-excess 2.2 noise
                      # units vs 0.3-0.6 for plain star fields (scratchpad neb_survey.py)
    "m74": Target("m74", "M 74", "01:36:41.76", "+15:47:01.2",
                  "M 74_sub", "galaxy"),   # Galaxy (Phantom Galaxy), 70 subs
    "ngc7000": Target("ngc7000", "NGC 7000", "20:59:17.12", "+44:31:43.6",
                      "NGC 7000_sub", "nebula"),   # HII Region (North America Nebula), 46 subs
    "ngc2244": Target("ngc2244", "NGC 2244", "06:33:13.00", "+04:57:18.0",
                      "NGC 2244 Satellite Cluster_sub", "nebula"),   # Rosette field, 11 subs (thin)
    # owner 2026-12-11: "some new ones like the christmas tree or rosette nebula need to be in ASIP 3 so I can check
    # them even though I think they don't have a milestone". The Christmas Tree's subs sat in the stash as
    # "NGC 2264_sub" with no target, so Condition never staged them. Pointing from the subs' own RA/DEC header.
    "ngc2264": Target("ngc2264", "NGC 2264", "06:42:32.00", "+09:51:56.0",
                      "NGC 2264_sub", "nebula"),   # Christmas Tree Cluster + Cone Nebula, 37 IRCUT subs (12-07)
    # owner 2026-12-12: "since new subs came in tonight I also expect ... new images to fall under the normal review
    # using ASIP 3". First nights of these fields; pointing from the subs' own RA/DEC header, class from the app's
    # inventory (open clusters).
    "m35": Target("m35", "M 35", "06:10:43.00", "+24:19:54.0",
                  "M 35_sub", "cluster",
                  also_folders=("M35_sub",)),   # Open Cluster, 197 + 47 IRCUT subs (12-11, 12-16; the telescope also filed it as "M35")
    # The telescope filed these subs under "M 46", but the photo is M 47: ASTAP puts M 47 near the centre and M 46 off the
    # left edge (12-12 pin). Owner 2026-12-14: "M46 isn't even in frame so M47 is a better name." The id and the folder keep
    # the telescope's name; a real M 46 (11-29: 18 subs point at it) needs a target and a pin of its own.
    "m46": Target("m46", "M 47", "07:38:26.00", "-14:33:50.0",
                  "M 46_sub", "cluster"),   # Open Cluster (+ NGC 2423), 83 IRCUT subs (11-29, 12-12)
    "ngc752": Target("ngc752", "NGC 752", "01:59:34.00", "+37:57:25.0",
                     "NGC 752_sub", "cluster"),   # Open Cluster, 147 IRCUT subs (12-11)
    # owner 2026-12-17: "is that Ghost of Cassiopeia picture done rendering through ASIP 3? I assume it was collected through
    # the deposit." and "Gamma Cassiopeiae should have been stacked with the IC63 one because they are basically the same
    # target." First night of both (12-16); the Gamma Cas subs point 1.5' from the IC 63 ones, both through LP. M 67's
    # first night too. Pointing from the subs' own RA/DEC header.
    "ic63": Target("ic63", "IC 63", "00:58:26.00", "+60:52:31.0",
                   "IC 63_sub", "nebula",
                   also_folders=("Gamma Cassiopeiae_sub",)),   # Ghost of Cassiopeia (HII Region), 124 + 10 LP subs (12-16)
    "m67": Target("m67", "M 67", "08:52:49.00", "+11:42:55.0",
                  "M67_sub", "cluster"),   # Open Cluster, 163 IRCUT subs (12-16)
}


# ── Helpers ────────────────────────────────────────────────────────
def _run(cmd: list, timeout: int = 3600, cwd: Path | None = None) -> None:
    """Run a subprocess, stream output, raise on non-zero.

    It now really does stream. This used `capture_output=True`, which is
    fully buffered — so a Siril or GraXpert stage that takes four minutes
    printed nothing at all until it finished, and the only visible sign of
    life was the `$ ...` line above. Piped into a log or a progress panel
    that is indistinguishable from a hang, which is exactly the ambiguity
    tools/run_watched.py's idle timer would then act on.

    Output is echoed live AND kept, because the failure path below wants the
    tail and a stream cannot be rewound.
    """
    print(f"  $ {' '.join(str(c)[:80] for c in cmd[:3])}...", flush=True)
    # encoding pinned: Windows consoles default to cp1252, which crashes the
    # stdout reader thread on Siril's non-ASCII progress output
    tail: list[str] = []
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1,
                            # no console window per tool: from the app each Siril / GraXpert / StarNet run opened
                            # one, which woke the owner's sleeping screen (2026-12-01)
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for line in proc.stdout:                      # type: ignore[union-attr]
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
            if len(tail) > 400:                       # bounded, not unbounded
                del tail[:200]
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    if rc != 0:
        print("".join(tail)[-1600:] or "(no output)")
        raise RuntimeError(f"Command failed (rc={rc}): {cmd[0]}")


def _local_dir(t: Target) -> Path:
    return ROOT / "siril" / t.id


def _sub_count(folder: Path) -> int:
    return len(list(folder.glob("*.fit")))


def wait_for_capture(t: Target, stability_secs: int = 180, poll_secs: int = 60) -> None:
    """Wait until USB sub count stops growing for `stability_secs`."""
    usb = SEESTAR_USB / t.usb_folder
    if not usb.exists():
        raise RuntimeError(f"USB folder not found: {usb}. Check SEESTAR_USB env var.")
    print(f"→ waiting for capture on {usb} to stabilise ({stability_secs}s window)")
    prev = -1
    stable_since = 0.0
    while True:
        cur = _sub_count(usb)
        now = time.time()
        if cur != prev:
            print(f"  [{time.strftime('%H:%M:%S')}] {cur} subs (delta from {prev})")
            stable_since = now
            prev = cur
        elif now - stable_since >= stability_secs:
            print(f"→ stable at {cur} subs")
            return
        else:
            print(f"  [{time.strftime('%H:%M:%S')}] {cur} subs (stable "
                  f"{int(now - stable_since)}/{stability_secs}s)")
        time.sleep(poll_secs)


def copy_subs(t: Target) -> Path:
    """rsync-equivalent copy of .fit files from USB → siril/<target>/subs/."""
    src = SEESTAR_USB / t.usb_folder
    dst = _local_dir(t) / "subs"
    dst.mkdir(parents=True, exist_ok=True)
    print(f"→ copying {_sub_count(src)} subs from {src} → {dst}")
    for f in src.glob("*.fit"):
        target = dst / f.name
        if target.exists() and target.stat().st_size == f.stat().st_size:
            continue                                    # skip identical
        shutil.copy2(f, target)
    print(f"  done: {_sub_count(dst)} local subs")
    return dst


def detect_and_reject_trees(subs_dir: Path) -> None:
    """Run detect_tree_frames.py to move tree-contaminated frames to
    subs/rejected_tree/. No-op if the script isn't present."""
    script = ROOT / "pipeline" / "detect_tree_frames.py"
    if not script.exists():
        print("  (detect_tree_frames.py missing — skipping tree pass)")
        return
    print("→ tree-frame detection")
    _run([sys.executable, str(script), str(subs_dir)], timeout=600)


def detect_and_reject_clouds(t: Target, subs_dir: Path) -> int:
    """Move cloud- and haze-struck subs out of subs_dir before they are stacked.

    Referenced against every night of this target in the STASH, not against
    this night's own best frames. A uniformly hazy night has a hazy reference
    and so rejects nothing: on 2026-09-14 the old single-night test rejected
    1 frame of 359 on a mosaic the observer called riddled with cloud, and 0 of
    221 on a Cygnus Loop night measured 24% down. See
    pipeline/detect_cloud_frames.py for the measurement and the numbers.

    Frames whose tile has no other night are kept and reported, never called
    clean. The verdict is written next to the master as <id>_cloud.json so the
    night's report can quote it.
    """
    script = ROOT / "pipeline" / "detect_cloud_frames.py"
    if not script.exists():
        print("  (detect_cloud_frames.py missing — skipping cloud pass)")
        return
    refs: list[str] = []
    for folder in (t.usb_folder, *(getattr(t, "also_folders", ()) or ())):
        d = ROOT / "seestar_stash" / folder
        if d.is_dir():
            refs += ["--ref-dir", str(d)]
    out = _local_dir(t) / "output"
    out.mkdir(parents=True, exist_ok=True)
    # The pinned reference frame is never rejected: _pinned_ref(strict=True)
    # refuses to stack when the named file is gone, so a cloudy night would
    # break the target rather than thin it.
    keep: list[str] = []
    ref_file = _ref_file(t)
    if ref_file.exists():
        raw = ref_file.read_text(encoding="utf-8").split("#")[0].strip()
        if raw and not raw.isdigit():
            keep = ["--keep", raw]
    print("→ cloud-frame detection")
    # --restore re-judges what earlier runs held back, so a corrected test puts
    # good frames back instead of stranding them in discard/.
    verdict_path = out / f"{t.id}_cloud.json"
    _run([sys.executable, str(script), str(subs_dir), *refs, *keep, "--apply",
          "--restore", "--quiet", "--json", str(verdict_path)],
         timeout=7200)

    # How many frames were KEPT but flagged as light cloud. The caller turns
    # this into a per-frame background extraction over the sequence; heavy
    # cloud has already been moved to discard/ by --apply.
    try:
        v = json.loads(verdict_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    names = v.get("rescued")
    if isinstance(names, list):
        rescued = len(names)
    else:
        # A verdict written before this existed carries only the per-night
        # summary. Counting from there keeps an old run readable rather
        # than silently reporting nothing to do.
        rescued = sum((n or {}).get("rescued") or 0
                      for n in (v.get("nights") or {}).values())
    if rescued:
        print(f"  {rescued} frame(s) kept despite light cloud — their "
              f"background will be extracted before registration")
    return rescued


def _harvest_held(t: Target, subs_dir: Path) -> int:
    """Move every sub an earlier cloud pass held back (disposal/discarded_subs/<id>/) into the
    staged subs again; the cloud-weighted stack decides how much each part of it counts.
    Returns 0: no frame needs Siril's per-frame sky (the weighted stack removes each frame's own)."""
    import detect_cloud_frames as _C
    held = _C.held_dir(subs_dir)
    n = 0
    if held.is_dir():
        for f in sorted(held.glob("*.fit*")):
            dst = subs_dir / f.name
            if not dst.exists():
                shutil.move(str(f), str(dst))
                n += 1
    if n:
        print(f"→ cloud: {n} held-back sub(s) returned to the stack; every frame is weighted by "
              f"how clear it was, part by part (cloud_weight_stack), none discarded")
    else:
        print("→ cloud: nothing held back; every frame weighted by how clear it was (cloud_weight_stack)")
    return 0


USE_MASTER_DARK = False   # see _master_dark_for


def _master_dark_for(subs_dir: Path) -> Path | None:
    """The master dark matching these subs' EXPOSURE, or None.

    OFF by default since 2026-09-16, because the Seestar already dark-corrects
    on-device and subtracting our own master only adds ITS noise. Measured on
    tonight's 20 s lights, on the green photosites so the Bayer pattern cannot
    confuse the statistic:

        dark applied   grain   outliers > 5 sigma
        none           72.65   3352
        10 s           75.61   3221
        20 s           78.58   3071

    The 20 s master's own spread is 26.7 ADU and
    sqrt(72.65^2 + 26.7^2) = 77.4, which is the 78.58 measured: the increase
    IS the master's noise. What a dark still removes is ~280 hot pixels per
    frame, 0.007% of the sensor, which dithering and rejection stacking
    already handle. The 10 s master had been subtracted from every stack this
    album holds, costing ~2.5% noise per frame for that.

    The masters and their raw subs stay in siril/calibration/ — if the device
    ever stops calibrating (a firmware change did the opposite here), set
    USE_MASTER_DARK = True and they are ready.

    A dark is only valid for the exposure it was shot at. Dark current
    accumulates with time, so subtracting a 10 s master from a 20 s light
    leaves half of it in place and under-corrects every hot pixel. Until
    2026-09-16 the 10 s master was applied to every target regardless — and
    20 s is now most of the album, including the Cygnus Loop's whole run.

    None means no matching master, and the stack is left uncalibrated rather
    than calibrated with the wrong file. Shoot ~50 lens-cap subs at that
    exposure and build one with pipeline/build_master_dark.py.
    """
    if not USE_MASTER_DARK:
        return None
    import re
    exps: list[float] = []
    for p in sorted(subs_dir.glob("*.fit"))[:200]:
        m = re.search(r"_([0-9.]+)s_", p.name)
        if m:
            exps.append(float(m.group(1)))
    if not exps:
        return None
    modal = max(set(exps), key=exps.count)
    cand = ROOT / "siril" / "calibration" / f"master_dark_{modal:g}s.fits"
    return cand if cand.exists() else None


_MOSAIC_OK = False      # see the guard at the top of stack()


# Scratch a re-stack writes, per byte of 16-bit CFA subs. Measured 2026-11-15
# on NGC 6960 (1,708 subs, 28.3 GB) when three re-stacks filled the disk: the
# converted sequence is a copy of the subs (1x); seqapplyreg -drizzle writes
# the registered sequence as 3-channel 32-bit float (6x) and keeps a per-frame
# 8-bit weight map in drizztmp/ while it runs (1.5x). The classic path
# debayers at convert (3x) and registers in float (6x). The guess before this
# was 3x, and four such stacks at once took 285 GB and the whole disk.
SCRATCH_PER_SUB_BYTE = {"drizzle": 8.7, "classic": 9.2}


def stack_scratch_bytes(subs_dir: Path, classic: bool = False) -> float:
    """Bytes of scratch a re-stack of subs_dir needs at its peak."""
    subs_bytes = sum(p.stat().st_size for p in subs_dir.glob("*.fit*"))
    return subs_bytes * SCRATCH_PER_SUB_BYTE["classic" if classic else "drizzle"]


def stack(t: Target, subs_dir: Path, classic: bool = False,
          stack_pin: bool = True, filter: str = "all",
          master_out: Path | None = None) -> Path:
    """Siril stack (PIPELINE_PLAN.md Phase 1).

    Default: CFA (Bayer) drizzle at pixfrac 0.7 — the CFA pattern is
    preserved through registration and drizzled directly to colour,
    bypassing demosaic interpolation, plus wFWHM frame filtering and
    quality-weighted integration.

    Made the default 2026-08-20 on a noise-CORRELATION measurement, which
    is not what it was judged on when it was rejected in July (that was
    look-match SSIM against the June gallery). Demosaic interpolates each
    output pixel from neighbouring photosites, so it CLUMPS the noise: on
    M 17 the sky's lag-1 autocorrelation is 0.23 at the sensor (one Bayer
    channel, no interpolation) and 0.68 in the demosaic-first master. Pure
    photon noise would be 0.00, and clumped noise is what reads as murk.

    Measured on a real M 17 restack, classic -> drizzle pf0.7:
      master lag-1        0.678 -> 0.399   (-41%)
      median star width   3.19 px -> 3.19 px  (unchanged)
      final render lag-1  0.872 -> 0.418   (with --target-noise 0.022)
      subject detail per unit signal  0.243 -> 0.245  (unchanged)
    The cost is +38% pixel-scale sky sigma, because nothing is being
    interpolated any more. That is the right trade: white noise at a
    higher sigma reads as grain, correlated noise at a lower sigma reads
    as murk, and only the white part averages down with more frames.

    classic=True restores the legacy demosaic-first flow.

    A master dark matching the subs' own EXPOSURE
    (siril/calibration/master_dark_<exposure>s.fits) is subtracted when one
    exists — see _master_dark_for. Shoot ~50 lens-cap subs at that exposure
    and stack them WITHOUT debayer to keep the CFA pattern
    (pipeline/build_master_dark.py).

    classic=True restores the legacy demosaic-first flow.

    filter="all" is today's stack exactly.  filter="LP" or "IRCUT" keeps only
    that filter's frames in the combine, writes that filter to the master's
    FILTER, and (unless master_out is given) writes the master to the app's
    filter-tagged cache instead of siril/<id>/output -- never over a production
    master.
    """
    want = str(filter or "all").strip().upper()
    if want == "ALL":
        want = "all"
    if want not in ("all", "LP", "IRCUT"):
        raise ValueError(f"filter must be all, LP or IRCUT, not {filter!r}")
    # A MOSAIC cannot go through this chain. Registration aligns every sub
    # onto ONE reference frame and the script crops to 1960x3640, so an
    # 8-tile mosaic comes out as roughly its centre tile — M 24 shipped that
    # way on 2026-08-21: 1.99 x 3.70 deg against the Seestar's own
    # 4.39 x 7.80, which on the sky dome reads as a small frame pasted over
    # the region. The Sadr mosaic has always shipped as the telescope's own
    # output for exactly this reason; that is the route, not a workaround.
    if "mosaic" in (t.usb_folder or "").lower() and not _MOSAIC_OK:
        raise RuntimeError(
            f"{t.id} is a mosaic ({t.usb_folder}). Conditioning it would crop "
            f"it to a single tile and throw away the rest of the sky it "
            f"covers. Ship the Seestar's own Stacked_*_mosaic_*.jpg instead, "
            f"as the Sadr Region does. Set pipelines._MOSAIC_OK = True only "
            f"if the crop in stack_auto.ssf has been widened to hold it.")
    # The same crop applies to a mosaic folder CLAIMED through also_folders,
    # unless the target measures its field from the pinned frame — which
    # keeps only the subs that actually cover that one frame.
    if (not _MOSAIC_OK and not getattr(t, "field_radius_deg", 0)
            and any("mosaic" in f.lower() for f in t.also_folders)):
        raise RuntimeError(
            f"{t.id} claims a mosaic folder ({', '.join(t.also_folders)}) "
            f"without field_radius_deg. Its tiles would be registered onto "
            f"one frame and cropped, leaving depth uneven across the picture. "
            f"Pin a frame by name and set field_radius_deg.")

    # A pin recorded as a NUMBER is about to stop meaning anything, so it is
    # turned into a name while the sub list it counts through is still whole.
    _freeze_pin_to_name(t, subs_dir)

    # Before anything is converted into a sequence: a clouded sub adds sky and
    # no signal, and registration keeps it because thin cloud is perfectly
    # sharp. Rejected frames move to subs/discard/ and so never reach
    # the master's own manifest either.
    # THE PLAN (owner 2026-11-28): "harvest the good data from them and allow the bad data to
    # contribute less" -- nothing is discarded for cloud; frames held back by earlier runs come
    # back, and the stack weights every part of every frame by how clear it was there
    # (_run_stack_script -> cloud_weight_stack). Trailed frames still go (Siril's filters).
    rescued = _harvest_held(t, subs_dir) if USE_PLAN else detect_and_reject_clouds(t, subs_dir)

    # ...and the frame the pin names may be one of the ones just moved.
    _rescue_pin_after_rejection(t, subs_dir)
    # NODE TRACE (owner 2026-12-10): Sub organization is reached here -- the frames that will
    # stack are chosen and the held/background ones are put aside.  It still stamps when this
    # stack is a long one that holds nothing out.
    NT.stamp_if("discard", "ran", "sub organization: staged subs chosen for this stack")

    local = _local_dir(t)
    work_clean = local / "work_clean"
    output_dir = local / "output"
    work_clean.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Refuse, loudly, when the stack cannot fit. The 2026-11-14 Helix re-stack
    # (1,535 subs) died mid-registration on "No space left on device" with the
    # button still reading green: Siril tolerates the write error, and the log
    # could not even record it. The size is SCRATCH_PER_SUB_BYTE, measured,
    # not a guess: registration writes every sub as 3-channel float.
    subs_bytes = sum(p.stat().st_size for p in subs_dir.glob("*.fit"))
    need = stack_scratch_bytes(subs_dir, classic)
    free = shutil.disk_usage(str(local))[2]
    if free < need:
        raise SystemExit(
            f"  {t.id}: re-stack needs ~{need / 1e9:.0f} GB of scratch for "
            f"{subs_bytes / 1e9:.0f} GB of subs and only {free / 1e9:.0f} GB is free. "
            f"`python tools/reclaim_disk.py --apply` frees regenerable scratch.")

    said = _clear_stack_scratch(work_clean)
    if said:
        print(said)
    master = output_dir / f"{t.id}_master.fits"
    cache_key = ""
    cache_dir = None
    if want != "all":
        # The brief's hard rule: a per-filter test master goes to the app's
        # filter-tagged cache, never over siril/<id>/output.  The key matches
        # tools/run_pipeline.stack_key so the app finds the same master.
        import hashlib
        cache_key = f"{t.id}|subs=0|cp=0.0|stack-v9|filter={want}"
        cache_dir = (ROOT / "experiments" / "app_runs" / "_cache" / "stacks"
                     / hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:16])
        master = Path(master_out) if master_out is not None else cache_dir / "master.fits"
        master.parent.mkdir(parents=True, exist_ok=True)
    script_path = local / "stack_auto.ssf"

    dark = _master_dark_for(subs_dir)
    seq = t.id
    calibrate_line = ""
    if dark is not None:
        calibrate_line = f"calibrate {t.id} -dark={dark.resolve()} -cc=dark\n"
        seq = f"pp_{t.id}"
        print(f"  (calibrating with {dark.name})")
    else:
        print("  (no master dark at this exposure — stacking uncalibrated)")

    # LIGHT CLOUD: subtract the gradient instead of dropping the frame.
    #
    # `rescued` counts frames the cloud pass KEPT but flagged — either
    # individually hazy, or from a night whose whole run sat 20-26% below
    # this field's best, which no per-frame test can see. Those frames hold
    # their stars; what is wrong with them is a raised, sloping background,
    # and that is a thing you subtract rather than a reason to throw an
    # exposure away. NGC 6960 is the measure of it: 684 frames would have
    # been dropped, and 666 of those are rescued this way.
    #
    # BEFORE registration, because the gradient belongs to the frame and
    # not to the stack — subtracting it afterwards would smear one frame's
    # cloud across the field. RBF rather than a polynomial, because cloud
    # is not a plane and a degree-1 fit takes the tilt off and leaves the
    # lump.
    #
    # Applied to the WHOLE sequence when any frame is flagged. Siril works
    # on sequences, and subtracting an almost-zero model from an already
    # flat frame costs a pass over the data and not the picture; splitting
    # the sequence would put two different normalisations in one master.
    subsky_line = ""
    if rescued and PER_FRAME_SUBSKY:
        # RBF ONLY ON DEBAYERED DATA. Siril says so itself, and said it in
        # this run's own log:
        #
        #     Warning: RBF background removal is not recommended for CFA
        #     images. Only linear background removal is recommended
        #
        # The drizzle path converts WITHOUT debayering — that is the whole
        # point of drizzling the CFA — so the sequence is a Bayer mosaic,
        # and an RBF surface fitted across it is being fitted across four
        # interleaved colour planes at once.
        #
        # A polynomial is the supported method there. Degree 2 rather than
        # 1, because a plane takes the tilt off a cloud gradient and leaves
        # the lump — which is why RBF looked right — and a quadratic
        # recovers most of that curvature while staying inside what Siril
        # endorses for mosaiced data.
        # Verified against Siril itself: `help seqsubsky` gives
        #     seqsubsky sequencename { -rbf | degree } [-samples=] [-tolerance=]
        # so the sample selection is stated the same way on both paths and
        # only the model differs.
        model = "-rbf" if classic else "2"
        method = f"{model} -samples=20 -tolerance=1.0"
        subsky_line = f"seqsubsky {seq} {method}\n"
        seq = f"bkg_{seq}"
        print(f"  {rescued} frame(s) carry light cloud — background "
              f"extracted per frame (seqsubsky "
              f"{'-rbf' if classic else 'degree 2'}) before registration")

    # How many frames are actually going in. The cloud pass has already
    # moved its rejects out of subs_dir, so this is what `convert` will
    # find, and it is what sizes the drizzle footprint.
    n_frames = len([p for p in subs_dir.glob("*.fit") if p.is_file()])
    # FILTER SPLIT (owner 2026-12-10; pipeline/filter_split.py): where the chosen pipeline has the node on, a production
    # stack integrates only the class's nominal filter, and the other filter becomes a supplement stack on the same grid.
    # One filter staged, or the node off: "all", exactly the old stack.
    split = {"base": "all", "supp": None}
    if want == "all" and master_out is None:
        import filter_split as _FS
        split = _FS.plan(t, [p.name for p in subs_dir.glob("*.fit") if p.is_file()])
        if split["base"] != "all":
            print(f"  filter split: base {split['base']}, supplement {split['supp'] or 'none (fewer than '
                  f'{_FS.MIN_SUPP} subs)'}; staged {split['counts']}", flush=True)
            if not split["supp"]:
                for _p in _FS.supp_paths(_local_dir(t) / "output" / f"{t.id}_master.fits",
                                         "LP" if split["base"] == "IRCUT" else "IRCUT").values():
                    _p.unlink(missing_ok=True)       # an old supplement would no longer match this master
    sel = split["base"] if want == "all" else want
    if NT.node_enabled("filter_split"):
        if split["base"] != "all":
            NT.stamp_if("filter_split", "ran",
                        f"base {split['base']}, supplement {split['supp'] or 'none'}; "
                        f"staged {split['staged']}, archive {len(split.get('archive') or [])} "
                        f"{next((f for f in _FS.FILTERS if f != split['base']), '')}")
        else:
            counts = split.get("counts") or {}
            have = [f for f, n in counts.items() if n]
            reason = ("only one filter staged" if len(have) < 2 else
                      "no Stack switched on in the other filter's lane" if not split.get("supp") else
                      "the class's nominal filter has no subs")
            NT.stamp_if("filter_split", "skipped", reason)
    # SUPPLEMENT-ONLY (owner 2026-12-10): when the base master is current, do not restack it -- register the
    # second filter's subs onto its own pin and build only the supplement set (full + a/b).  This is the route
    # that makes M 31's LP split fit in the free disk.
    if split["supp"] and want == "all" and master_out is None:
        _supp_src = _FS.supplement_sources(t, subs_dir, split["supp"])
        if len(_supp_src) >= _FS.MIN_SUPP:
            _base_master = output_dir / f"{t.id}_master.fits"
            _cur, _why = _FS.base_current(t, subs_dir, _base_master, split["base"])
            if _cur:
                NT.stamp_if("register", "ran",
                            f"supplement-only: {split['supp']} registered onto the base master's pin")
                NT.stamp_if("stack", "skipped",
                            f"base {split['base']} master is current ({_why}); only the supplement is built")
                try:
                    _sw = work_clean / "supplement_only"
                    shutil.rmtree(_sw, ignore_errors=True)
                    _sw.mkdir(parents=True, exist_ok=True)
                    _FS.build_supplement(t, _base_master, _supp_src, split["supp"], _sw)
                    NT.stamp_if("stack_2", "ran",
                                f"{split['supp']} supplement + two halves beside the current base master")
                    print(f"  supplement-only: reused the current {split['base']} master, built the "
                          f"{split['supp']} set beside it", flush=True)
                    return _base_master
                except Exception as _e:                      # noqa: BLE001 -- fall back to a full base restack
                    print(f"  ! supplement-only could not be built ({type(_e).__name__}: {_e}); "
                          f"restacking the base as well", flush=True)
                    for _p in _FS.supp_paths(_base_master, split["supp"]).values():
                        _p.unlink(missing_ok=True)
            # a full base restack follows; the supplement is built after it by the shared production path
    if sel != "all":
        # the drizzle/classic choice belongs to the frames this master will
        # actually hold, not to the other filter's frames beside them.
        import sub_filter as _SF
        n_frames = sum(1 for p in subs_dir.glob("*.fit")
                       if p.is_file() and _SF.filter_of(p.name) == sel)
    if not classic and uses_classic(t.id, n_frames):
        classic = True
        print(f"  {n_frames} frame(s): stacking classic (debayer first)"
              + (" — chosen for this target (CLASSIC_TARGETS)" if t.id in CLASSIC_TARGETS
                 else f" — CFA drizzle needs {CLASSIC_BELOW}+ to fill the colour grid"))
    pixfrac = drizzle_pixfrac(n_frames)
    if not classic and pixfrac > 0.7:
        print(f"  {n_frames} frame(s): drizzle footprint widened to "
              f"pixfrac {pixfrac:.2f} — 0.7 leaves a thin stack's output "
              f"grid unevenly covered (see drizzle_pixfrac)")

    pin = _pinned_ref(t, strict=True)
    _warn_minority_pin(t, subs_dir)
    # setref goes AFTER `register -2pass`, which is where Siril otherwise
    # installs its own quality-based pick.
    setref_line = f"setref {seq} {pin}\n" if pin is not None else ""
    if classic:
        if dark is not None:
            # dark is CFA: subtract before debayering (calibrate -cfa
            # -debayer debayers after the subtraction)
            head = (f"convert {t.id} -out={work_clean.resolve()} -fitseq\n"
                    f"cd \"{work_clean.resolve()}\"\n"
                    f"calibrate {t.id} -dark={dark.resolve()} -cc=dark -cfa -debayer\n")
        else:
            head = (f"convert {t.id} -out={work_clean.resolve()} -fitseq -debayer\n"
                    f"cd \"{work_clean.resolve()}\"\n")
        script_path.write_text(f"""requires 1.4.0
setext fits
cd "{subs_dir.resolve()}"
{head}{subsky_line}register {seq} -2pass
{setref_line}seqapplyreg {seq} -filter-round=3k -filter-wfwhm=3k
stack r_{seq} rej w 3 3 -norm=addscale -output_norm -weight=wfwhm -32b -out={t.id}_master
load {t.id}_master
mirrorx
crop 100 100 1960 3640
save {master.with_suffix('').resolve()}
close
""", encoding="utf-8")
    else:
        script_path.write_text(f"""requires 1.4.0
setext fits
cd "{subs_dir.resolve()}"
convert {t.id} -out={work_clean.resolve()} -fitseq
cd "{work_clean.resolve()}"
{calibrate_line}{subsky_line}register {seq} -2pass
{setref_line}seqapplyreg {seq} -drizzle -scale=1.0 -pixfrac={pixfrac:.2f} -kernel=square -filter-round=3k -filter-wfwhm=3k
stack r_{seq} rej w 3 3 -norm=addscale -output_norm -weight=wfwhm -32b -out={t.id}_master
load {t.id}_master
mirrorx
crop 100 100 1960 3640
save {master.with_suffix('').resolve()}
close
""", encoding="utf-8")
    if not stack_pin and pin is not None:
        # Noise2Noise half-stacks (tools/n2n/make_pairs.py): the pin registers
        # the half onto the shared grid but is NOT integrated. With the pin in
        # both halves, 1 of 9 frames (wfwhm-weighted up as the sharpest) was
        # common to an 8-sub pair: 0.20-0.32 of the sky noise correlated
        # between halves, which N2N learns to KEEP. `unselect` is 1-based like
        # setref (measured, Siril 1.4.4); the frame filters are dropped so r_
        # keeps the converted positions (wfwhm weighting still applies).
        src = script_path.read_text(encoding="utf-8")
        src = src.replace(" -filter-round=3k -filter-wfwhm=3k", "")
        src = src.replace(f"stack r_{seq} ", f"unselect r_{seq} {pin} {pin}\nstack r_{seq} ", 1)
        src = src.replace(f" -out={t.id}_master", f" -filter-included -out={t.id}_master", 1)
        script_path.write_text(src, encoding="utf-8")
    if pin is not None:
        print(f"  registration reference pinned to frame {pin} "
              f"({_ref_file(t).name}) — framing will not move")
    print(f"→ Siril stack ({'classic' if classic else 'CFA drizzle'}) → {master.name}")
    NT.stamp_if("register", "ran",
                f"Siril register -2pass, pinned {'frame ' + str(pin) if pin is not None else 'by quality'}")
    try:
        _run_stack_script(t, script_path, work_clean, seq, filter=sel)
    except RuntimeError:
        # A PIN THE FILTERS REJECT: -filter-round/-filter-wfwhm can drop the
        # pinned frame, and Siril then aborts ("Reference image is not
        # included in the filtered list"). NGC 7293, 2026-10-07: 1195 subs,
        # pin stacked once, rejected on the restack. A target with no render
        # has no framing anyone has seen, so let Siril pick by quality once
        # and pin that instead. A rendered target keeps its pin and fails.
        #
        # A RENDERED target keeps its pin: its framing is the published one.
        # The filters score each frame against the BEST frame of the set, so
        # when sharper subs arrive the old pin can fall outside 3k — NGC 7293
        # on 2026-10-09, +232 subs. Retry once without the two cutoffs; the
        # stack's -weight=wfwhm still down-weights the poor frames.
        rendered = any((_local_dir(t) / "output").glob(f"{t.id}full_*.jpg"))
        if pin is None:
            raise
        src = script_path.read_text(encoding="utf-8")
        if rendered:
            print(f"  ! stack with pinned frame {pin} failed: keeping the pin "
                  f"and retrying without -filter-round/-filter-wfwhm "
                  f"(frames stay weighted by wfwhm)")
            src = src.replace(" -filter-round=3k -filter-wfwhm=3k", "")
        else:
            print(f"  ! stack with pinned frame {pin} failed and {t.id} has never "
                  f"been rendered: unpinning and letting Siril choose once")
            _ref_file(t).unlink(missing_ok=True)
            src = src.replace(setref_line, "", 1)
        script_path.write_text(src, encoding="utf-8")
        _run_stack_script(t, script_path, work_clean, seq, filter=sel)
    if not master.exists():
        raise RuntimeError(f"stack produced no master: {master}")
    try:
        import filter_split as _FSn
        _lanes = _FSn.lane_stack_nodes(t.preset)
        _nom = _FSn.NOMINAL.get(t.preset, "IRCUT")
        _base_node = _lanes.get(_nom, "stack")
        _supp_node = next((v for k, v in _lanes.items() if k != _nom), "stack_2")
    except Exception:                                          # noqa: BLE001 -- the trace never stops a stack
        _base_node, _supp_node = "stack", "stack_2"
    NT.stamp_if(_base_node, "ran", f"{sel} master from {n_frames} frames")
    # Pin/registration must be recorded BEFORE a supplement is built: on a target's first stack the pin
    # file does not exist until here, and build_supplement needs that frame as its registration reference.
    _record_ref(t, work_clean, seq)          # must run BEFORE the cleanup
    keep_registration(t, work_clean, seq)    # so is this
    if split["supp"]:
        try:
            _srcs = _FS.supplement_sources(t, subs_dir, split["supp"])
            if len(_srcs) < _FS.MIN_SUPP:
                raise RuntimeError(f"only {len(_srcs)} {split['supp']} subs")
            _sw = work_clean / "supplement"
            shutil.rmtree(_sw, ignore_errors=True)
            _sw.mkdir(parents=True, exist_ok=True)
            _FS.build_supplement(t, master, _srcs, split["supp"], _sw)
            NT.stamp_if(_supp_node, "ran", f"{split['supp']} supplement + two halves beside the master")
        except Exception as _e:                              # noqa: BLE001 -- a supplement never breaks the base
            print(f"  ! {split['supp']} supplement not built ({type(_e).__name__}: {_e})", flush=True)
            NT.stamp_if(_supp_node, "skipped", f"supplement build failed: {type(_e).__name__}: {_e}"[:300])
    else:
        _why = ("only one filter staged" if split["base"] == "all"
                else "fewer than the minimum second-filter subs for a useful supplement")
        NT.stamp_if(_supp_node, "skipped", "no second-filter stack: " + _why)
    if want != "all" and cache_dir is not None:
        side = work_clean / f"{t.id}_master.subs.json"
        if side.exists():
            shutil.copy2(side, master.with_suffix(".subs.json"))
        (cache_dir / "key.txt").write_text(cache_key + "\n", encoding="utf-8", newline="\n")
    _drop_stack_scratch(work_clean, master)
    return master


_WCS_KEYS = {"CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
             "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2",
             "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CUNIT1", "CUNIT2",
             "LONPOLE", "LATPOLE", "EQUINOX", "CROTA1", "CROTA2"}


def _telescope_stack(t: Target, rel: str):
    """(array, header, (ra, dec) hint) for one telescope stack, prepared like a
    stacked master: rows reversed, 100 px crop, [0, 1] float32, WCS stripped."""
    import numpy as np
    from astropy.io import fits
    src = ROOT / "seestar_stash" / rel
    if not src.exists():
        raise RuntimeError(f"{t.id}: telescope stack {rel!r} is not in the stash")
    with fits.open(src) as hd:
        h = hd[0].header.copy()
        d = hd[0].data
    if d is None or d.ndim != 3 or tuple(d.shape[1:]) != (3840, 2160):
        raise RuntimeError(f"{t.id}: {src.name} is not a 3x3840x2160 colour stack "
                           f"({None if d is None else d.shape})")
    scale = 65535.0 if (np.issubdtype(d.dtype, np.integer) or float(d.max()) > 1.5) else 1.0
    arr = (d.astype(np.float32)[:, ::-1, :][:, 100:3740, 100:2060] / scale).astype(np.float32)
    hint = (float(h.get("CRVAL1") or h.get("RA") or 0.0),
            float(h.get("CRVAL2") or h.get("DEC") or 0.0))
    for k in list(h.keys()):
        if k in _WCS_KEYS or k.startswith(("A_", "B_", "AP_", "BP_")):
            del h[k]
    for k in ("BZERO", "BSCALE"):
        h.pop(k, None)
    return arr, h, hint


def _stack_seconds(h) -> float:
    return float(h.get("TOTALEXP")
                 or (h.get("STACKCNT") or 0) * (h.get("EXPTIME") or 0))


def _solve_stack(arr, h, hint) -> dict:
    """Plate-solve a prepared stack array (ASTAP needs a file)."""
    import tempfile
    from astropy.io import fits
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
    import solve_missing as S
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "stack.fit"
        fits.PrimaryHDU(arr, header=h).writeto(p)
        r = S.solve_one(p, hint[0], hint[1], fov_deg=0, radius=10)
        if not r.get("solved"):
            r = S.solve_one(p, hint[0], hint[1], fov_deg=0, radius=10,
                            downsample=0, max_stars=1000)
    if not r.get("solved"):
        raise RuntimeError("a telescope stack does not plate-solve, so it cannot "
                           "be registered for merging")
    return r


def _flux_scale(base, warped, inner) -> float:
    """How much of the base's light this frame caught, from the stars they share.

    Sky level and TRANSPARENCY are different faults and need different fixes.
    Haze adds an offset (matched by subtracting the sky) and it also swallows
    photons, which no offset restores: a 70% night's frame carries 70% of each
    star's flux and 100% of its own grain.

    Measured 2026-09-16 on NGC 6604: averaging the merged stacks by exposure
    alone left every star at 91.7% of the base's flux, and the merged master
    was 4% SHALLOWER than the base it started from (5-sigma limiting flux
    1.039x) though it held 37% more exposure. Stars are measured, not the sky,
    because the sky is what haze adds and the stars are what it takes away.

    Returns 1.0 when there are too few stars to measure or the answer is
    absurd, which leaves the old behaviour rather than inventing a correction.
    """
    import numpy as np
    bl, wl = base.mean(axis=0), warped.mean(axis=0)
    bs = bl - float(np.median(bl[inner]))
    ws = wl - float(np.median(wl[inner]))
    d = np.diff(bs, axis=0)
    m = inner[1:] & inner[:-1]
    if m.sum() < 1000:
        return 1.0
    dm = d[m]
    sig = float(np.median(np.abs(dm - np.median(dm))) * 1.4826 / np.sqrt(2))
    star = inner & (bs > 20 * sig)
    if star.sum() < 200:
        return 1.0
    # Least-squares slope through the shared stars, not a median of per-pixel
    # ratios. A single 20 s sub cannot see the faint stars that dominate a
    # deep master's star mask, so those ratios are noise/signal and scatter
    # symmetrically about zero: measured on one NGC 6604 sub, median 0.001
    # with a quartile range of -0.41 to +0.44, which the guard below then
    # rejected, leaving every sub uncorrected. The slope weights each pixel by
    # the base's own brightness, so bright stars carry the answer and the
    # sub's noise averages out instead of biasing it.
    x, y = bs[star], ws[star]
    denom = float(np.sum(x * x))
    if denom <= 0:
        return 1.0
    r = float(np.sum(x * y) / denom)
    return r if 0.2 <= r <= 3.0 else 1.0


def _merge_stack(base, base_wcs: dict, base_sec: float,
                 extra, extra_wcs: dict, extra_sec: float,
                 feather_px: int = 150):
    """Register `extra` onto `base`'s pixel grid through both plate solves and
    average it in by exposure. Returns (merged, fraction of the frame covered).

    The homography is fitted from a grid of base pixels mapped through the
    sky, so it carries the shift and the rotation between two mosaic canvases
    (NGC 6604: 0.49 deg and 7.2 deg). The extra stack's sky level is matched to
    the base per channel where both are fully present, and its weight ramps
    from zero at its edge over `feather_px`, so where it ends is a gradual
    change in depth, never a seam in brightness or noise.
    """
    import math
    import cv2
    import numpy as np

    def fwd(r, x, y):
        dx, dy = x - r["crpix"][0], y - r["crpix"][1]
        xi, eta = map(math.radians, np.array(r["cd"]) @ [dx, dy])
        ra0, dec0 = map(math.radians, r["crval"])
        den = math.cos(dec0) - eta * math.sin(dec0)
        return (math.degrees(ra0 + math.atan2(xi, den)),
                math.degrees(math.atan2(math.sin(dec0) + eta * math.cos(dec0),
                                        math.hypot(xi, den))))

    def inv(r, ra, dec):
        ra0, dec0 = map(math.radians, r["crval"])
        a, d = math.radians(ra), math.radians(dec)
        cosc = (math.sin(dec0) * math.sin(d)
                + math.cos(dec0) * math.cos(d) * math.cos(a - ra0))
        xi = math.degrees(math.cos(d) * math.sin(a - ra0) / cosc)
        eta = math.degrees((math.cos(dec0) * math.sin(d)
                            - math.sin(dec0) * math.cos(d) * math.cos(a - ra0)) / cosc)
        dx, dy = np.linalg.solve(np.array(r["cd"]), [xi, eta])
        return r["crpix"][0] + dx, r["crpix"][1] + dy

    _, hgt, wid = base.shape
    dst, src = [], []
    for gx in np.linspace(0, wid - 1, 16):
        for gy in np.linspace(0, hgt - 1, 28):
            ex, ey = inv(extra_wcs, *fwd(base_wcs, gx + 1, gy + 1))
            dst.append((gx, gy))
            src.append((ex - 1, ey - 1))
    m, _ = cv2.findHomography(np.float32(dst), np.float32(src))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = np.stack([cv2.warpPerspective(extra[c], m, (wid, hgt), flags=flags,
                                           borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=0) for c in range(3)])
    cover = cv2.warpPerspective(np.ones(extra.shape[1:], np.float32), m, (wid, hgt),
                                flags=flags, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0)
    valid = (cover > 0.999).astype(np.uint8)
    ramp = np.clip(cv2.distanceTransform(valid, cv2.DIST_L2, 5) / feather_px,
                   0, 1).astype(np.float32)
    inner = ramp >= 1
    # A frame that misses this canvas, or only clips its edge, has nothing to
    # match a sky level or a flux scale against. Most of a mosaic's pointings
    # are exactly that: the canvas is about one frame wide and the tiles span
    # several degrees. Say so and change nothing.
    if inner.sum() < 5000:
        return base.astype(np.float32), 0.0, 1.0
    # Sky first: haze and light pollution add an offset.
    for c in range(3):
        warped[c] += np.median(base[c][inner]) - np.median(warped[c][inner])
    # Then transparency, which the offset does not touch (see _flux_scale).
    # The frame is scaled back up to the base's photometry, and weighted by
    # scale^2 x seconds — the SNR-optimal weight, since it brought scale x the
    # signal and its own full share of noise.
    scale = _flux_scale(base, warped, inner)
    if abs(scale - 1.0) > 0.005:
        sky_b = np.array([np.median(base[c][inner]) for c in range(3)],
                         dtype=np.float32)[:, None, None]
        warped = ((warped - sky_b) / scale + sky_b).astype(np.float32)
    w = extra_sec * scale * scale * ramp
    merged = (base * base_sec + warped * w) / (base_sec + w)
    return merged.astype(np.float32), float(valid.mean()), float(scale)


CLEAN_SUB_MIN_TRANSPARENCY = 0.65


def _clean_subs_for(spec: str) -> tuple[list[Path], str]:
    """The cloud-free subs a `master_merge_subs` entry names.

    `spec` is "<stash folder>" or "<stash folder>@<night>", e.g.
    "NGC 6604_mosaic_sub@20260915". A sub qualifies when
    pipeline/detect_cloud_frames.py does not reject it, its tile has another
    night to be judged against, and it reaches CLEAN_SUB_MIN_TRANSPARENCY of
    what that tile shows on its clearest night.
    """
    import detect_cloud_frames as C
    folder, _, night = spec.partition("@")
    d = ROOT / "seestar_stash" / folder
    if not d.is_dir():
        raise RuntimeError(f"master_merge_subs: no stash folder {folder!r}")
    rows = list(C.measure(sorted(d.glob("*.fit"))).values())
    C.group_tiles(rows)
    C.judge(rows)
    of_night = [r for r in rows if not night or r["night"] == night]
    sel = sorted((r for r in of_night
                  if r["referenced"] and not r["reject"]
                  and r["transparency"] >= CLEAN_SUB_MIN_TRANSPARENCY),
                 key=lambda r: r["name"])
    note = (f"{len(sel)} of {len(of_night)} sub(s) in {spec} pass the cloud "
            f"check at >= {CLEAN_SUB_MIN_TRANSPARENCY:.0%} transparency")
    return [d / r["name"] for r in sel], note


def _sub_array(p: Path):
    """One Seestar sub as 3 x H x W float, in the orientation ASTAP solves it.

    NOT row-reversed. master_from_stack flips a telescope stack and solves the
    flipped array, but a sub is solved as it sits on disk, so flipping here
    mirrors it against its own WCS. Measured when it was wrong: the slope of
    sub against master over their shared stars was 0.00 — the frames delivered
    sky and no starlight, and diluted every star to 93%.

    GRBG debayered with cv2.COLOR_BayerGR2RGB, chosen by measurement: that
    pattern puts the nebula's Ha in red (+26) where its opposite puts it in
    blue (-26).
    """
    import cv2
    import numpy as np
    from astropy.io import fits
    raw = np.asarray(fits.getdata(p), dtype=np.uint16)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BayerGR2RGB).astype(np.float32) / 65535.0
    return np.stack([rgb[:, :, c] for c in range(3)])


def _merge_clean_subs(t: Target, arr, base_wcs: dict, eff: float, spec: str):
    """Average a night's cloud-free SUBS onto the canvas, one frame at a time.

    The device stacks a mosaic itself, so its export carries the clouded subs
    with it and nothing downstream can take them out again: on 2026-09-15 that
    was 310 subs, 107 of them individually rejectable, the night 59%
    transparent, and merging that stack made the background 64% worse. Stacking
    the CLEAN ones onto the same canvas keeps the hour that was good instead.

    Measured on that night: 109 subs, 36 min of exposure worth 30 min after
    transparency weighting, noise 0.953x — exactly the root of the added
    exposure — star flux unchanged at 100%, background unchanged, and 4.7%
    deeper at the 5-sigma limit.

    Returns (arr, eff, seconds added, subs used, note).
    """
    import json as _json
    import solve_missing as S
    from astropy.io import fits as _fits
    paths, note = _clean_subs_for(spec)
    cache_p = _local_dir(t) / "output" / f"{t.id}_sub_solves.json"
    try:
        cache = _json.loads(cache_p.read_text(encoding="utf-8")) \
            if cache_p.exists() else {}
    except (OSError, ValueError):
        cache = {}
    used, true_sec, scales, missed, unsolved = 0, 0.0, [], 0, 0
    for i, p in enumerate(paths, 1):
        if p.name not in cache:
            hh = _fits.getheader(p)
            r = S.solve_one(p, float(hh.get("RA", 0) or 0),
                            float(hh.get("DEC", 0) or 0), fov_deg=0, radius=5)
            cache[p.name] = r if r.get("solved") else {"solved": False}
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(_json.dumps(cache), encoding="utf-8")
        sw = cache[p.name]
        if not sw.get("solved"):
            unsolved += 1
            continue
        sec = float(_fits.getheader(p).get("EXPTIME") or 0) or 20.0
        merged, frac, scale = _merge_stack(arr, base_wcs, eff, _sub_array(p),
                                           sw, sec, feather_px=120)
        if frac <= 0:
            missed += 1
            continue
        arr = merged
        eff += sec * scale * scale
        true_sec += sec
        scales.append(scale)
        used += 1
        if used % 25 == 0:
            print(f"    merged {used} sub(s) of {len(paths)} examined {i}",
                  flush=True)
    if scales:
        import numpy as np
        note += (f"; used {used} at {np.median(scales):.0%} median "
                 f"transparency ({true_sec / 60:.1f} min)")
    if missed or unsolved:
        note += f"; {missed} missed the canvas, {unsolved} did not solve"
    return arr, eff, true_sec, used, note


def master_from_stack(t: Target, out: Path | None = None) -> Path:
    """Make <id>_master.fits from a telescope-made stack instead of stacking subs.

    The user, 2026-09-13: NGC 6604's conditioned photograph "does not use what
    the raw stack is using. The 45.7 minute orientation." That raw stack is the
    Seestar's own: 137 x 20 s from a mosaic session, drawn on the telescope's
    canvas turned 39 deg from every sub. No sub can be a registration reference
    with that orientation, so every pin gave a different picture, and a
    single-frame stack of the same subs covered the frame unevenly. The
    telescope's stacked FITS is the linear data behind that JPG, and it covers
    the whole canvas.

    Measured, not assumed:
      * reversing its rows (Siril's mirrorx, which our own stacks also get) is
        what matches its JPG: star-pattern correlation +0.90, other flips 0.00;
      * this numpy flip and crop is bit-identical to Siril's mirrorx + crop;
      * Siril's `save` wrote EQUINOX = 9.87654321e+107 into a header carrying a
        WCS through the crop, and ASTAP dies on it ("Invalid floating point
        operation"). The WCS is stripped instead; the conditioning chain plate-
        solves the master itself, as it does every other one. Solved this way it
        matches the 45.7-minute JPG to 0.000 deg and 0.0 deg of rotation.

    Scaled to 32-bit float in [0, 1] and cropped to the same 1960x3640 as a
    stacked master, so nothing downstream changes. STACKCNT and LIVETIME come
    from the telescope's header.
    """
    import time as _time
    from astropy.io import fits
    out = Path(out) if out else _local_dir(t) / "output" / f"{t.id}_master.fits"
    out.parent.mkdir(parents=True, exist_ok=True)
    arr, h, hint = _telescope_stack(t, t.master_from)
    total = _stack_seconds(h)
    count = int(h.get("STACKCNT") or 0)
    history = [f"master_from {t.master_from}: rows reversed, 100 px crop"]
    merges = tuple(getattr(t, "master_merge", ()) or ())
    # `total` is the exposure that went in; `eff` is what it is WORTH once each
    # stack is weighted by the light it actually caught, and it is `eff` that
    # weights the next merge.
    eff = total
    sub_specs = tuple(getattr(t, "master_merge_subs", ()) or ())
    if merges or sub_specs:
        base_wcs = _solve_stack(arr, h, hint)
        for extra in merges:
            earr, eh, ehint = _telescope_stack(t, extra)
            ewcs = _solve_stack(earr, eh, ehint)
            esec = _stack_seconds(eh)
            arr, frac, scale = _merge_stack(arr, base_wcs, eff, earr, ewcs, esec)
            total += esec
            eff += esec * scale * scale
            count += int(eh.get("STACKCNT") or 0)
            history.append(f"merged {extra}: {esec / 60:.1f} min at {scale:.0%} "
                           f"transparency over {frac:.0%} of the frame")
            print(f"  + merged {Path(extra).name}: {esec / 60:.1f} min at "
                  f"{scale:.0%} transparency, covering {frac:.0%} of the frame")
        # Then the subs of a night whose own telescope stack is not worth
        # having: cloud-free frames only, onto the same canvas.
        for spec in sub_specs:
            arr, eff, sec, n_used, note = _merge_clean_subs(
                t, arr, base_wcs, eff, spec)
            total += sec
            count += n_used
            history.append(f"merged clean subs: {note}")
            print(f"  + clean subs: {note}")
    h["STACKCNT"] = count
    h["TOTALEXP"] = total
    h["LIVETIME"] = total
    # What the exposure is worth after transparency weighting. LIVETIME stays
    # the exposure that went in, which is what the album credits.
    h["EFFEXP"] = round(eff, 1)
    h["DATE"] = _time.strftime("%Y-%m-%dT%H:%M:%S", _time.gmtime())
    for line in history:
        h["HISTORY"] = line
    fits.PrimaryHDU(arr, header=h).writeto(out, overwrite=True)
    print(f"→ {t.id}: master from the telescope's own stack{'s' if merges else ''} "
          f"({count} subs, {total / 60:.1f} min)")
    return out


def _ref_file(t: Target) -> Path:
    return _local_dir(t) / "reference_frame.txt"


def _natural_key(name: str) -> list:
    import re
    return [int(x) if x.isdigit() else x.casefold() for x in re.split(r"(\d+)", name)]


def _seq_names(t: Target, work_clean: Path | None = None, seq: str | None = None) -> list[str]:
    """The staged subs' names in the order Siril's `convert` NUMBERS them -- the numbering `setref`
    and the .seq's REFERENCE use. Siril's own conversion list when it exists, else natural (filename)
    order. Python's sorted() is not it: M 31 mixes 5.0s with 10.0s/20.0s subs, sorted() puts "5.0s"
    LAST and Siril puts it first, so `setref 799` (the pin 220604 by sorted()) registered onto
    215258, 31 frames away, and M 31 came out 190 px off its pin (2026-12-02). The same order maps
    the .seq back to names in keep_registration and _record_ref."""
    import re
    names = [q.name for q in (_local_dir(t) / "subs").glob("*.fit*")]
    if work_clean is not None and seq:
        conv = work_clean / f"{seq}_conversion.txt"
        try:
            got = {}
            for ln in conv.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"'(.+?)' -> '.+?' image (\d+)", ln)
                if m:
                    got[int(m.group(2))] = Path(m.group(1)).name
            if got and sorted(got.values()) == sorted(names):
                return [got[i] for i in sorted(got)]
        except OSError:
            pass
    return sorted(names, key=_natural_key)


def _pin_note(kind: str) -> str:
    return (f"  # {kind}; a NAME rather than a position, because a position "
            f"stops\n  # meaning anything as soon as the sub list changes "
            f"(see _pinned_ref)\n")


def _freeze_pin_to_name(t: Target, subs_dir: Path) -> None:
    """Turn a numeric pin into the name it currently points at.

    Called while the staged set is still WHOLE — before the cloud pass
    moves anything — because that is the last moment the number and the
    frame agree. After this the pin survives any change to the sub list,
    which is the property it was always supposed to have.
    """
    f = _ref_file(t)
    if not f.exists():
        return
    try:
        raw = f.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return
    if not raw.isdigit():
        return
    # The list the number counts through is the one that was staged when it
    # was written — which includes anything an EARLIER run already moved to
    # discard/. Counting through only what is left would resolve 35
    # against 16 survivors and pick the wrong frame, or nothing.
    staged = list(subs_dir.glob("*.fit*"))
    import detect_cloud_frames as _C               # held subs live in disposal/
    staged += list(_C.held_dir(subs_dir).glob("*.fit*"))
    names = [q.name for q in sorted(staged, key=lambda q: q.name)]
    n = int(raw)
    if not (1 <= n <= len(names)):
        print(f"  ! {t.id}: pinned reference {n} is outside the "
              f"{len(names)} staged sub(s); leaving it alone for "
              f"_pinned_ref to refuse")
        return
    name = names[n - 1]
    f.write_text(name + "\n" + _pin_note("frame Siril registered to"),
                 encoding="utf-8")
    print(f"  pinned reference {n} -> {name} (frozen by name, so the cloud "
          f"pass cannot move it out from under the number)")


def _rescue_pin_after_rejection(t: Target, subs_dir: Path) -> None:
    """If the pinned frame was rejected as cloudy, pin its nearest neighbour.

    The pin carries the FRAMING, and a frame that thin cloud spoiled still
    points where it pointed. But it should not be stacked, and Siril cannot
    register to a frame that is not in the sequence, so the framing has to
    be carried by something else.

    The surviving frame closest in pointing is that something: on an alt-az
    mount the field rotates through a session, so "closest" is measured on
    the sky AND in rotation, both from tools/footprint.py's reading of the
    header. Choosing by quality instead — which is what happens with no
    setref at all — is precisely what rotates a target between renders.
    """
    f = _ref_file(t)
    if not f.exists():
        return
    try:
        raw = f.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return
    if not raw or raw.isdigit():
        return
    here = {q.name for q in subs_dir.glob("*.fit*")}
    if raw in here:
        return
    import detect_cloud_frames as _C
    if not (_C.held_dir(subs_dir) / raw).exists():
        print(f"  ! {t.id}: pinned reference {raw!r} is neither staged nor "
              f"rejected — leaving it for _pinned_ref to refuse")
        return

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import footprint
        from astropy.io import fits
    except Exception as e:
        print(f"  ! {t.id}: cannot measure pointings to rescue the pin ({e})")
        return

    def frame_of(path: Path):
        try:
            return footprint.header_frame(fits.getheader(path))
        except Exception:
            return None

    want = frame_of(gone)
    if not want:
        print(f"  ! {t.id}: the rejected pin {raw!r} has no readable "
              f"pointing; leaving the pin alone")
        return

    best, best_cost = None, None
    for q in sorted(subs_dir.glob("*.fit*")):
        fr = frame_of(q)
        if not fr:
            continue
        cosd = max(math.cos(math.radians(want["dec"])), 1e-6)
        dx = (fr["ra"] - want["ra"]) * cosd
        dy = fr["dec"] - want["dec"]
        sep = math.hypot(dx, dy)
        drot = abs((fr.get("rot", 0.0) or 0.0) - (want.get("rot", 0.0) or 0.0))
        drot = min(drot, 360.0 - drot)
        # A degree of rotation costs about as much framing as a degree of
        # separation on a 2.2 x 3.9 deg field, so they are weighted alike.
        cost = sep + drot / 60.0
        if best_cost is None or cost < best_cost:
            best, best_cost = q.name, cost

    if best is None:
        print(f"  ! {t.id}: no surviving sub has a readable pointing; the "
              f"pin cannot be rescued")
        return
    f.write_text(best + "\n" + _pin_note(
        f"nearest surviving pointing to {raw}, which the cloud pass rejected"),
        encoding="utf-8")
    print(f"  pinned reference {raw} was rejected as cloudy -> {best} "
          f"({best_cost:.3f} deg away, nearest survivor). The framing is "
          f"carried by the pointing, not by that one frame.")


def _warn_minority_pin(t: Target, subs_dir: Path) -> None:
    """Say so when the pin sits in a night holding under half the light.

    Framing follows the pin, and an alt-az mount frames each night at its
    own rotation, so a pin from a small night leaves the big night's corners
    off the frame: wedges on M 25 and NGC 6791, a dark box on NGC 6866, and
    on NGC 6823 (2026-10-22) 2.3 h of new data covering only the middle band
    of a pin from 2.5 min. Warns when the pin's night holds under half of the
    biggest night's share. Re-pinning moves a published framing, so this
    warns rather than acts.
    """
    import re
    raw = _ref_file(t).read_text(encoding="utf-8").split("#")[0].strip()         if _ref_file(t).exists() else ""
    if not raw or raw.isdigit():
        return
    secs: dict[str, float] = {}
    for p in subs_dir.glob("*.fit"):
        m = re.search(r"_(\d+(?:\.\d+)?)s_.*_(\d{8})-", p.name)
        if m:
            secs[m.group(2)] = secs.get(m.group(2), 0.0) + float(m.group(1))
    m = re.search(r"_(\d{8})-", raw)
    total = sum(secs.values())
    if not m or not total:
        return
    share = secs.get(m.group(1), 0.0) / total
    best = max(secs, key=secs.get)
    # Against the BIGGEST night, not against half the total: spread over six
    # nights no night holds half (NGC 7293, 16% vs 30%, frames fine).
    if share < 0.5 * secs[best] / total:
        print(f"  ! PIN IN A MINORITY NIGHT: {t.id}'s pin is from {m.group(1)}, "
              f"{share:.0%} of the integration; {best} holds "
              f"{secs[best] / total:.0%}. Expect wedges or uncovered bands — "
              f"re-pin to {best} (editorial: it moves the framing).")


def _pinned_ref(t: Target, strict: bool = False) -> int | None:
    """The registration reference frame, if this target has one recorded.

    Framing is decided ENTIRELY by which frame registration aligns to, and
    `register -2pass` picks it by quality. That makes the output framing a
    function of the analysis: switching from demosaic-first to CFA drizzle
    changed the pick and rotated the M 17 master by 0.56 deg with a 43 px
    worst-corner shift. Adding subs to a target later would do the same
    thing. Measured directly — setref 1 vs setref 15 on the same frames
    differ by 0.85 deg — so pinning is the whole fix.

    Recorded on the first stack and reused after, so a target's framing
    never moves again on its own.

    THE FILE MAY HOLD A NAME INSTEAD OF A NUMBER
    --------------------------------------------
    `setref` takes a 1-based position in the converted sequence, so that is
    what this returns — but a POSITION is only stable while the sub list is.
    NGC 6605 is the case that proved it: its pin read 17, and after the
    2026-09-06 night was staged, position 17 was one of August's 30 frames
    rather than the intended one. The field also rotates 43 deg across a
    single alt-az session, so the wrong reference does not merely shift the
    frame, it turns it.

    So a filename may be written instead, and is resolved against the subs
    actually present. If that file is absent the pin cannot be honoured, and
    `strict` makes this raise rather than return None — because None means
    "no setref", which lets Siril pick by quality and silently reframes the
    target, which is the exact outcome the pin exists to prevent.
    """
    f = _ref_file(t)
    if USE_PLAN and not f.exists():
        # The median plate-solved sub (owner 2026-11-26) only SEEDS a target that has no pin yet.
        # It used to rewrite the pin inside every stack, which undid the pin node (tools/choose_pin.py
        # --auto, run by rebuild_all before each re-stack; owner 2026-11-30: "the node should be
        # automatic"): IC 434's 100%-coverage pin went back to its minority-night frame on 2026-12-01
        # and the arcs returned; NGC 6605, NGC 6791 and NGC 6866 were undone the same way.
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
            import registration_record as RR
            rec = RR.load(t.id, ROOT)
            names = _seq_names(t)
            if rec and rec.get("H"):
                sub = dict(rec, H={n: h for n, h in rec["H"].items() if n in names})
                if len(sub["H"]) >= 3:
                    med = RR.median_ref(sub)
                    old = f.read_text(encoding="utf-8") if f.exists() else ""
                    if old.split("#")[0].strip() != med:
                        f.write_text(f"{med}\n  # median plate-solved sub (the plan, "
                                     f"{time.strftime('%Y-%m-%d')}); was: "
                                     f"{old.split('#')[0].strip() or 'none'}\n", encoding="utf-8")
                        print(f"  reference: the median plate-solved sub {med}")
                    return names.index(med) + 1
        except Exception as e:                                # noqa: BLE001
            print(f"  ! median reference not used ({type(e).__name__}: {e}); keeping the recorded pin")
    if not f.exists():
        return None
    try:
        raw = f.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return None
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    names = _seq_names(t)
    if raw in names:
        return names.index(raw) + 1
    msg = (f"{t.id}: reference_frame.txt names {raw!r}, which is not among "
           f"the {len(names)} staged sub(s). Refusing to stack rather than "
           f"let registration pick its own reference and reframe the target.")
    if strict:
        raise RuntimeError(msg)
    print(f"  ! {msg}")
    return None


def keep_registration(t: Target, work_clean: Path, seq: str) -> None:
    """Keep every sub's transform onto the reference (Siril's star-matched registration,
    a plate solve of each frame against the others) as output/<id>_master.reg.json.
    Coverage, the border crop and the median reference are counted from it
    (tools/registration_record.py). Never fails a stack."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import registration_record as RR
        from astropy.io import fits
        subs = [_local_dir(t) / "subs" / n for n in _seq_names(t, work_clean, seq)]
        rec = RR.read_seq(work_clean / f"{seq}.seq", [q.name for q in subs])
        if rec is None:
            print(f"  registration not kept: {seq}.seq unreadable", flush=True)
            return
        h = fits.getheader(str(subs[0]))
        RR.save(rec, _local_dir(t) / "output" / f"{t.id}_master.reg.json",
                int(h["NAXIS1"]), int(h["NAXIS2"]))
        print(f"  registration kept: {len(rec['H'])} frames", flush=True)
    except Exception as e:                       # noqa: BLE001
        print(f"  registration not kept ({type(e).__name__}: {e})", flush=True)


def _record_ref(t: Target, work_clean: Path, seq: str) -> None:
    """Read the reference Siril chose and pin it for every future stack.

    The .seq S-line is:
      S 'name' start nb nb_selected fixed_len REFERENCE version ...
    and REFERENCE is 0-based while `setref` takes a 1-based image number.
    """
    if _pinned_ref(t) is not None:
        return
    seqf = work_clean / f"{seq}.seq"
    if not seqf.exists():
        return
    for line in seqf.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("S "):
            parts = line.split()
            if len(parts) > 6:
                try:
                    ref0 = int(parts[6])
                except ValueError:
                    return
                if ref0 < 0:
                    return
                # Pin the NAME, read now, while the sequence's numbering is the
                # staged list's own (the order _pinned_ref counts through). A
                # number written here outlived its list: NGC 253's "2" was later
                # frozen against a list with an older night's sub sorted first and
                # pinned THAT frame, so 15 subs of 2026-11-23 were registered onto
                # one of 11-04, turned 159 deg away, and the render came out with
                # magenta half-covered edges (2026-11-25).
                names = _seq_names(t, work_clean, seq)
                if not (0 <= ref0 < len(names)):
                    return
                _ref_file(t).write_text(
                    names[ref0] + "\n" + _pin_note("frame Siril registered to"),
                    encoding="utf-8")
                print(f"  pinned registration reference = {names[ref0]} "
                      f"(frame {ref0 + 1}; recorded by name in {_ref_file(t).name})")
            return


# How many input pixels a drizzled output pixel should expect, on average,
# before the footprint is allowed to shrink. Chosen, not derived: see
# drizzle_pixfrac.
DRIZZLE_MIN_COVER = 10.0


def drizzle_pixfrac(n_frames: int) -> float:
    """The drizzle footprint, sized to how many frames there are.

    A fixed 0.7 was measured on a deep M 17 restack and then applied to
    every target however thin. On NGC 663 — nine frames — it put three
    evenly spaced dark dashes across the picture, 17% below the sky around
    them and plainly visible. Measured on those same nine frames, stacking
    the same registered sequence four ways:

        drizzle pixfrac 0.7        -17.15%      <- the visible band
        drizzle pixfrac 0.9         -1.70%
        drizzle pixfrac 1.0         -1.66%
        no drizzle, debayer first   -1.75%

    and -1.7% is the noise floor: the darkest five-row run in each
    individual sub is -1.8% to -3.2%, which is what a minimum over 155
    candidate rows looks like with nothing there. It is not the rejection
    — Winsorized, percentile, linear-fit and GESDT all give the same band
    — and it is not in the subs. It is the drizzle.

    Why: an output pixel is covered by roughly n * pixfrac^2 input pixels.
    At 0.7 that is 0.49n, so nine frames give 4.4 and the coverage across
    the grid is uneven; where a line of output pixels happens to come up
    short, `-output_norm` does not make it back up. A deep stack has
    dither and frames enough that the shortfall never happens.

    So the footprint follows the count, holding the expected coverage at
    DRIZZLE_MIN_COVER, clamped to [0.7, 1.0]:

        9 frames  -> 1.00     (0.7 measured bad here)
        13        -> 0.88
        20        -> 0.71
        30+       -> 0.70     (where 0.7 was measured good)

    The threshold of 10 is a choice. The measurement says 4.4 fails and
    says nothing about where between 4.4 and 21 it starts to; 10 sits
    above the failure with margin and still gives deep stacks the 0.7
    they were tuned at. The count used is the number of frames going IN,
    before `-filter-round` and `-filter-wfwhm` drop a few, so the real
    coverage is slightly lower than the target — which is the safe
    direction for a floor.
    """
    if n_frames <= 0:
        return 1.0
    import math
    return round(min(1.0, max(0.7, math.sqrt(DRIZZLE_MIN_COVER / n_frames))), 2)


# CFA DRIZZLE NEEDS FRAMES. It builds colour by dropping raw Bayer pixels
# onto the output grid, and only a quarter of them are red (or blue). At
# pixfrac 1.0 an output pixel collects about n/4 samples of each, so with
# few frames many get 0 or 1 and the gaps form a regular red/blue cross-
# hatch: NGC 6633 at 5 frames on 2026-10-09 (1.25 per pixel), visibly worse
# than at 9. Below 12 frames (3 samples per colour) stack classic instead:
# debayer each sub first, which cannot leave a grid.
CLASSIC_BELOW = 12

# CLASSIC BY CHOICE, at any frame count (2026-10-09). Measured on M 31's
# 479 subs, same pin, same GraXpert: CFA drizzle core/noise 93, faint disk
# 1,356 kpx above 1% of the core; classic 131 and 1,723 kpx -- the extent of
# the signed-off 08-01 render (1,690), which predates the switch to drizzle.
CLASSIC_TARGETS = {"m31"}


def uses_classic(tid: str, n_frames: int) -> bool:
    return tid in CLASSIC_TARGETS or 0 < n_frames < CLASSIC_BELOW


# PER-FRAME BACKGROUND EXTRACTION IS OFF (2026-10-09). seqsubsky fits a
# degree-2 surface to every frame before registration; on a target that
# fills the frame it takes the subject for sky. M 31 lost its outer disk
# and its dust lanes were gouged. Cloudy frames are now discarded by SNR
# and cloud edges instead, and GraXpert removes gradients from the master,
# where it can tell the subject from the sky.
PER_FRAME_SUBSKY = False


# Targets whose subs get their own sky structure removed before stacking
# (frame_sky.py). Opt-in, small subjects only: never one that fills the frame.
# PAUSED 2026-10-23 (docs/archive/RESUME_2026-10-23.md): the first A/B run was
# buggy -- seven targets logged no decision, M 81 failed in Siril, and M 22's
# cleaned master measured blank yet was kept. Re-enable after the fix with the
# nine the owner approved: m63, ngc869, m22, ngc129, ngc6633, ngc7078,
# ngc884, gammacra, m81 (and ngc7331 once its purple blotches are solved).
FRAME_SKY_TARGETS: set[str] = {"m63", "ngc869", "m22", "ngc129", "ngc6633", "ngc7078", "ngc884", "gammacra", "m81"}   # owner-approved 2026-10-23; the A/B keeps a cleaned master only where it measures better
# NOT nebula fields: IC 4604's faint blue nebulosity was removed as sky and
# IC 1287 gained a star halo and a band (v8, 2026-10-23; v15 the same).
# Galaxies and
# clusters only -- compact subjects on plain sky.


# Owner, 2026-11-24: anomalies must be handled AUTOMATICALLY. Every target of a
# class listed here goes through the frame_sky A/B (the cleaned stack is kept
# only where it measures better), not just the hand-picked set above. Nebula
# fields stay out: the A/B cannot see nebulosity removed as sky (IC 4604).
# Switching a class on changes its recipe, so the gate re-stacks every target
# of it on the next Condition run.
FRAME_SKY_CLASSES: set[str] = set()      # {"galaxy", "cluster"} to switch on


def uses_frame_sky(tid: str) -> bool:
    t = TARGETS.get(tid)
    return tid in FRAME_SKY_TARGETS or (t is not None and t.preset in FRAME_SKY_CLASSES)


def _run_stack_script(t: Target, script_path: Path, work_clean: Path, seq: str,
                      diag: Path | None = None, filter: str = "all") -> None:
    """Run a stack script; for FRAME_SKY_TARGETS, split it at the stack step.

    Siril registers and resamples (seqapplyreg); frame_sky then removes each
    registered frame's own anomaly against the median of all of them; Siril
    stacks the cleaned frames. Registration is Siril's, so nothing is matched
    by hand, and the consensus is the frames themselves.
    """
    if USE_PLAN and "unselect " not in script_path.read_text(encoding="utf-8"):
        _run_cloud_weighted(script_path, work_clean, t, filter=filter)
        return
    if filter != "all":
        raise RuntimeError(f"{t.id}: a {filter}-only stack needs the cloud-weighted stacker (pipelines.USE_PLAN); "
                           f"Siril's own stack would mix the filters")
    if not uses_frame_sky(t.id):
        _run([SIRIL_CLI, "-s", str(script_path.resolve())], timeout=3600)
        return
    import frame_sky
    lines = script_path.read_text(encoding="utf-8").splitlines(keepends=True)
    k = next(i for i, ln in enumerate(lines) if ln.startswith("stack r_"))
    part_a = script_path.with_name(script_path.stem + "_a.ssf")
    part_b = script_path.with_name(script_path.stem + "_b.ssf")
    part_a.write_text("".join(lines[:k]), encoding="utf-8")
    part_b.write_text("requires 1.4.0\nsetext fits\n"
                      f"cd \"{work_clean.resolve()}\"\n" + "".join(lines[k:]),
                      encoding="utf-8")
    _run([SIRIL_CLI, "-s", str(part_a.resolve())], timeout=3600)
    # A/B (owner, 2026-10-23: "only apply it when the empirical measurements
    # show improvement"). A = the registered frames as they are; B = a copy
    # cleaned by frame_sky. Both are stacked, stretched identically and
    # measured; B is kept only if frame_sky.decide() says it clearly helps.
    import re
    import shutil
    # the 2x stack (supersample.py) logs its own A/B elsewhere, so this file stays the 1x master's
    diag = diag or _local_dir(t) / "output" / f"{t.id}_frame_sky.txt"
    src = next(p for p in (work_clean / f"r_{seq}.fits", work_clean / f"r_{seq}.fit") if p.exists())
    sky_seq = f"sky_{seq}"
    shutil.copy2(src, work_clean / f"r_{sky_seq}{src.suffix}")
    # A drizzle stack also reads per-frame files from drizztmp/ named after
    # the sequence (r_<seq><n>.fit). The copy is named r_sky_<seq>, so Siril
    # looked for r_sky_<seq><n>.fit and aborted -- the 2026-10-23 A/B run lost
    # every drizzle target that way. Hard links: no extra disk.
    dz = work_clean / "drizztmp"
    if dz.is_dir():
        for f in dz.glob(f"r_{seq}*"):
            link = dz / f.name.replace(f"r_{seq}", f"r_{sky_seq}", 1)
            if not link.exists():
                os.link(f, link)
    seqf = (work_clean / f"r_{seq}.seq").read_text(encoding="utf-8", errors="replace")
    (work_clean / f"r_{sky_seq}.seq").write_text(
        seqf.replace(f"'r_{seq}'", f"'r_{sky_seq}'"), encoding="utf-8")
    # clusters protect a wider margin round the subject: a globular's halo is the subject
    n, _ = frame_sky.clean_registered(work_clean, sky_seq, diag=diag,
                                      grow_px=frame_sky.CLUSTER_GROW_PX if t.preset == "cluster" else None)
    b_text = part_b.read_text(encoding="utf-8")
    save = re.search(r"^save (.+)$", b_text, re.M).group(1).strip()
    off_m, on_m = save + "_plain", save + "_sky"
    part_b.write_text(b_text.replace(f"save {save}", f"save {off_m}"), encoding="utf-8")
    _run([SIRIL_CLI, "-s", str(part_b.resolve())], timeout=3600)
    part_b.write_text(b_text.replace(f"stack r_{seq} ", f"stack r_{sky_seq} ")
                      .replace(f"save {save}", f"save {on_m}"), encoding="utf-8")
    _run([SIRIL_CLI, "-s", str(part_b.resolve())], timeout=3600)
    sys.path.insert(0, str(ROOT / "tools"))
    from background_defects import measure_img
    ext = ".fits" if Path(off_m + ".fits").exists() else ".fit"
    pa, params = frame_sky.master_preview(Path(off_m + ext))
    pb, _ = frame_sky.master_preview(Path(on_m + ext), params)
    ma, mb = measure_img(pa), measure_img(pb)      # wash, tint
    la, lb = frame_sky.linear_texture(Path(off_m + ext), Path(on_m + ext))
    ma.update(la); mb.update(lb)                   # blotch, dip, bump
    keep, why = frame_sky.decide(ma, mb)
    chosen, other = (on_m, off_m) if keep else (off_m, on_m)
    shutil.move(chosen + ext, save + ext)
    Path(other + ext).unlink(missing_ok=True)
    (work_clean / f"r_{sky_seq}{src.suffix}").unlink(missing_ok=True)
    line = f"frame sky v{frame_sky.VERSION} A/B ({n} frames cleaned): {why}"
    print(f"  {line}")
    with open(diag, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


CLUSTER_SKY_WAVES = 5      # clusters: each frame's sky fitted flexibly enough to follow cloud banks
CLUSTER_BG_WAVES = 3       # ...and the master's sky-only background (owner 2026-11-28: thin cloudy
                           # clusters -- M 75, NGC 6401, NGC 6440, NGC 6469, NGC 6633 -- kept their
                           # cloud banks). The subject is points of light, so a flexible sky cannot take it.


SUB_ORG_STEP_MAX = 0.2     # Sub organization: the most the sub count may fall across ~3% of the frame
SUB_ORG_MIN_KEEP = 0.4     # never hold out more than 60% of the subs
SUB_ORG_ANGLE_GAP = 8.0    # deg: subs whose rotations split into separate groups by more than this
SUB_ORG_THIN = 60          # only a thinner stack holds subs out (owner: "Some longer integration stacks have
                           # more slewed ALT AZ swing, while some shorter ones like this should just benefit
                           # from setting aside frames"): M 42's 185 would have lost 58 to the step rule


def organize_subs(t: Target | None, conv_txt: Path) -> tuple[set[str], str]:
    """SUB ORGANIZATION (owner 2026-11-29; the plan's sub step, formerly "Sub quality discard"):
    which subs take part in this stack. Each sub's footprint on the pinned frame is predicted from its
    own header (tools/footprint.py: pointing + field rotation, 0.5 deg on plate solves) and the subs are
    counted on a grid over the pinned frame. Where that count falls sharply inside the picture -- a
    thin stack with one odd night, like IC 1712's 10 subs turned 37 deg beside 15 upright -- the stack
    shows that night's edge as a band no crop can fix. So, while the count falls more than
    SUB_ORG_STEP_MAX of the subs across one grid cell, the least-covering sub is HELD OUT: not deleted,
    not moved, it stays staged and is judged again on every re-stack, so new subs that bridge the gap
    bring it back (owner: "simply wait until we take another image of the target"). A long swung stack
    whose edges fall everywhere changes gently and keeps every sub."""
    import re
    import cv2
    import numpy as np
    if t is None or not conv_txt.exists():
        return set(), "sub organization: no conversion list"
    sys.path.insert(0, str(ROOT / "tools"))
    import footprint as FP
    from astropy.io import fits as _f
    paths = [Path(m.group(1)) for m in re.finditer(r"'(.+?)' -> ", conv_txt.read_text(encoding="utf-8", errors="replace"))]
    try:
        pin = (_local_dir(t) / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        pin = ""
    pin_path = next((p for p in paths if p.name == pin), None)
    if pin_path is None or len(paths) < 4:
        return set(), "sub organization: no pinned sub among these (every sub takes part)"
    ref = FP.header_frame(_f.getheader(str(pin_path)))
    if ref is None:
        return set(), "sub organization: the pinned sub's header cannot place it (every sub takes part)"
    names, grids, rots = [], [], []
    for p in paths:
        try:
            fr = FP.header_frame(_f.getheader(str(p)))
        except Exception:                                      # noqa: BLE001
            fr = None
        if fr is not None:
            names.append(p.name)
            grids.append(FP.grid(fr, ref))
            rots.append(((fr["rot"] - ref["rot"] + 180.0) % 360.0) - 180.0)
    if len(grids) < 4:
        return set(), "sub organization: too few placeable subs (every sub takes part)"
    if len(grids) >= SUB_ORG_THIN:
        return set(), (f"sub organization: {len(grids)} subs -- a long stack bridges its own gaps, every sub "
                       f"takes part")
    G = np.stack(grids).astype(np.float32)
    cover = G.mean(axis=(1, 2))
    keep = np.ones(len(names), bool)
    # 1. the ANGLE (owner: "set aside subs that have a considerable angle difference from the majority"):
    # rotations that split into separate groups (a gap > SUB_ORG_ANGLE_GAP) -> only the largest group
    # stacks. A swing through the night is continuous, has no gap, and keeps every sub.
    r = np.array(rots)
    order = np.argsort(r)
    cuts = [i + 1 for i in range(len(r) - 1) if r[order[i + 1]] - r[order[i]] > SUB_ORG_ANGLE_GAP]
    groups = np.split(order, cuts) if cuts else [order]
    angle_note = ""
    if len(groups) > 1:
        # the PINNED frame's own group, always: the picture is laid out on the pinned frame, so any other
        # group cannot fill it. NGC 7160's 15 + 15 split kept the turned half (2026-11-29); NGC 6664's
        # 10 at +25 deg beside the pin's 9 at 0 kept the 10 -- cloudy ones -- held out the 9 clear frames
        # including the pin, and left black wedges with red edges round a turned rectangle (2026-11-30).
        # The largest group decides only when the pin is not among these subs.
        pin_i = names.index(pin) if pin in names else -1
        pin_g = next((g for g in groups if pin_i in set(g.tolist())), None)
        big = pin_g if pin_g is not None else max(groups, key=len)
        if len(big) >= max(3, SUB_ORG_MIN_KEEP * len(names)):
            keep[:] = False
            keep[big] = True
            most = max(len(g) for g in groups)
            angle_note = (f"{len(names) - len(big)} sub(s) turned away from the pinned frame's "
                          f"{float(np.median(r[big])):+.0f} deg ({', '.join(f'{float(np.median(r[g])):+.0f} deg x{len(g)}' for g in groups if g is not big)})"
                          + (f" [the pin's group is the smaller one: tools/choose_pin.py can re-pin on the larger]"
                             if len(big) < most else "") + "; ")
    kern = np.ones((3, 3), np.uint8)

    def step(k):
        C = G[k].sum(axis=0)
        jump = cv2.dilate(C, kern) - cv2.erode(C, kern)
        return float(jump[1:-1, 1:-1].max()) / max(int(k.sum()), 1)
    s0 = st_ = step(keep)
    while st_ > SUB_ORG_STEP_MAX and keep.sum() > max(3, SUB_ORG_MIN_KEEP * len(names)):
        cand = np.where(keep)[0]
        keep[cand[np.argmin(cover[cand])]] = False
        st_ = step(keep)
    held = {n for n, k in zip(names, keep) if not k}
    if not held:
        return held, f"sub organization: every sub takes part (the sub count changes at most {s0:.0%} across a cell)"
    return held, (f"sub organization: {len(held)} of {len(names)} subs HELD OUT -- {angle_note}the sub count's sharpest "
                  f"step {s0:.0%} -> {st_:.0%}; held, not deleted: judged again on every re-stack")


def _run_cloud_weighted(script_path: Path, work_clean: Path, t: Target | None = None,
                        filter: str = "all") -> None:
    """The plan's stack: Siril converts, registers and resamples (and drops trailed frames); the
    stack line is replaced by pipeline/cloud_weight_stack.py on the registered sequence, written
    under the stack's own -out name; the rest of the script (load, orientation, crop, save) runs
    as before. Each frame's own sky and cloud glow come off inside it, so frame_sky's A/B is not
    needed. Used by stack() and by supersample.py's 2x batches alike.

    `filter` is passed to cloud_weight_stack: all (default, unchanged) or LP/IRCUT only."""
    import re
    lines = script_path.read_text(encoding="utf-8").splitlines(keepends=True)
    k = next(i for i, ln in enumerate(lines) if ln.startswith("stack r_"))
    rseq = lines[k].split()[1]
    out = re.search(r"-out=(\S+)", lines[k]).group(1)
    part_a = script_path.with_name(script_path.stem + "_a.ssf")
    part_b = script_path.with_name(script_path.stem + "_b.ssf")
    part_a.write_text("".join(lines[:k]), encoding="utf-8")
    part_b.write_text("requires 1.4.0\nsetext fits\n"
                      f"cd \"{work_clean.resolve()}\"\n" + "".join(lines[k + 1:]), encoding="utf-8")
    _prog = (lambda s: __import__("progress").step(t.id, s)) if t is not None else (lambda s: None)
    _prog("register")
    # the Seestar's own residual pattern off every sub between Siril's convert and its register
    # (owner 2026-11-29, frame edges: "Make sure that everything is golden"; instrument_correction.py)
    ri = next((i for i, ln in enumerate(lines[:k]) if ln.startswith("register ")), None)
    cv = next((ln for ln in lines[:k] if ln.startswith("convert ")), None)
    if ri is not None and cv is not None:
        seq_name = cv.split()[1]
        cds = [ln for ln in lines[:ri] if ln.startswith("cd ")]
        part_a0 = script_path.with_name(script_path.stem + "_a0.ssf")
        part_a0.write_text("".join(lines[:ri]), encoding="utf-8")
        part_a.write_text("requires 1.4.0\nsetext fits\n" + (cds[-1] if cds else "") + "".join(lines[ri:k]),
                          encoding="utf-8")
        _run([SIRIL_CLI, "-s", str(part_a0.resolve())], timeout=3600)
        import instrument_correction as IC
        print("  " + IC.apply(work_clean, seq_name), flush=True)
    _run([SIRIL_CLI, "-s", str(part_a.resolve())], timeout=3600)
    import cloud_weight_stack as CW
    CW.SKY_WAVES = CLUSTER_SKY_WAVES if (t is not None and t.preset == "cluster") else None
    try:                                                         # the Stack node's Pinned controls (Pipelines)
        import node_settings as _NS
        _pin = lambda k: _NS.get("stack", k) or "auto"
        if _pin("sky_waves") != "auto":
            CW.SKY_WAVES = float(_pin("sky_waves"))
        CW.T_MIN = 0.05 if _pin("cloud_weight_floor") == "auto" else float(_pin("cloud_weight_floor"))
        CW.EDGE_PROFILE = _pin("edge_profile") != "off"
        CW.EVEN_NOISE = _pin("even_noise") != "off"
        print(f"  stack controls: sky waves {CW.SKY_WAVES or 'default'}, "
              f"cloud weight floor {CW.T_MIN}, edge profile {CW.EDGE_PROFILE}, even noise {CW.EVEN_NOISE}", flush=True)
    except Exception as _e:                                      # noqa: BLE001 -- a pin never stops a stack
        print(f"  stack controls not read ({type(_e).__name__}): defaults", flush=True)
    _prog("cloud_stack")
    held = {p.name for p in (ROOT / "disposal" / "discarded_subs").glob("*/*.fit*")}
    _prog("sub_organization")
    _cv = next((ln for ln in lines[:k] if ln.startswith("convert ")), None)
    hold, _said = organize_subs(t, work_clean / f"{_cv.split()[1]}_conversion.txt") if _cv else (set(), "")
    if _said:
        print("  " + _said, flush=True)
    _prog("cloud_stack")
    info = CW.stack(work_clean / f"{rseq}.seq", work_clean / f"{out}.fits", discarded=held, hold=hold,
                    filter=filter)
    if filter != "all":
        # A per-filter cache master needs its own audit trail: the frames it
        # actually holds, and their filter.  Written beside work_clean's copy;
        # stack() moves it beside the cache master.
        import json as _json
        names = [n for n in (info.get("names") or []) if n not in set(info.get("held") or ())]
        (work_clean / f"{out}.subs.json").write_text(
            _json.dumps({"filter": filter, "subs": {n: "" for n in names}}, indent=1) + "\n",
            encoding="utf-8", newline="\n")
    print(f"  cloud-weighted stack: {info['n_used']} frames, median clearness {info['clear_median']:.2f}, "
          f"{info['n_clouded']} clouded somewhere, worth {info['n_eff']:.1f} clear frames")
    _prog("stack_finish")
    _run([SIRIL_CLI, "-s", str(part_b.resolve())], timeout=3600)


def _frame_sky_version() -> int:
    import frame_sky
    return frame_sky.VERSION


def _target_radec(t: Target) -> tuple[float, float]:
    def deg(s: str, hours: bool) -> float:
        sign = -1.0 if s.strip().startswith("-") else 1.0
        a, b, c = (abs(float(x)) for x in s.strip().lstrip("+-").split(":"))
        v = a + b / 60 + c / 3600
        return sign * v * (15.0 if hours else 1.0)
    return deg(t.ra, True), deg(t.dec, False)


def _catalogue_major(t: Target) -> float | None:
    """The subject's major axis in arcmin from OpenNGC, or None."""
    import re
    key = re.sub(r"\s+", "", t.obj_name).upper()
    try:
        objs = json.loads((ROOT / "data" / "openngc.json").read_text(encoding="utf-8"))["objects"]
    except (OSError, ValueError, KeyError):
        return None
    for o in objs:
        names = [o.get("id"), o.get("name"), *(o.get("aliases") or [])]
        if any(n and re.sub(r"\s+", "", n).upper() == key for n in names):
            return o.get("majAxisArcmin")
    return None


def _catalogue_type(t: Target) -> str | None:
    """The subject's object type from OpenNGC ("HII Region", "Reflection Nebula", ...), or None."""
    import re
    key = re.sub(r"\s+", "", t.obj_name).upper()
    try:
        objs = json.loads((ROOT / "data" / "openngc.json").read_text(encoding="utf-8"))["objects"]
    except (OSError, ValueError, KeyError):
        return None
    for o in objs:
        names = [o.get("id"), o.get("name"), *(o.get("aliases") or [])]
        if any(n and re.sub(r"\s+", "", n).upper() == key for n in names):
            return o.get("type")
    return None


# owner 2026-12-03, IC 1287: "Since IC 1287 isn't an emission nebula, we need to make sure it is not too bright as
# that will cause the pastel colorings and amplification of weird noise." The big-frame nebula tone (sky 0.10) is for
# emission nebulae; on a reflection field the "line light" it measures is Milky Way dust, lifted into a brown sky.
NOT_EMISSION = {"Reflection Nebula", "Dark Nebula"}


def stack_recipe(n_frames: int, classic: bool = False, sky: bool = False) -> str:
    """What a master was made WITH, short enough to store and compare.

    The gate already re-stacks when the subs change or the pinned frame
    moves. A recipe change is the third thing that makes a master no
    longer what the target should be, and it was the one nobody could see:
    tonight's pixfrac fix would have sat in the code while every existing
    master went on carrying the band it was built with.
    """
    tail = f" sky=frame{_frame_sky_version()}" if sky else ""
    if classic or 0 < n_frames < CLASSIC_BELOW:
        return "classic rej=w3/3 norm=addscale" + tail
    return (f"drizzle pf={drizzle_pixfrac(n_frames):.2f} "
            f"rej=w3/3 norm=addscale" + tail)


# What every master built before 2026-09-21 was made with. A manifest
# without a "recipe" was written by that code, so this is a statement of
# fact about those files rather than a default.
LEGACY_RECIPE = "drizzle pf=0.70 rej=w3/3 norm=addscale"


def _clear_stack_scratch(work_clean: Path) -> str:
    """Drop the LAST run's sequences before this one starts.

    `_drop_stack_scratch` deliberately leaves everything behind when a stack
    fails, so the failure can be looked at. The cost is that the next run of
    the same target starts on a disk still holding it, and these are not
    small: the killed NGC 6960 run of 2026-09-20 left a 117 GB registered
    sequence, and the re-run needed 174 GB for its own. 236 GB free, 291 GB
    wanted — the disk would have filled mid-drizzle for the second night
    running.

    Clearing it HERE rather than at the end keeps both properties: a failed
    stack still has its evidence on disk afterwards, and it is thrown away
    at the one moment that says it is no longer wanted, which is the
    decision to stack that target again.

    Everything in work_clean is rebuilt by `convert` on this very run, so
    nothing is lost that is not immediately remade.
    """
    if not work_clean.exists():
        return ""
    freed = 0
    for f in work_clean.rglob("*"):
        if f.is_file() and f.suffix.lower() in (".fits", ".fit", ".seq", ".ser"):
            try:
                n = f.stat().st_size
                f.unlink()
                freed += n
            except OSError:
                pass            # held open by something: leave it, say nothing
    if freed <= 1e9:
        return ""
    return (f"  cleared {freed / 1e9:.1f} GB left by the previous stack of "
            f"this target")


def _drop_stack_scratch(work_clean: Path, master: Path) -> None:
    """Delete the converted/calibrated/registered sequences after stacking.

    They are ~5 GB per target and reconstructible from subs/ in seconds, but
    nothing was deleting them: 11 GB had accumulated across the targets that
    had been stacked, and restacking the whole catalogue would have added
    ~175 GB. Only ever runs once the master exists on disk, so a failed
    stack keeps its evidence.
    """
    if not master.exists() or not work_clean.exists():
        return
    freed = 0
    for f in work_clean.rglob("*"):
        if f.is_file() and f.suffix.lower() in (".fits", ".fit", ".seq", ".ser"):
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError as e:
                print(f"  (could not remove {f.name}: {e})")
    if freed:
        print(f"  cleaned {freed / 1e9:.1f} GB of stacking scratch from "
              f"{work_clean.name}/")


# Background extraction removes only the SLOW part of GraXpert's background (owner,
# 2026-11-26: "make it such that the extraction is low frequency ... 1 or 1/2 sine wave
# background change instead of targeting the stars and galaxy"; "stars and galaxy are
# high frequency content that is not simply the moon glow or light pollution at the
# horizon"). GraXpert's AI model followed a big subject's disk: it took 40-45% of the
# subject's light on M 31, M 33 and M 42. Its model's part up to HALF a wave across the
# frame per axis takes -2..+1% and leaves the sky as flat (x0.99-1.05); a full wave still
# followed M 42's nebula (31%). experiments/review_fixes_2026-11-26/bgext_lowfreq.py.
# SUPERSEDED the same night by DBE (below): stretched hard, the half wave's 4 terms left
# dark bands below M 33, M 8 and M 31 and light strips at the bottom.
BGEXT_WAVES = 0.0            # 0 = off (GraXpert's model as it is, unless DBE)

# Dynamic background extraction (owner approved 2026-11-26, shipping_review/
# 2026-11-26_dynamic_background_extraction). GraXpert's model is kept as the sky OUTSIDE
# the subject's zone: its catalogue size (OpenNGC major/minor axis) placed by the plate
# solve, x DBE_MARGIN; galaxies an ellipse turned to their bright inner isophote's measured
# angle, everything else a circle (catalogue boxes carry no angle). Inside the zone the
# smoothest surface that meets that sky is subtracted (minimum curvature: a biharmonic
# solve on a ~455-cell grid). Subject light taken: M 31 37% -> 8%, M 33 39% -> 28%,
# M 42 34% -> 0%; the sky as flat as GraXpert's. No catalogue size, no plate solve or too
# little sky: GraXpert's own. experiments/review_fixes_2026-11-26/bgext_dbe.py.
BGEXT_DBE = True
DBE_MARGIN = 1.75    # GraXpert's model stays raised by the subject's halo to ~2x its
                     # catalogue size (M 33 +0.5 x pixel noise at 2x); at 2.5x M 31 has
                     # 14% sky left and the fill swings into a dark blob
DBE_MIN_SKY = 0.35   # the zone shrinks (to 1x at least) until this share of the frame is sky
# stamped into every extraction's header (BGMETHOD): a kept extraction made another way
# is stale (supersample reuses its 2x extraction otherwise)
# THE PLAN in production (owner 2026-11-28: plan v3 approved on M 42, IC 1287, M 8, M 27): one
# switch. True = every render adds PLAN_ARGS[class] (a photo's own PER_TARGET_ARGS still win), the
# background is PLAN_BGEXT (the sky-only fit), and a RESTACK pins the median plate-solved sub
# (registration_record.median_ref; reference_frame.txt is rewritten to it so framing stays put
# after). False = production exactly as before the plan.
USE_PLAN = True        # ON 2026-11-28 (owner: "start ... doing all the renders for all photos in the album")
# 2x processing (drizzle 2x, supersample.py): OFF since 2026-12-01. Measured over the 2026-11-30 re-render:
# the drizzle guard shipped the 1x render for 41 of 41 targets (2x fine colour grain +26% median), and
# 2x stars came out 23% WIDER (56 targets, never sharper), at ~2/3 of a big target's time and ~420 GB
# of scratch a batch. Siril's docs advise CFA drizzle at scale 1 for OSC data. Owner: "stop and resume
# the pipeline without drizzle so we are not wasting time on heavy targets". True brings it back.
SUPERSAMPLE = False
BGEXT_TAG = ("skyfit2" if USE_PLAN else f"dbe {DBE_MARGIN:g}" if BGEXT_DBE else
             f"wave {BGEXT_WAVES:g}" if BGEXT_WAVES > 0 else "graxpert")


def bgext_current(path: Path) -> bool:
    """`path` is an extraction made by today's method."""
    from astropy.io import fits as _fits
    try:
        return _fits.getheader(str(path)).get("BGMETHOD") == BGEXT_TAG
    except (OSError, ValueError):
        return False


def _lowfreq_basis(h: int, w: int, kmax: int):
    import numpy as np
    y = (np.arange(h) + 0.5) / h
    x = (np.arange(w) + 0.5) / w
    by = [np.cos(np.pi * k * y) for k in range(kmax + 1)]
    bx = [np.cos(np.pi * k * x) for k in range(kmax + 1)]
    return np.stack([np.outer(a, b) for a in by for b in bx], -1)


def lowfreq_background(master: Path, ext: Path, waves: float = BGEXT_WAVES) -> str:
    """Rewrite `ext` (GraXpert's extraction of `master`) as master minus the slow part of
    GraXpert's model: a 2D cosine series up to `waves` waves per axis, fitted on the sky
    (the subject zone, the connected light 3 sigma above the sky that reaches the frame
    centre plus ~80 px, gets no weight; nor do empty borders)."""
    import cv2
    import numpy as np
    from astropy.io import fits as _fits
    mas = _fits.getdata(str(master)).astype(np.float32)
    hdr = _fits.getheader(str(ext))
    ext_d = _fits.getdata(str(ext)).astype(np.float32)
    if mas.shape != ext_d.shape or mas.ndim != 3:
        return f"kept GraXpert's own (shapes {mas.shape} / {ext_d.shape})"
    C, H, W = mas.shape
    kmax = int(round(2 * waves))
    model = mas - ext_d
    # the subject, on a quarter-size copy of the extracted frame (picture rows)
    q = cv2.resize(ext_d.mean(axis=0)[::-1], (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(q, (0, 0), 10)
    lo = g <= np.percentile(g, 40)
    sky = float(np.median(g[lo]))
    nz = 1.4826 * float(np.median(np.abs(g[lo] - sky)))
    m = (g > sky + 3.0 * max(nz, 1e-12)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    cen = np.zeros(m.shape, bool)
    cen[m.shape[0] // 4:3 * m.shape[0] // 4, m.shape[1] // 4:3 * m.shape[1] // 4] = True
    subj = np.zeros(m.shape, bool)
    for i in range(1, n):
        comp = lab == i
        if st[i, cv2.CC_STAT_AREA] >= 0.002 * m.size and (comp & cen).any():
            subj |= comp
    grow = cv2.dilate(subj.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    h8, w8 = H // 8, W // 8
    wt = 1.0 - cv2.resize(grow.astype(np.float32), (w8, h8), interpolation=cv2.INTER_AREA)[::-1]
    valid = cv2.resize((mas.mean(axis=0) > 0).astype(np.float32), (w8, h8), interpolation=cv2.INTER_AREA)
    wt = wt * (valid > 0.99)
    if wt.sum() < 50:
        return "kept GraXpert's own (no sky left to fit on)"
    B8 = _lowfreq_basis(h8, w8, kmax).reshape(-1, (kmax + 1) ** 2)
    Bf = _lowfreq_basis(H, W, kmax)
    sw = np.sqrt(wt.ravel())[:, None]
    out = np.empty_like(mas)
    for c in range(C):
        m8 = cv2.resize(model[c], (w8, h8), interpolation=cv2.INTER_AREA).ravel()
        coef, *_ = np.linalg.lstsq(B8 * sw, m8 * sw[:, 0], rcond=None)
        out[c] = np.where(mas[c] != 0, mas[c] - (Bf @ coef).astype(np.float32), 0.0)
    tmp = ext.with_name(ext.stem + "_lowfreq_tmp.fits")
    _fits.writeto(str(tmp), out, header=hdr, overwrite=True)
    os.replace(tmp, ext)
    return (f"kept only the slow part of GraXpert's background (up to {waves:g} wave across the "
            f"frame); subject zone {100 * float(subj.mean()):.0f}% of the frame left out of the fit")


def _dbe_target(path: Path):
    """The target whose file this is (siril/<id>/...), or None."""
    parts = Path(path).resolve().parts
    low = [p.lower() for p in parts]
    if "siril" not in low:
        return None
    i = len(low) - 1 - low[::-1].index("siril")
    return TARGETS.get(parts[i + 1]) if i + 1 < len(parts) else None


DBE_COVER_TERMS_TARGETS = {"m8", "ngc7293"}   # owner-confirmed with the coverage-step fit (12-04)
DBE_FILL = 0.8          # a nebula at least this share of the frame's short side "fills the frame"
DBE_FILL_WAVES = 0.5    # ... and gets the gentle sky fit


def _dbe_waves(t, master: Path) -> float:
    """Owner 2026-12-04 (NGC 7000 "is so very close ... it is just missing the main part of the nebula"): DBE's fit detail
    by measurement. A nebula that fills the frame (catalogue size >= DBE_FILL of the frame's short side, from the master's
    plate solve) has its glow everywhere, so a 1.5-wave surface takes it for sky (NGC 7000, 40 subs: 8% of the glow kept;
    0.5 waves 76%). It gets DBE_FILL_WAVES; everything else keeps sky_background.WAVES."""
    import sky_background
    w0 = sky_background.WAVES
    try:
        if t is None or t.preset != "nebula":
            return w0
        body = _dbe_body(t)
        if not body:
            return w0
        from astropy.io import fits as _fits
        from astropy.wcs import WCS
        m1 = ROOT / "siril" / t.id / "output" / f"{t.id}_master.fits"
        h = _fits.getheader(str(m1 if m1.exists() else master))
        shape = (int(h["NAXIS2"]), int(h["NAXIS1"]))
        got = _dbe_wcs(t, m1 if m1.exists() else master, shape, solve=False)   # the solve lives beside the master
        if not got:
            return w0
        w, k = got
        sc = w.proj_plane_pixel_scales()
        short = min(shape) * float(sc[0].to("arcmin").value) / max(float(k), 1e-9)
        if short <= 0:
            return w0
        fill = body[0] / short
        if fill >= DBE_FILL:
            print(f"  DBE: {t.obj_name} fills the frame ({body[0]:.0f}' vs {short:.0f}' short side): "
                  f"gentle sky fit, {DBE_FILL_WAVES} waves", flush=True)
            return DBE_FILL_WAVES
    except Exception as e:                                   # noqa: BLE001
        print(f"  DBE: frame fill not measured ({type(e).__name__}: {e}); {w0} waves", flush=True)
    return w0


def _dbe_body(t):
    """(major, minor) in arcmin and the catalogue entry of the target, or None."""
    sys.path.insert(0, str(ROOT / "tools"))
    import field_identity as FI
    bodies, _ = FI.load_bodies()
    want = {t.obj_name.replace(" ", "").upper(), t.id.upper()}
    for b in bodies:
        keys = {str(k).replace(" ", "").upper() for k in [b.get("id")] + list(b.get("aliases") or []) if k}
        maj = FI._size_arcmin(b)
        if keys & want and maj > 0 and b.get("ra") is not None and b.get("dec") is not None:
            mn = float(b.get("minAxisArcmin") or 0) or maj
            return maj, mn, b
    return None


def _dbe_wcs(t, master: Path, shape: tuple[int, int], solve: bool = True):
    """(celestial WCS, its px -> `shape` px factor) from the first plate-solved file of the
    target covering the same frame (the file itself, the 1x master, the render's work
    files; a 2x master uses the 1x solve scaled). None solved: ASTAP-solves the 1x master
    in place, as stack_preview does."""
    from astropy.io import fits as _fits
    from astropy.wcs import WCS
    H, W = shape
    d = ROOT / "siril" / t.id
    m1 = d / "output" / f"{t.id}_master.fits"
    for p in [Path(master), m1] + sorted((d / "work_prot").glob("*.fits")):
        try:
            h = _fits.getheader(str(p))
        except (OSError, ValueError):
            continue
        if "CTYPE1" not in h or not ("CD1_1" in h or "CDELT1" in h):
            continue
        h0, w0 = int(h.get("NAXIS2", 0) or 0), int(h.get("NAXIS1", 0) or 0)
        if not h0 or not w0:
            continue
        s = W / w0
        if abs(H / h0 - s) <= 0.01 * s:
            return WCS(h).celestial, s
    if solve and m1.exists():
        try:
            from astap_presolve import presolve
            if presolve(m1, t.ra, t.dec, quiet=True):
                return _dbe_wcs(t, master, shape, solve=False)
        except Exception:                                    # noqa: BLE001
            pass
    return None, 0.0


def _dbe_angle(lum_g, xg: float, yg: float, r: float) -> float:
    """Long-axis angle (rad, x -> y) of a galaxy's bright inner isophote on the grid: on a
    star-free copy, the light above halfway between the sky and the centre's level, the
    piece holding the centre, within the minor radius (so the frame never clips it)."""
    import cv2
    import numpy as np
    q = cv2.medianBlur(lum_g.astype(np.float32), 5)
    h, w = q.shape
    cx, cy = min(max(int(round(xg)), 0), w - 1), min(max(int(round(yg)), 0), h - 1)
    sky = float(np.percentile(q, 20))
    top = float(q[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].mean())
    m = (q > sky + 0.5 * (top - sky)).astype(np.uint8)
    _, lab = cv2.connectedComponents(m, connectivity=8)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (xx - xg) ** 2 + (yy - yg) ** 2 <= r ** 2
    k = lab[cy, cx]
    sel = (lab == k) & inside if k > 0 else inside & (m > 0)
    if sel.sum() < 10:
        return 0.0
    X, Y = xx[sel] - xx[sel].mean(), yy[sel] - yy[sel].mean()
    return 0.5 * math.atan2(2 * float((X * Y).mean()), float((X * X).mean() - (Y * Y).mean()))


def dbe_background(master: Path, ext: Path) -> str:
    """Rewrite `ext` (GraXpert's extraction of `master`) as master minus DBE's background:
    GraXpert's model outside the subject's zone, the smoothest surface under it."""
    import cv2
    import numpy as np
    import scipy.sparse as sp
    from astropy.io import fits as _fits
    from astropy.wcs.utils import proj_plane_pixel_scales
    from scipy.sparse.linalg import splu
    t = _dbe_target(master)
    if t is None:
        return "kept GraXpert's own (not a target's master)"
    mas = _fits.getdata(str(master)).astype(np.float32)
    hdr = _fits.getheader(str(ext))
    ext_d = _fits.getdata(str(ext)).astype(np.float32)
    if mas.shape != ext_d.shape or mas.ndim != 3:
        return f"kept GraXpert's own (shapes {mas.shape} / {ext_d.shape})"
    C, H, W = mas.shape
    size = _dbe_body(t)
    if size is None:
        return "kept GraXpert's own (no catalogue size)"
    maj_am, min_am, body = size
    wcs, s = _dbe_wcs(t, master, (H, W))
    if wcs is None:
        return "kept GraXpert's own (no plate solve)"
    g = max(8, int(round(max(H, W) / 455)))                 # solve grid: g px per cell
    h, w = H // g, W // g
    sc = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0 / s     # arcsec per px here
    x0, y0 = (float(v) for v in wcs.world_to_pixel_values(float(body["ra"]) * 15.0, float(body["dec"])))
    xg, yg = ((x0 + 0.5) * s) / g - 0.5, ((y0 + 0.5) * s) / g - 0.5    # FITS rows, grid cells
    maj, mn = maj_am * 60 / sc / g, min_am * 60 / sc / g
    lum_g = cv2.resize(ext_d.mean(axis=0), (w, h), interpolation=cv2.INTER_AREA)
    ang, how = 0.0, "circle"
    if t.preset == "galaxy" and mn < 0.8 * maj:
        ang, how = _dbe_angle(lum_g, xg, yg, mn / 2), "ellipse"
    else:
        mn = maj
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - xg) * math.cos(ang) + (yy - yg) * math.sin(ang)
    v = -(xx - xg) * math.sin(ang) + (yy - yg) * math.cos(ang)
    r2 = (u / (maj / 2)) ** 2 + (v / (mn / 2)) ** 2          # 1 = the catalogue size
    valid = cv2.resize((mas.mean(axis=0) != 0).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_AREA) > 0.99
    k = DBE_MARGIN
    while True:
        z = r2 <= k * k
        sky = float((valid & ~z).sum()) / max(float(valid.sum()), 1.0)
        if sky >= DBE_MIN_SKY or k <= 1.0:
            break
        k = round(max(1.0, k - 0.1), 2)
    what = f"{how} {maj_am:g}' x {(min_am if how == 'ellipse' else maj_am):g}' x{k:g}"
    if sky < DBE_MIN_SKY:
        return f"kept GraXpert's own (the {what} leaves {100 * sky:.0f}% of the frame as sky)"
    if not (z & valid).any():
        return "kept GraXpert's own (the subject is outside the frame)"
    # (W + D'D) S = W B: GraXpert's model B where it is sky (W = 1), only the curvature
    # (D = 5-point Laplacian, mirrored edges) under the zone and on empty borders
    def lap1(n):
        e = np.ones(n)
        L = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], shape=(n, n)).tolil()
        L[0, 0] = L[-1, -1] = -1
        return L.tocsr()
    D = sp.kron(lap1(h), sp.identity(w)) + sp.kron(sp.identity(h), lap1(w))
    wt = (valid & ~z).astype(np.float64)
    lu = splu((sp.diags(wt.ravel()) + D.T @ D).tocsc())
    zf = cv2.resize(cv2.GaussianBlur(z.astype(np.float32), (0, 0), 2), (W, H),
                    interpolation=cv2.INTER_LINEAR)
    out = np.empty_like(mas)
    for c in range(C):
        model = mas[c] - ext_d[c]
        b = cv2.resize(model, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
        sg = lu.solve((wt * b).ravel()).reshape(h, w).astype(np.float32)
        S = cv2.resize(sg, (W, H), interpolation=cv2.INTER_CUBIC)
        out[c] = np.where(mas[c] != 0, mas[c] - (model * (1 - zf) + S * zf), 0.0)
    tmp = ext.with_name(ext.stem + "_dbe_tmp.fits")
    _fits.writeto(str(tmp), out, header=hdr, overwrite=True)
    os.replace(tmp, ext)
    return (f"DBE: GraXpert's sky kept outside the subject's {what} "
            f"({100 * float(z.mean()):.0f}% of the frame), the smoothest surface under it")


# The plan's background step (owner 2026-11-28: "I just want DBE to remove sky glow and ignore the
# higher frequency content ... I don't want any of the dots and nebula in the DBE extraction", and no
# focus region): pipeline/sky_background.py, a smooth fit to the master's own star-free sky samples,
# rejected by value. Production keeps GraXpert + DBE until the owner approves the plan.
PLAN_BGEXT = "skyfit"


# photos whose sky needs the LOCAL fit at this many boxes (owner 2026-12-14, both CONFIRMED): IC 1712 = a strip of stray light
# on the 12-11 night that the 1.5-wave sky cannot follow (5.2 -> 0.9 levels left), NGC 869 = cloud in all 9 frames (3.2 -> 1.5)
DBE_LOCAL_BOXES_TARGETS = {"ic1712": 160, "ngc869": 160}


def graxpert_bgext(master: Path, out: Path, method: str = "") -> None:
    try:                                                   # DUAL-BAND TAPS (owner 12-10): only when the graph's HC/OC
        import dualband_taps as _DBT                       # pipes ask; writes linear taps + their conditioner layers
        _DBT.prepare(master)
    except Exception as _e:                                # noqa: BLE001 -- a tap request never stops a run
        print(f"  dual-band taps skipped ({type(_e).__name__}: {_e})", flush=True)
    try:                                                   # FILTER CONDITIONER (owner 12-10): the secondary lane's layer,
        import filter_conditioner as _FCO                  # written beside the base before the ratio mixer reads it
        _FCO.prepare(master)
    except Exception as _e:                                # noqa: BLE001 -- the conditioner never stops a run
        print(f"  filter conditioner skipped ({type(_e).__name__}: {_e})", flush=True)
    try:                                                   # FILTER COMBINE (owner 12-09/10): the conditioner layers mixed
        import filter_combine as _FC                       # into R,G,B on the base master, where the chosen pipeline has it on
        master = _FC.prepare(master)
    except Exception as _e:                                # noqa: BLE001 -- the combine never stops a run
        print(f"  filter combine skipped ({type(_e).__name__}: {_e})", flush=True)
    if not method:                                         # the chosen pipeline's Background node (owner 12-07, Bare reference)
        try:
            sys.path.insert(0, str(ROOT / "tools"))
            import pipeline_test as _PT
            tt_ = TARGETS.get(master.parent.parent.name)
            method = str(_PT.node_setting(tt_.preset, "bgext", "--bgext-method") or "") if tt_ else ""
        except Exception:                                  # noqa: BLE001
            method = ""
    method = method or (PLAN_BGEXT if USE_PLAN else "")
    NT.stamp_if("bgext", "ran", f"method {method or 'GraXpert default'} on {Path(master).name}")
    """GraXpert AI background extraction on the linear master, then (BGEXT_DBE) its model
    is kept only as the sky around the subject's catalogue zone; under the zone the
    smoothest surface that meets it is subtracted."""
    if method == "skyfit":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sky_background
        out.unlink(missing_ok=True)
        tt = TARGETS.get(master.parent.parent.name)            # siril/<id>/output/<master>
        cl = bool(tt and tt.preset == "cluster")
        # clusters: the sky that follows the star-free sky itself (sky_background.fit_local): thin
        # cloudy clusters' broad unevenness 3-9x flatter (NGC 6469 0.00054 -> 0.00006); a cluster is
        # points of light, so nothing of the subject is in it
        # galaxies: a broad glow coming in from an edge is sky, never the (compact) subject (owner
        # 2026-11-29, M 81's blue lower-left glow); nebula fields are left alone -- there an edge-touching
        # glow can be the nebula itself (M 8, NGC 7000, IC 2118)
        waves = _dbe_waves(tt, master)
        # owner 2026-12-04 (M 8 "the alt az streaks ... are very systematic"; no crop -- it would cut off the Trifid):
        # DBE fits the coverage step for these photos (sky_background.COVER_TERMS; M 8 edge band -0.47 -> -0.26 sigma)
        _cover0 = sky_background.COVER_TERMS                  # a caller's own switch (Pipeline compare / run_pipeline) is kept;
        if tt is not None and tt.id in DBE_COVER_TERMS_TARGETS and _cover0 == "auto":   # the photo's own setting, unless
            sky_background.COVER_TERMS = True                                            # the caller chose one
        _local0 = sky_background.LOCAL_BOXES                  # < 0 = nobody chose: the photo's own box count, if it has one
        if tt is not None and _local0 < 0:
            sky_background.LOCAL_BOXES = DBE_LOCAL_BOXES_TARGETS.get(tt.id, _local0)
        try:
            info = sky_background.extract(master, out, waves=waves, local=cl,
                                          edge_glow=False)   # OFF: on M 31 it took the outer disk / M 110 for
                                          # glow, and missed most of M 81's glow (joined to the middle); needs a
                                          # better test before it runs (2026-11-29)
        finally:
            sky_background.COVER_TERMS = _cover0
            sky_background.LOCAL_BOXES = _local0
        if tt is not None and (info.get("row_bands") or {}).get("rows"):
            import adaptive_log
            adaptive_log.record("row_bands" + ("_2x" if "_2x" in master.name else ""), tt.id,
                                info["row_bands"].get("band_over_noise"), None, band_rms=info["row_bands"].get("band_rms"))
        if cl and tt is not None and info.get("curve"):
            import adaptive_log
            adaptive_log.record("cluster_sky_blur" + ("_2x" if "_2x" in master.name else ""), tt.id,
                                info.get("blur_boxes"), info.get("curve"), box_px=info.get("box_px"))
            info = {k: v for k, v in info.items() if k != "curve"}
        print(f"→ sky-only background (no AI, no zone): {info}", flush=True)
        return
    if method.startswith("siril") and method[5:].isdigit():
        # Siril's OWN background extraction, polynomial of the given degree (owner 2026-12-06: "Render the full NGC7000
        # with degree 1 DBE" -- official tools over our own; Siril's docs: a nebula that fills the frame gets a
        # low-degree model). `help subsky` (Siril 1.4): subsky { -rbf | degree } [-samples=20] [-tolerance=1.0]
        deg = int(method[5:])
        out.unlink(missing_ok=True)
        ssf = master.parent / "_subsky.ssf"
        ssf.write_text(f"requires 1.4.0\nsetext fits\ncd \"{master.parent.resolve().as_posix()}\"\nload {master.stem}\nsubsky {deg} -samples=20 -tolerance=1.0\n"
                       f"save \"{out.resolve().with_suffix('').as_posix()}\"\n", encoding="utf-8")
        print(f"→ Siril background extraction: polynomial degree {deg}")
        _run([SIRIL_CLI, "-s", str(ssf.resolve())], timeout=1800, cwd=master.parent)
        ssf.unlink(missing_ok=True)
        if not out.exists():
            raise RuntimeError(f"Siril subsky produced no {out.name}")
        from astropy.io import fits as _fits
        _fits.setval(str(out), "BGMETHOD", value=f"siril-p{deg}", comment="background extraction: Siril subsky polynomial")
        return
    print(f"→ GraXpert bg-extraction")
    # GraXpert 3.x syntax: input file positional first, -cli mandatory (without
    # it the UI launches and hangs), -output takes the path sans extension.
    def _go(gpu: bool) -> None:
        _run([GRAXPERT, str(master.resolve()), "-cli",
              "-cmd", "background-extraction",
              "-gpu", "true" if gpu else "false",
              "-output", str(out.resolve().with_suffix(""))], timeout=1800)

    out.unlink(missing_ok=True)          # freshness, not existence
    if GRAXPERT_GPU:
        try:
            _go(True)
        except Exception as e:                               # noqa: BLE001
            print(f"  ! GPU run failed ({e}); retrying on CPU")
        if not out.exists():
            print("  ! GPU produced no output; retrying on CPU")
            _go(False)
    else:
        _go(False)
    if not out.exists():
        raise RuntimeError(f"GraXpert produced no {out.name}")
    if BGEXT_DBE:
        try:
            print(f"  background: {dbe_background(master, out)}", flush=True)
        except Exception as e:                               # noqa: BLE001
            print(f"  background: kept GraXpert's own ({type(e).__name__}: {e})", flush=True)
    elif BGEXT_WAVES > 0:
        try:
            print(f"  background: {lowfreq_background(master, out)}", flush=True)
        except Exception as e:                               # noqa: BLE001
            print(f"  background: kept GraXpert's own ({type(e).__name__}: {e})", flush=True)
    from astropy.io import fits as _fits
    _fits.setval(str(out), "BGMETHOD", value=BGEXT_TAG, comment="background extraction method")


# The shipped galaxy recipe (2026-07-29). June-era tone chain — the look
# the gallery is built on — on top of the modern calibrated linear stage,
# finished by pro_finish's scale-aware noise policy. Derivation, measured
# numbers and rejected alternatives: experiments/PIPELINE_AUDIT.md,
# experiments/PIPELINE_PLAN.md.
GALAXY_PRO_ARGS = [
    "--stretch", "legacy", "--colorcal", "pcc",
    "--cc-sep-strength", "0",      # no AI denoiser anywhere
    "--linear-bm3d", "0",          # pre-stretch smoothing -> paint daubs
    "--midtone", "0.10", "--lift-gamma", "0.5",
    "--sky-low", "0.30", "--sky-mid", "0.40",
    "--layer-low", "0.05", "--layer-mid", "0.35",
    "--satu", "0.15",              # single saturation pass
    "--star-gamma", "2.0", "--star-floor", "0", "--star-min-area", "0",
    "--mask-blur", "350",          # wide feather = no composite ring
    "--asinh-stretch", "1.0", "--reinhard-coef", "0.18",
    # stage-6: chroma-only denoise (h=1 keeps luminance texture, which
    # is the June character; h-color scrubs colour speckle)
    "--nlm-h", "1", "--nlm-h-color", "18",
    "--nlm-protect-bright-pct", "99", "--sky-chroma-sigma", "30",
    # Mask-limited lift. The layered composite applied the ^0.5 faint-end
    # lift to the WHOLE frame and then masked it away, so noise was
    # amplified everywhere and feathered out; a power law also has
    # unbounded slope at black, and running it per RGB channel made the
    # channels diverge into rainbow speckle. Interpolating the exponent to
    # 1.0 in the sky measured -66% faint-end chroma AND luma noise, took
    # object-only SSIM vs the gallery 0.639 -> 0.798, and incidentally
    # fixed the colour ring (annulus chroma 5.8 -> 3.20, benchmark 3.51)
    # that nine other approaches had failed to touch. AUDIT round 7.
    "--composite", "continuous",
    "--finish", "pro",
    # Light BM3D only. bm3d 10 + star-suppress 1.7 (the previous values)
    # were treating the lift's damage as if it were noise: the suppress
    # exponent bought its sky-noise metric by dimming ~23% of the faint
    # stars it was measuring, and the BM3D smoothed the speckle into
    # filaments rather than removing it. With the cause fixed upstream the
    # finish needs almost nothing. star-suppress 1.0 = keep every star.
    "--pro-starless-bm3d", "4", "--pro-star-suppress", "1.0",
]


# The GENTLE galaxy recipe (2026-07-30). Same stages as GALAXY_PRO_ARGS —
# nothing is removed — but every one is dialled down to make a subtle
# improvement instead of a violent one.
#
# Built from the per-stage audit (experiments/stage_quality.py), which
# affine-normalises every stage to sky=0 / galaxy-contrast=1 and then asks
# whether the stage raised detail-per-noise. On the previous settings
# 13 of 17 stages measurably made the image WORSE; the largest were the
# autostretch (DNR -94%, core gradation -99%), the lift (core -83%),
# the recombine (core -38%) and asinh (core -25%).
#
# The enabling change is stage 2a0: one colour-only blur on LINEAR data.
# The stretch amplifies chroma noise 8,559x against luminance's 520x, so
# fixing colour before it is ~11x cheaper — and that is what lets every
# downstream chroma stage be turned down instead of fighting the speckle.
GALAXY_GENTLE_ARGS = [
    "--stretch", "legacy", "--colorcal", "pcc",
    "--cc-sep-strength", "0",      # no AI denoiser anywhere
    "--linear-bm3d", "0",          # pre-stretch luma smoothing -> paint daubs
    "--linear-chroma", "4.0",      # NEW: the 8559x rainbow fix, costs nothing
    "--denoise-mod", "0.3",        # was 1.0: measured a 0.06% change but
                                   # +64% worm coherence — it was pure harm
    "--midtone", "0.20",           # was 0.10: the single most damaging stage
    "--lift-gamma", "0.85",        # was 0.50: sqrt cost 83% of core gradation
    "--sky-low", "0.10", "--sky-mid", "0.45",   # was 0.30/0.40
    "--layer-low", "0.02", "--layer-mid", "0.42",
    "--satu", "0.08",              # was 0.15; chroma is handled at 2a0 now
    "--star-gamma", "1.2",         # was 2.0: squaring the star layer is what
                                   # broke the faint-to-bright continuity
    "--star-floor", "0", "--star-min-area", "0",
    "--mask-blur", "350",
    # Siril's asinh rejects a factor below 1.0 ("invalid argument"), so 1.0
    # IS the gentlest legal setting — this compressor cannot be toned down
    # further, only removed. Reinhard carries the reduction instead.
    "--asinh-stretch", "1.0",
    "--reinhard-coef", "0.06",     # was 0.18: 4th compressor on the same core
    "--nlm-h", "0", "--nlm-h-color", "6",       # was 1 / 18
    "--nlm-protect-bright-pct", "99", "--sky-chroma-sigma", "8",  # was 30
    "--composite", "continuous",   # mask-limited lift (audit round 7)
    "--finish", "pro",
    "--pro-grain-sky", "0.75",     # was 0.30: the sky/galaxy seam you flagged
    "--pro-grain-disk", "1.0",
    "--pro-starless-bm3d", "2",    # was 10
    "--pro-star-suppress", "1.0",  # was 1.7 — keep every star
]


# ── Per-class knobs for the PROTECTED chain (2026-07-31) ──────────────
#
# One entry per target class. Every value below traces to a measurement in
# experiments/PIPELINE_PRINCIPLES.md (P<n> = the numbered finding there),
# NEBULA_PLAN.md or CLUSTER_PLAN.md. Do not tune these without reading the
# reasoning — most were arrived at by measuring the alternative and
# rejecting it.
#
# 2026-08-20 — the murk work (experiments/MURK.md). Two changes here:
#   --target-noise 0.00833 -> 0.016 (galaxy, nebula)
#   --smooth 3.0 -> 1.5             (cluster, which uses minimal_finish)
# Both say the same thing: SMOOTH LESS. A Gaussian does not remove noise, it
# converts pixel grain into clumps at its own scale, and clumped noise is
# what reads as murk. Measured on M 17 through this finisher, the sigma-3
# blend alone takes the sky's lag-1 autocorrelation from 0.382 to 0.684.
# Backing the target off trades level for character:
#     target-noise   lag-1   sky grain C1   balance C6   subject N2
#       0.00833      0.844      0.0215      0.539 WARN     0.0168
#       0.016        0.778      0.0262      0.320 PASS     0.0174
# Subject detail does not suffer — it rises slightly. The mid-band filter
# (--mid-scale, on by default) still runs and still removes the coarse
# mottle; this handles the fine clumping it cannot reach.
#
# 2026-11-24 — star colour, all three classes. The owner flagged NGC 6823,
# NGC 7023 and NGC 7261 for over-saturated stars with colour fringes. Measured
# on the 80 brightest isolated stars of each shipped JPEG (star_chroma.py), the
# median chroma of a star's WINGS separates them from every render held up as
# right: flagged 7.2 / 11.3 / 7.4, signed-off M 81 6.1, Helix 5.3, M 63 3.9,
# M 22 2.8 (album median ~4.5; 18 of 109 renders are above the limit).
# --star-chroma-max caps it at 6.5 (midway between M 81 and NGC 6823) by scaling
# chroma inside star footprints only; renders under the limit are untouched.
# The wing colour is in the LINEAR data (per-channel PSF width), so it cannot be
# fixed upstream. Tried and rejected: colour-preserve at full weight greys the
# nebulae (NGC 7023 chroma p95 4.5 -> 0.1); colour-preserve on star cores only
# coloured them solely by raising the dominant channel, which grew IC 4604's
# largest blown blob 90 -> 195 px (QC A4 PASS -> WARN), and capped to the
# per-channel headroom it changed nothing.
# Review: shipping_review/2026-11-24_star_colour.
STAR_COLOUR_ARGS = ["--star-chroma-max", "6.5"]

PROTECTED_PRESET_ARGS: dict[str, list[str]] = {
    # The reference class. These ARE run_galaxy_protected.py's own defaults;
    # they are written out so the three classes can be read side by side.
    "galaxy": [
        "--graxpert-denoise", "0.80",   # 12-04: 0.40 -> 0.80 with the Final AI denoise gone (M 74 sky speckle 0.76 ->
                                        # 0.64); was P7: 0.60 buys chroma but +9% aniso
        "--chroma-sigma", "4.0",        # P13: 4 above subject SNR ~15
        "--saturation", "1.80",         # owner 2026-11-26: 1.8 good, 2.1 not
                                        # (shipping_review exp_saturation_1.8)
        "--tone-midtone", "0.42",
        "--sky-target", "0.05",
        "--subject-target", "0.30",     # rescue-only; never darkens M31/M81
        "--disk-core", "0",             # off by class: only a MEASURED sign-off sets it
                                        # (PER_TARGET_ARGS). A guessed 0.134 drove the
                                        # Cat's Eye (NGC 6543, natural 0.078) to midtone 0.30
        "--sat-weight", "subject",      # saturate the whole disk, not a frame-percentile band
        # --sky-colour OFF by class since 2026-11-25 (owner): its colour surface cannot tell
        # horizon glow from a Milky Way colour gradient (IC 1287 field colour 5.75 -> 1.62;
        # five variants measured, none separated them). Kept per target where an edge
        # band was measured: PER_TARGET_ARGS["ic4604"].
                                        # (IC 4604 magenta band), luminance kept; 2026-11-24
        "--max-mottle", "0.0025",       # sparse data: stop the solve where 32-128 px sky
                                        # blotch would pass the deep stacks (IC 4604 0.0041
                                        # vs M 63 0.0018, Helix 0.0014), 2026-11-24
        *STAR_COLOUR_ARGS,
        "--min-snr", "6.0",
        "--target-noise", "0.016",     # was 0.00833 — MURK.md 11
    ],
    # NEBULA_PLAN.md: "a retune, not a rebuild". The two assumptions expected
    # to break did not — object fraction 5.6% (M20) / 1.0% (M16) leaves ample
    # sky, and star rejection leaves 95-96% of the frame, BETTER than M31's
    # 84.4%. So every sky-measuring stage stays valid and only the tone solver
    # changes anything.
    "nebula": [
        "--graxpert-denoise", "0.80",   # owner 2026-12-03 ("the linear denoise, which is what it was designed
                                        # to do, fixes the anomaly"): GraXpert's model is trained on LINEAR data;
                                        # at 0.40 here the noise was left for the stretched-frame pass, which the
                                        # leveller drove to 0.95 and which turned it into 2 px balls (popcorn).
                                        # Was 0.40 (NEBULA_PLAN 3: filaments). experiments/deny_fixes/linear_dn_test
        "--chroma-sigma", "4.0",        # P13: raise to 8 per-target below SNR 15
        "--saturation", "1.80",         # NEBULA_PLAN 2 done 2026-11-26: the owner
                                        # swept 1.5/1.8/2.1 by eye and picked 1.8
        "--tone-midtone", "0.42",
        "--sky-target", "0.05",
        "--wide-nebula-tone",           # owner 2026-12-01: big-frame nebulae (measured) get sky 0.10 / +0.47
        "--subject-target", "0.30",     # NEBULA_PLAN 1: the point of the class.
                                        # HII detail sits lower in the histogram
                                        # than a bulge, so the fixed curve
                                        # compresses it
        # --sky-colour OFF by class since 2026-11-25 (owner): its colour surface cannot tell
        # horizon glow from a Milky Way colour gradient (IC 1287 field colour 5.75 -> 1.62;
        # five variants measured, none separated them). Kept per target where an edge
        # band was measured: PER_TARGET_ARGS["ic4604"].
                                        # (IC 4604 magenta band), luminance kept; 2026-11-24
        "--max-mottle", "0.0025",       # sparse data: stop the solve where 32-128 px sky
                                        # blotch would pass the deep stacks (IC 4604 0.0041
                                        # vs M 63 0.0018, Helix 0.0014), 2026-11-24
        *STAR_COLOUR_ARGS,
        "--min-snr", "6.0",
        "--target-noise", "0.016",     # was 0.00833 — MURK.md 11
    ],
    # CLUSTER_PLAN.md. Note its headline first: at subject SNR 3.0 the correct
    # fix is ~9x more integration, NOT processing. These knobs are what to use
    # once a deeper stack exists; on the current M56/M10 stacks --min-snr will
    # (correctly) refuse to solve, and --finish minimal means no solver runs
    # at all.
    "cluster": [
        "--star-push", "auto",          # owner 2026-12-04: faint stars pushed back by measured star density
        "--graxpert-denoise", "0.80",   # 12-04: 0.60 -> 0.80 with the Final AI denoise gone (was CLUSTER_PLAN 4: the one class where
                                        # 0.60 is justified — the visible
                                        # defect is chroma speckle and there
                                        # is no fine structure to protect
                                        # that is not a star
        "--chroma-sigma", "8.0",        # P13: subject SNR far below 15
        "--saturation", "1.50",
        "--tone-midtone", "0.42",
        "--sky-target", "0.05",
        "--smooth", "1.5",              # was 3.0 (the driver default). The
                                        # cluster equivalent of the
                                        # target-noise change above: measured
                                        # on NGC 6866, lag-1 0.815 -> 0.794
                                        # and C6 0.495 -> 0.395. Not pushed to
                                        # 1.0 because a cluster's sky already
                                        # carries the most grain of any class
                                        # (C1 0.036 vs a nebula's 0.023) and
                                        # the star field IS the subject
        *STAR_COLOUR_ARGS,
        "--skip-starnet",               # CLUSTER_PLAN 2: measured, 98% of the
                                        # subject light stays in the starless
        "--finish", "minimal",          # CLUSTER_PLAN 3: the uniform balance
                                        # needs stars rejected from its
                                        # measurement, and in a cluster that
                                        # removes the subject. Pass
                                        # --finish uniform explicitly once a
                                        # deep stack clears --min-snr
    ],
}


# ── THE PLAN (owner 2026-11-27: "stage up the pipeline how our plan is") ──────────────────
# Every candidate the owner has accepted into the plan, on together, per class. APPENDED to a
# target's production args (preset + PER_TARGET_ARGS) by tools/render_plan.py, so production
# (PROTECTED_PRESET_ARGS above) is UNCHANGED; a knob a target sets in PER_TARGET_ARGS keeps its
# own value (render_plan drops that plan flag for it), except the end disk lift, which the plan
# retires (--end-lift-off). Each flag: its row of docs/pipeline_suggestions.md.
# The recipe book's "Plan" view reads this table (and PLAN_NOTES); keep it exact.
# Plan v2 (owner 2026-11-28, after the plan folders): "We should not use any keepout regions or
# masks as it makes anomalies in the image that are not real": no step draws a region or treats
# parts of the picture differently (DBE's catalogue zone and the StarNet split are kept). So the
# disk lift, the deep-sky colour zone, the zone-weighted pre-stretch conditioner and the SNR /
# noise-floor weighted balance, mid band and pre-saturation steps are out; noise is the global
# final AI denoise, colour noise is shrunk by value, the starless layer is sharpened whole.
_PLAN_COMMON = [
    "--dsnd-final", "1.0",              # owner 2026-12-04: DSND replaces the final AI denoise, after everything is
                                       # finished, on the stretched picture; fine grain only (tools/n2n/dsnd_final.py)
    "--sky-cast-lat", "20",            # the channels' sky levels equalised: one offset per channel for the
                                       # whole frame, away from the Milky Way only (|b| >= 20 deg)
    "--clip-repair",                   # owner 2026-11-29 (green rings round bright stars, 20 photos): the channels
                                       # clip at different levels (G 0.82, R/B 1.0 in every master); clipped cores
                                       # set toward white while linear, before any colour step spreads them
    # (--mscale-nr, multiscale noise reduction: REJECTED by the owner 2026-11-29 -- "did not fix the
    #  issue and destroyed some detail and transformed the noise to a different type": it flattened
    #  faint dust, left the 1-px grain that reads as noise, and turned mottle into sandpaper grain)
]
_PLAN_UNIFORM = [
    "--star-restore",                  # owner 2026-11-29 ("stars too dim", 28 photos): the stars taken back from
                                       # before the final AI denoise (it softened every peak, ~14 L)
    "--highlight-rolloff", "0.85",     # owner 2026-11-29: M 63's core is NOT clipped in the data (peak ~32% of the
                                       # sensor ceiling) yet rendered white; nothing unclipped reaches white
    # (--final-denoise2 0.5, the SECOND pass after the stretch picked by eye on 2026-11-29, is gone: owner
    # 2026-12-01: "We should only have denoise twice. Any noise that is still in the image is the fault of one
    # of the denoisers or the stretch parts." Every class runs the linear GraXpert pass plus this one final
    # pass. A third pass took the 1 px grain and left the 1-3 px clumps standing: the "crunch" (NGC 6823's
    # clumps/grain 0.99 -> 2.33 over the two final passes).)
    "--final-denoise", "0",            # owner 2026-12-04: the Final AI denoise is REMOVED (DSND after the finish replaces
                                       # it; linear GraXpert 0.80). Was 0.6, a whole-frame AI denoise (the class's linear 0.4 kept + 0.6 on the
                                       # FINISHED frame). Measured on IC 434 with the balance gone: final 0.3-0.4
                                       # alone left the sky 4.4x today's pixel noise; linear 0.4 + final 0.6 is
                                       # the quietest whole-frame setting tried (2.5x) and keeps fine detail >= today
    "--target-scale", "100",           # no noise balance: the same noise treatment everywhere (need = 1)
    "--mid-scale", "0",                # no mid band (it drew noise boundaries)
    "--star-colour-layer",             # row 22: the star colour limit in the star layer (luminance kept)
    "--core-hdr-auto",                 # plan v3 (owner 2026-11-28, M 27 vs M 42): the core shoulder set from the
                                       # photo's own brightest 3%; 40% off a core near white, 5% off a dim one
    # (--subject-floor / --star-floor / clusters' --frame-star-floor: REJECTED by the owner 2026-11-29 on the
    #  review renders -- the lift raised what stood above the noise and left the faint subject under it:
    #  fake stars (IC 1848), faint galaxies turned "a cluster of stars" (NGC 7793, NGC 6822), clumps (M 10,
    #  M 56), cores blown again (M 63, NGC 1055). The star floor never acted: the stars measure 72-77 L at
    #  the star layer and lose ~14 L after it (saturation, final denoise) -- where "stars too dim" comes from.)
    "--star-dr", "4",                  # row 39 (plan v3, owner 2026-11-28): star dynamic range, one asinh curve on
                                       # the whole star layer: faint stars lifted, bright ones compressed
    "--carpet-no-dip",                 # no dark rings: the star layer never dips below its own background
    "--chroma-value", "1",             # colour noise shrunk BY VALUE before saturation (k 1 x the frame's colour
                                       # noise), the same at every pixel
    "--starless-sharpen", "0.3",       # owner's idea: the starless layer sharpened whole, 2-8 px, in the split
                                       # (1.0 mostly amplified noise on IC 434; 0.3 keeps fine detail >= today)
    "--sat-space", "linear",           # C15: smart (linear-light) saturation at the class amount (no boost:
    "--sat-weight", "percentile",      # M 8 / Trifid were over-saturated), weighted by brightness VALUE,
    "--sat-rolloff", "0.6",            # eased above CIELAB L 0.6 so bright cores go pale, not deeper
]
# THE NOISE FENCEPOST (owner's review 2026-12-01, tools/fenceposts.py): the finished sky noise (tools/noise_level.py)
# of the 41 CONFIRMED photos is 0.41-0.71 (median 0.56); of the 22 flagged for popcorn / noise / colour 0.79-1.37
# (median 0.96) -- every flagged one had stopped inside the old 0.6-1.2 band. The levelled final denoise now lands
# each class below its line: between its confirmed p90 and its flagged p10.
FINAL_BAND = {"galaxy": "0.4,0.85", "nebula": "0.4,0.75", "cluster": "0.35,0.7"}
PLAN_ARGS: dict[str, list[str]] = {
    "galaxy": _PLAN_COMMON + _PLAN_UNIFORM + [
        "--final-denoise-band", FINAL_BAND["galaxy"],
        # owner 2026-12-01: NGC 6946, NGC 6822, IC 10, NGC 185 "push the stars back": galaxies get the nebulae's
        # star balance (a typical star at most 0.7 of the subject's bright level; the dimming limit follows crowding)
        "--star-balance", "0.7",
        "--end-lift-off",              # the end-of-pipeline disk lift retired (no disk lift at all in v2)
        "--highlight-rolloff", "0.55",  # owner 2026-11-29: M 63's core "still looks a bit blown out" at knee 0.85:
        "--highlight-top", "0.88",      # galaxies ease from 0.55 to a top of 0.88 (no core pixel past L 90); stars
                                        # exempt (the star layer); nebulae keep 0.85 / 0.96 (M 42 was right)
        "--core-hdr-min-off", "0.3",   # owner 2026-11-29: cores blown (M 63 "way", NGC 1055 "badly", M 33, M 81): at
                                       # least 30% off the top of a galaxy core (the auto rule took 5-15% off cores
                                       # short of white; nebulae keep it -- M 27 at 40% was "too dim")
    ],
    "nebula": _PLAN_COMMON + _PLAN_UNIFORM + [
        "--final-denoise-band", FINAL_BAND["nebula"],
        # owner 2026-11-28 (the Veil): "having the nebula probably more visible than the stars is
        # better", per target by measurement: the star layer dimmed until a typical star is at most
        # half the nebula's bright level (APOD nebulae measure 0.15-0.33), never below 40%
        "--star-balance", "0.7",           # owner: "make the stars brighter" (0.5 -> 0.7, cap L^1.8 -> L^1.5)
        # owner 2026-12-03: GraXpert before the stretch only; after it the non-AI multiscale NR (2-32 px bands
        # shrunk by their own noise) instead of the AI pass -- still two denoises. Pac-Man ballness 2.20 -> 0.62,
        # NGC 6823 2.42 -> 0.88, hump height halved, at equal brightness.
        "--final-denoise", "0",
        "--mscale-nr", "1.0",
        "--mscale-depth", "10,25",   # owner 2026-12-03 (M 42 / IC 434 look better without it): by the photo's own depth
        # owner 2026-12-12: "I see the leopard spots they come from saturation prep" / "Sure fix the node": Saturation
        # prep first evens out the Stretch's 2-12 px colour blotches (colour guided by lightness, radius 12, the same
        # everywhere), so its by-value shrink no longer leaves them standing as islands (M 8 crop: 0.43 -> 0.16)
        "--chroma-smooth", "12",
    ],
    "cluster": _PLAN_COMMON + ["--final-denoise-band", FINAL_BAND["cluster"]] + [  # the minimal finisher, plus (owner 2026-11-29) the same end denoise as the
        "--final-denoise", "0",        # owner 2026-12-04: removed (DSND replaces it); was 0.6
    ],                                 # (no second final pass: denoise twice at most, owner 2026-12-01)
}
def chosen_recipe(preset: str) -> tuple[str, dict, set]:
    """Owner 2026-12-04: "The wiring of nodes and moving them around changes the REAL pipeline that bakes images. And
    when running condition in the system actions it runs the EXACT recipe that you choose." The pipeline ticked "use it
    for <class>" in Pipelines (else Adaptive Sky itself, data/user_pipelines.json "builtin"), as its differences from
    the code's map: (name, edited flags, removed flags). Nothing when it is unreadable."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import pipeline_test as PT
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        name = PT.chosen_pipeline(allp, preset)               # use_for, or Condition's dropdown (ASIP_PIPELINE)
        pick = os.environ.get("ASIP_PIPELINE", "")
        if pick and name != pick:
            print(f"  pipeline {pick!r} has no {preset} branch: {preset} keeps {name}", flush=True)
        edits, removed, _ = PT.recipe_diff(name, preset)
        # A Dual-band bias wired to the Stack reads the LINEAR LP stack (owner 2026-12-10).  The graph, not a
        # saved setting, says so: its A output then stays linear into Tone solve's declared linear socket.
        try:
            sys.path.insert(0, str(ROOT / "pipeline"))
            import dualband_taps as DT
            pl = DT.plan(preset)
            if pl.get("errors"):
                raise SystemExit("dual-band linear pipe error: " + "; ".join(pl["errors"]))
            if pl.get("placement") == "linear":
                edits.setdefault("--dualband-placement", ["--dualband-placement", "linear"])
        except SystemExit:
            raise
        except Exception as e:                               # noqa: BLE001 -- an unreadable graph keeps today's placement
            print(f"  dual-band graph placement not read ({type(e).__name__}: {e})", flush=True)
        return name, edits, removed
    except Exception as e:                                   # noqa: BLE001
        print(f"  pipeline recipe unreadable ({type(e).__name__}: {e}): the code's own settings", flush=True)
        return "builtin", {}, set()


def _apply_recipe(args: list[str], edits: dict, removed: set) -> tuple[list[str], set]:
    """args with the removed flags taken out and the edited ones replaced in place (an edit of [] turns it off)."""
    out, used, cur = [], set(), []
    groups = []
    for x in args:
        if x.startswith("--") or not groups:
            groups.append([x])
        else:
            groups[-1].append(x)
    for g in groups:
        k = g[0]
        if k in removed:
            continue
        if k in edits:
            used.add(k)
            out += edits[k]
            continue
        out += g
    return out, used


def plan_args(tid: str) -> list[str]:
    """PLAN_ARGS for this photo's class, less the flags its PER_TARGET_ARGS already set (its own
    value wins), except the retired end-of-pipeline disk lift."""
    def groups(xs: list[str]) -> list[list[str]]:
        out: list[list[str]] = []
        for x in xs:
            if x.startswith("--") or not out:
                out.append([x])
            else:
                out[-1].append(x)
        return out
    t = TARGETS[tid]
    own = {g[0] for g in groups(list(PER_TARGET_ARGS.get(tid) or []))}
    return [x for g in groups(list(PLAN_ARGS.get(t.preset, [])))
            if g[0] not in own or g[0] == "--end-lift-off" for x in g]


PLAN_NOTES: dict[str, str] = {
    "--sky-cast-lat": "sky levels equalised, one offset per channel (away from the Milky Way)",
    "--final-denoise": "plan v2: whole-frame AI denoise on the finished frame",
    "--final-denoise2": "owner 2026-11-29: a second AI denoise pass at the end (picked by eye)",
    "--target-scale": "plan v2: no noise balance (same noise treatment everywhere)",
    "--mid-scale": "plan v2: no mid band",
    "--star-colour-layer": "row 22: star colour limit on the star layer",
    "--core-hdr-auto": "plan v3: the core shoulder set from the photo's own brightest 3%",
    "--star-balance": "nebulae: stars dimmed until a typical star is at most half the nebula's bright level (per photo, measured)",
    "--star-dr": "row 39: star dynamic range (faint stars lifted, bright compressed; one curve on the star layer)",
    "--star-floor": "owner 2026-11-29: the brightest stars at least L 66 above their background (anchor line)",
    "--clip-repair": "owner 2026-11-29: clipped star cores made white while linear (no green rings)",
    "--subject-floor": "owner 2026-11-29: the subject lifted to the owner's line (galaxies 19, nebulae 20), sky kept",
    "--frame-star-floor": "owner 2026-11-29: clusters lifted until their stars reach L 66, sky kept",
    "--carpet-no-dip": "dark-ring fix: no star-layer dip round stars",
    "--chroma-value": "plan v2: colour noise shrunk by value",
    "--starless-sharpen": "plan v2: starless layer sharpened whole (2-8 px)",
    "--sat-space": "C15: smart saturation (linear light)",
    "--sat-weight": "plan v2: saturation by brightness value",
    "--sat-rolloff": "plan v2: saturation eased on bright pixels",
    "--end-lift-off": "row 24: end-of-pipeline disk lift retired",
    "--mscale-nr": "owner 2026-11-29: multiscale noise reduction, the last step, every class",
}


# ── Per-TARGET overrides, applied on top of the class preset ──────────
#
# Only for a target the class knobs measurably get wrong. Each entry names
# what it fixes and what it was measured against, because an override with no
# reason attached is indistinguishable from a stale experiment.
PER_TARGET_ARGS: dict[str, list[str]] = {
    # CONFIRMED by the owner 2026-12-14, saved so a plain re-render gives the confirmed photo: NGC 2244 "a bit darker sky"
    # (experiments/asip3_render/sky_darker_2244.py) and the deny round (experiments/deny_round/deny_round_4.py): NGC 891
    # stars too weak, IC 1712 noise, M 39 / M 35 stars too strong (M 46's confirmed recipe). The other halves of these fixes
    # are DBE_LOCAL_BOXES_TARGETS (IC 1712, NGC 869) and star_gaia.GROUND_S_BY_TARGET (M 39, M 35, NGC 6871).
    "ngc2244": ["--sky-target", "0.07", "--subject-target", "0.4774"],
    "ngc891": ["--star-curve", "0.8"],
    "ic1712": ["--graxpert-denoise", "1.0", "--chroma-sigma", "8", "--chroma-value", "3"],
    "m39": ["--star-gaia-cmax", "2", "--sky-target", "0.047", "--chroma-sigma", "3", "--saturation", "1.15",
            "--star-chroma-reach", "--star-push", "6", "--dsnd-final", "0.5", "--tone-midtone", "0.78"],
    "m35": ["--star-gaia-cmax", "2", "--sky-target", "0.047", "--chroma-sigma", "3", "--saturation", "1.0",
            "--star-chroma-reach", "--star-push", "6", "--dsnd-final", "0.5", "--tone-midtone", "0.74"],
    "ngc246": ["--subject-target", "0.25"],   # owner 2026-12-04: "use the new but make it a bit dimmer"
    # owner 2026-12-13 (M 33 knot rims, test m33_rim_fix.py): "it seems like 1.0 fares the best, maybe use 7.0x instead
    # of 10.0x". The Stretch's linear colour blur at 1 px (rim dL -0.54 -> -0.24; colour mottle 0.092 -> 0.174, his
    # call); the knot gain (x6, owner 12-13) is filter_combine.KNOT_GAIN_BY_TARGET.
    "m33": ["--chroma-sigma", "1.0"],
    # ASIP 3 milestone matches (experiments/asip3_render/match_milestone.py, 2026-12-11) folded in as the targets' own
    # settings, so the regen renders them "exactly how the pipeline says" (owner 2026-12-11) instead of per-run flags.
    # NGC 7000: hydrogen colour x0.85 on top (owner 2026-12-11: "reduce the red from the hydrogen a little bit").
    # Both photos are CONFIRMED in the album, so rebuild_all leaves those alone.
    "ngc7000": ["--dualband-boost", "0.81", "--blue-gain", "1.3", "--dualband-hydrogen", "0.85"],
    # (NGC 6871's match flags are merged into its own entry below: one key per target)
    # 2026-11-23: M 42's Huygens region rendered as a flat pale plate (QC D2
    # 110 px at peak, A2 0.031). --core-hdr compresses only the core's
    # large-scale brightness above the knee through a soft shoulder (the ramp
    # toward the centre is kept; a fixed ratio looked flat to the owner) and
    # gives the compressed core its fine structure back (detail x2.5; x3.0
    # looked unrealistic, x4.0 re-flattened the peaks). Ramp 0/50/100/175 px:
    # 76.9/68.2/61.6/50.6 (album 82.0/78.4/71.0/54.9), core detail 0.96 ->
    # 1.81, D2 9.8, A2 0.039; faint nebula and sky unchanged. Owner's pick.
    # Per-target until a second bright nebula confirms it as a class change.
    # Review: shipping_review/2026-11-23_m42_core (#9).
    "m42": ["--core-hdr-knee", "0.45", "--core-hdr-peak", "0.82",
            "--core-hdr-detail", "2.5"],
    # 2026-10-09: each signed-off galaxy keeps the disk/core ratio of its
    # signed-off render, measured, so cleaner data cannot drift its look.
    # M 31: the 2026-08-01 render (midtone 0.48 on the clean stack).
    # M 81: the 2026-07-30 render (already matched at midtone 0.42, rms 0.006).
    # M 31's faint disk also wants more colour than the class default: at
    # 1.7 its isophotes come within ~10% of the 08-01 chroma (1.5: -15..-28%);
    # M 81 already matches at 1.5 and overshoots at 1.7.
    # Re-measured on the CLASSIC stack (CLASSIC_TARGETS), which holds more
    # faint disk than the 08-01 render ever had: 0.092 (midtone 0.62) puts the
    # inner galaxy on the 08-01 render (20-60 L: 26.4/44.8 vs 25.6/43.9) and
    # leaves the edges brighter, which is what was asked for. 0.138/1.70 were
    # tuned to make up for the dimmer drizzle stack and now overshoot.
    # 2026-10-25: the accepted print look (shipping_review/2026-10-23_m31_vibrance_halo,
    # render 19) folded in as stages of run_galaxy_protected.py, every one off by
    # default: gentler stretch with colour kept through both curves, chroma by
    # brightness instead of a flat gain, the bulge light StarNet took handed
    # back (the red core ring), AI denoise on the finished frame, a luminance-only
    # disk lift after it, and a 3-px sharpen. Passes all 19 QC intents (the
    # previous render warned on C2) and sits within 5% of the print's tone at
    # every radius. M 31 ONLY: on the small galaxies the chroma map's fraction
    # of core height (a frame percentile) lands above the map's top and the
    # colour collapses, and the 0.9 denoise takes a faint sky below the H0
    # floor — measured on M 81 / NGC 891 / NGC 7331 / M 63, see
    # shipping_review/2026-10-23_m31_vibrance_halo/v2/07_GATE_SHEET.jpg.
    # saturation 2.5 (owner 2026-12-03, "M31 is so void of color"; picked from 1.0 / 1.5 / 2.0 / 2.5 in
    # experiments/deny_fixes/m31_colour): bulge chroma 4.9 -> 12.3, nucleus 8.2 -> 20.2, colour noise 0.50 -> 0.84
    # owner 2026-12-04 (star levels 0.70 / 0.60 / 0.45 / 0.30 shown; "I like 45 but maybe 40 would be a good level"): 0.40
    # colour (owner 2026-12-06, picked "..._satmap-flat_blue-1.12" from shipping_review/review): the stretch's
    # colour-preserve took ratios WITH the sky pedestal and greyed the disk (S 0.247 linear -> 0.014 stretched,
    # arms 0.000; tools/node_sensors.py m31), and saturation 2.5 + a x4 --sat-map were the rescue. Now: ratios
    # above the sky (--colour-above-sky 3), saturation 1.0, a flat --sat-map, and the colour bias node's blue
    # gain 1.12 (experiments/m31_colour: brightness-free colour 4.81 -> ~4.1 from the reference; album 0.65x/0.45x
    # the reference's disk/arm saturation -> ~1x)
    "m31": ["--star-balance", "0.40", "--disk-core", "0.092", "--saturation", "1.0",
            "--colour-above-sky", "3", "--blue-gain", "1.12",
            # owner 2026-12-06: the stars picked up the colour too -- "keep the crazy star colors, I just want them
            # to be pushed back slightly", then (cap 5.5 changed nothing visible: it reaches only the ~80 brightest
            # stars) "I can't tell the difference, push the stars color back more": every star's colour x0.6
            "--star-colour-layer", "--star-colour-scale", "0.6",
            "--target", "0.12", "--colour-preserve", "1.0", "--chroma-sigma", "8",
            "--recover-split",
            # owner 2026-11-26, from the recipe book's stage images: the hand-back moved a
            # bright star's halo into the starless (a round blob at 1548,1973), and the disk
            # lift, working on the finished frame, put a grey glow round the bright stars on
            # the disk. Halos centred on a star stay in the star layer; the lift lifts only
            # the dust under the stars (glow -41%, disk brightness kept). Review pairs:
            # shipping_review/2026-11-26_pipeline_fixes.
            "--recover-keep-star-halos", "--lift-under-stars",
            "--sat-map", "0.0:1.0", "1.2:1.0",
            "--final-denoise", "0.9",
            "--lum-map", "0:1", "0.025:1", "0.035:1.22", "0.045:1.46", "0.058:1.74",
            "0.073:1.98", "0.09:2.15", "0.115:2.29", "0.145:2.54", "0.18:2.49",
            "0.225:2.37", "0.285:2.26", "0.36:2.08", "0.45:1.91", "0.565:1.72",
            "0.715:1.54", "0.85:1.41", "0.95:1.3", "1.05:1.15", "1.15:1.0", "1.5:1.0",
            # band sharpen (owner 2026-12-03: tried 1.5-2.0, then 1.75, 1.6 "too high", 1.25 "still too much" -> 1.15):
            # its pre-sharpen frame's dust lanes about +4.2%, grain about +0.9%; the old 0.6 / 3 px unsharp mask: lanes
            # +0.8%, grain +2.0%
            "--sharpen", "1.15", "--sharpen-sigma", "12", "--sharpen-lo", "1.5", "--sharpen-gate", "0"],
    "m81": ["--disk-core", "0.130"],
    # 2026-08-20 rebuild. At the class default (--sky-target 0.05) NGC 129
    # came out with 1.42% of the frame clipped to pure black — the drizzle
    # master carries more pixel-scale noise, so the low tail crosses zero when
    # the sky is shifted down. Raising the sky level moves both sky and
    # subject together, so it costs nothing in contrast: B1b 1.42% -> 0.26%
    # with H2 unchanged (0.0406 -> 0.0410), 17 pass/1 warn/1 fail ->
    # 18 pass/0 warn/1 fail. Raising --tone-midtone instead also cleared the
    # clipping but LOWERED H2 (0.0406 -> 0.0284 at 0.58), because it lifts the
    # sky with the subject.
    #
    # The remaining H2 failure is acquisition, not processing: 15 subs is
    # 2.5 minutes and the SHIPPED render warned on the same check (0.0542).
    # Subject SNR actually improved, H1 5.99 WARN -> 9.97 PASS.
    "ngc129": ["--sky-target", "0.07"],

    # 2026-09-01. The Lagoon's core reads as a flat bright mass, and it is
    # NOT clipped — at the class default no pixel reaches 0.90. It is
    # compressed. Measured against a 32-inch reference image of the same
    # field, registered on star positions and resampled to our scale
    # (experiments/core_ref): our core spans 0.2471 of the tonal range
    # where the reference spans 0.5647, i.e. 44%.
    #
    # Every knob in the protected chain was swept one at a time from the
    # cached bgext master. Nineteen of twenty are inert or harmful here; the
    # noise family moves core detail under 3%, --lp-sigmas costs 60% of the
    # outer nebulosity, --target runs backwards. --tone-midtone is the only
    # one that moves the core, and it bills the faint outer clouds for it:
    #
    #   midtone   faint cloud level   core gradation A2
    #   0.42          --                 0.0560   (the class default)
    #   0.50        -8.0%                0.0689
    #   0.60       -17.5%                0.0861
    #   0.70       -28.5%                0.1045
    #
    # 0.70 is the author's pick, made by eye from
    # photos/Showcase-scale crops of both the core and the faint edges.
    # Recorded so the trade is visible: it costs about a third of the faint
    # cloud signal at the frame edges. That cost should FALL as integration
    # grows, since the faint end gains real signal to stand on — re-check
    # against the deeper stack rather than assuming this number holds.
    "m8": ["--tone-midtone", "0.70"],
    "ic4604": ["--sky-colour", "4"],   # its magenta bottom band (B/G 0.0096 -> 0.0024)

    # 2026-09-04. 45 subs across two nights, 37 integrated, 7.3 minutes, and
    # target_recipe reports SNR 2.2 — 0.043x m31 and far under the --min-snr
    # gate. At the flat cluster preset the render FAILED F4 (subject chroma
    # noise 2.2163 against a 1.70 target).
    #
    # The full derived recipe fixes F4 but crushes the shadows, because its
    # subject_target (0.160) places the subject dimmer and compresses
    # everything below it — the mechanism already recorded for NGC 6822 and
    # M 8. Measured from the same cached bgext master, all three ways:
    #
    #   variant                        B1b      F4       summary
    #   preset                       2.1984   2.2163   16 pass / 2 warn / 1 FAIL
    #   full derived recipe          5.5538   pass     17 pass / 1 warn / 1 FAIL
    #   preset + chroma-sigma only   2.2775   pass     17 pass / 2 warn / 0 fail
    #
    # So take the one knob that addresses the actual failure and leave the
    # tone alone. Chroma smoothing costs no luminance detail, which is why it
    # is the cheap spend on a faint target. The remaining H2 warning (0.0816)
    # is acquisition, not processing: 7.3 minutes on a sparse cluster.
    "ngc6802": ["--chroma-sigma", "14.0"],
    # owner 2026-12-01, NGC 6871 lock-in: "make it a bit darker" -- the tone of the render the owner picked
    # (_false_colour_test/v10/ngc6871_tone_sky0.08_subject0.40.jpg: "seems to have a good mix"). An explicit sky
    # target overrides the big-frame tone rule (run_galaxy_protected applies it only at the class's 0.05).
    # then, in the tuner (12-01 evening): "still too bright" -> 0.07 / +0.30, and "soft more" -> the denoise band to 0.9
    # 12-01 review: "needs work with coloring and noise" -> its own band (0.6-0.9) dropped for the class fencepost
    "ngc6871": ["--sky-target", "0.07", "--subject-target", "0.30",
                # + the ASIP 3 milestone match (2026-12-11), folded in from the per-run flags
                "--dualband-boost", "0.81", "--dualband-oxygen", "0.7", "--blue-gain", "1.3", "--saturation", "1.45"],
}


def condition_knobs(t: Target) -> tuple[list[str], list[str]]:
    """The renderer's settings for this target, in Condition's order: the class knobs after the chosen pipeline's
    recipe, the big-frame tone's catalogue rule, the tone-anchor ceiling, the target's own, the plan, the recipe's
    extra settings. Returns (class knobs, the full list). Shared by condition() and
    experiments/asip3_render/pipeline_audit.py (owner 2026-12-11: "the pipelines don't have any glitches") so the
    audit reads the SAME settings a render gets, not a copy of this logic."""
    cmd: list[str] = []
    # The target's class decides the knobs. Without this the driver ran
    # on bare defaults and there was no way to reach the nebula or
    # cluster settings from here at all.
    knobs = PROTECTED_PRESET_ARGS.get(t.preset)
    if knobs is None:
        raise RuntimeError(
            f"no protected-chain knobs for preset {t.preset!r}; "
            f"known: {sorted(PROTECTED_PRESET_ARGS)}")
    rname, r_edits, r_removed = chosen_recipe(t.preset)
    knobs, r_used = _apply_recipe(list(knobs), r_edits, r_removed)
    if r_edits or r_removed or rname != "builtin":
        print(f"  pipeline: {rname} -- edited {sorted(r_edits)}, removed {sorted(r_removed)}", flush=True)
    cmd.extend(knobs)
    if "--wide-nebula-tone" in knobs:
        ctype = _catalogue_type(t)
        if ctype in NOT_EMISSION:
            cmd.remove("--wide-nebula-tone")
            print(f"  big-frame nebula tone: off -- {t.obj_name} is a {ctype}, not an emission nebula "
                  f"(class sky and subject tone kept)")
    # The tone solve's sky-mottle ceiling from the owner's verdicts (owner 2026-11-30: "make their
    # support vectors bend the tone solve algorithm"): tools/tone_anchors.py fits ceiling(N) =
    # c0 * (N / 20) ** p over the stack's clear-frame worth N into data/tone_anchors.json; the
    # class's flat 0.0025 stands when that file is absent. Appended after the class knobs, so a
    # per-target or CLI --max-mottle still wins.
    if "--max-mottle" in knobs and (ROOT / "data" / "tone_anchors.json").exists():
        try:
            sys.path.insert(0, str(ROOT / "tools"))
            import tone_anchors
            n_eff = tone_anchors.depth(t.id)
            if n_eff > 0:
                mm = tone_anchors.ceiling(n_eff)
                cmd.extend(["--max-mottle", f"{mm:.5f}"])
                print(f"  tone mottle ceiling {mm:.5f} for {n_eff:.1f} clear frames (data/tone_anchors.json)")
                if "--wide-nebula-tone" in knobs:              # the big-frame tone scales with depth too
                    cmd.extend(["--wide-depth", f"{n_eff:.1f}"])
        except Exception as e:                             # noqa: BLE001
            print(f"  tone mottle ceiling: anchors unreadable ({type(e).__name__}: {e}); class value kept")
    if "--max-mottle" in knobs:
        # owner 2026-11-30: the ceiling may stop a rescue early, never leave the subject dimmer
        # than the class's fixed curve (uniform_noise --tone-floor; NGC 7000 0.42 -> 0.76 without)
        cmd.append("--tone-floor")
    # Per-target overrides sit BETWEEN the class preset and the caller's
    # extra_args, so an explicit CLI flag still wins over both.
    per = PER_TARGET_ARGS.get(t.id)
    if per:
        cmd.extend(per)
        print(f"  per-target override for {t.id}: {' '.join(per)}")
    if USE_PLAN:
        pa, r_used2 = _apply_recipe(plan_args(t.id), r_edits, r_removed)
        r_used |= r_used2
        cmd.extend(pa)
        print(f"  the plan ({t.preset}): {' '.join(pa)}")
    left = [x for k, v in r_edits.items() if k not in r_used for x in v]   # settings the code's lists never had
    if left:
        cmd.extend(left)
    return knobs, cmd


def condition(t: Target, bgext_fits: Path, stretch: str = "legacy",
              recipe: str = "default",
              extra_args: list[str] | None = None) -> Path:
    """Run the conditioning pipeline on the bg-extracted master."""
    local = _local_dir(t)
    output_dir = local / "output"
    NT.attach_for_preset(f"{t.id}|{time.strftime('%Y%m%d_%H%M%S')}|condition", t.preset,
                         output_dir / f"{t.id}full_protected.trace.json")

    # The PROTECTED chain (2026-07-30) — eight stages instead of forty-five,
    # each one measured to improve the image. Derivation, and every rejected
    # alternative with its numbers: experiments/PIPELINE_AUDIT.md rounds
    # 8-11 and experiments/stages_protected/PROTECTED.md.
    if recipe == "galaxy-protected":
        work = local / "work_prot"
        work.mkdir(parents=True, exist_ok=True)
        driver = ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"
        cmd = [sys.executable, str(driver),
               "--label", f"{t.id}full",
               "--work", str(work), "--out", str(output_dir),
               f"--ra={t.ra}", f"--dec={t.dec}", f"--subs-dir={ROOT / 'siril' / t.id / 'subs'}",
               "--input-fits", str(bgext_fits)]
        knobs, _knob_cmd = condition_knobs(t)
        cmd.extend(_knob_cmd)
        # 2x processing, the default for CFA-drizzle targets (owner, 2026-11-26; see
        # supersample.py). Builds the 2x master first when it is missing or older than
        # the 1x one; anything it cannot do leaves this render at 1x, as before.
        import supersample
        _t2 = time.time()
        import progress
        want_2x = SUPERSAMPLE and "--no-supersample" not in (extra_args or [])
        if want_2x:
            progress.step(t.id, "supersample")              # the 2x master (built when missing)
        ss_bg = supersample.prepare(t, work) if want_2x else None
        progress.step(t.id, "render")
        if ss_bg is not None:
            try:
                import step_timer
                step_timer.record(t.id, "supersample", time.time() - _t2)   # the 2x master (built if missing)
            except Exception:                                  # noqa: BLE001
                pass
        extra_args = [x for x in (extra_args or []) if x != "--no-supersample"]
        if ss_bg is not None:
            cmd += ["--supersample", str(ss_bg)]
        cmd.extend(extra_args or [])
        # Print the overrides too. They are appended AFTER the preset knobs and
        # so win in argparse, but this line used to show `knobs` alone — a run
        # with a per-target recipe logged the flat preset values it had just
        # overridden, which reads exactly like the override was dropped.
        print(f"  preset={t.preset}: {' '.join(knobs)}")
        if extra_args:
            print(f"  overrides (win over the above): {' '.join(extra_args)}")
        if ss_bg is not None:
            try:
                with supersample.slot("render", supersample.RENDER_SLOTS):
                    _run(cmd, timeout=3600)
            finally:
                ss_bg.unlink(missing_ok=True)         # 342 MB, regenerable from the 2x master
        else:
            _run(cmd, timeout=3600)
        # 2026-12-12: an app run appends its own --out (experiments/app_runs/<job>/.../out); argparse takes the LAST one,
        # so the render wrote there while this looked in siril/<id>/output and failed M 35, M 46 and NGC 752 (finished
        # renders) as "preview missing". Look where the render was told to write.
        outs = [extra_args[i + 1] for i, x in enumerate(extra_args or []) if x == "--out" and i + 1 < len(extra_args)]
        out_eff = Path(outs[-1]) if outs else output_dir
        preview = out_eff / f"{t.id}full_protected.jpg"
        if not preview.exists():
            raise RuntimeError(f"Pipeline finished but preview missing: {preview}")
        # the star guard (owner 2026-11-28, small subjects drizzled 2x): fewer stars at 2x than
        # at 1x ships the 1x render the same run made first (work/ss_1x)
        if ss_bg is not None and USE_PLAN:                    # every 2x render, not only small subjects
            one_x = work / "ss_1x" / f"{t.id}full_protected.jpg"
            if one_x.exists():
                progress.step(t.id, "star_guard")
                keep, said = supersample.star_guard(t, one_x, preview)
                print(f"  {said}")
                if not keep:
                    shutil.copy2(one_x, preview)
        # The recipe book's stage previews are made by the render itself
        # (run_galaxy_protected.stage_previews), while its intermediates exist.
        return preview

    work_full = local / "work_full"
    work_full.mkdir(parents=True, exist_ok=True)
    denoised = work_full / f"{t.id}full_denoised.fits"
    shutil.copy2(bgext_fits, denoised)
    driver = ROOT / "pipeline" / "presets" / "run_galaxy_full.py"
    cmd = [sys.executable, str(driver),
           "--label", f"{t.id}full",
           "--work",  str(work_full),
           "--out",   str(output_dir),
           # =-joined so negative declinations ("-13:47:00") aren't
           # mistaken for option flags by argparse
           f"--ra={t.ra}", f"--dec={t.dec}"]
    if recipe == "galaxy-gentle":
        cmd.extend(GALAXY_GENTLE_ARGS)
    elif recipe == "galaxy-pro":
        cmd.extend(GALAXY_PRO_ARGS)
    else:
        if t.preset:
            cmd.extend(["--preset", t.preset])
        if stretch != "legacy":
            cmd.extend(["--stretch", stretch])
    _run(cmd, timeout=3600)
    preview = output_dir / f"{t.id}full_preview.jpg"
    if not preview.exists():
        raise RuntimeError(f"Pipeline finished but preview missing: {preview}")
    return preview


# owner 2026-12-04, M 8: "Don't crop M8 like I told you not to. It cuts off the trifid."
# owner 2026-12-04 after seeing all 20 crops: "M8 and M31 remove their crops ... NGC: 6605, 7000, 6960, 6871 remove
# the crops, make them full frame. The other ones are fine, use their auto crops."
NO_CROP_TARGETS = {"m8", "m31", "ngc6605", "ngc7000", "ngc6960", "ngc6871"}


CENTRE_CROP_MAX_ARCMIN = 30.0   # "small": the catalogue size at most this (the frame's short side is ~120')
CENTRE_CROP_MAX_OFF = 0.20      # "pretty much center frame": the object within this share of the short side
CENTRE_CROP_MAX_MAG = 10.5      # another object counts as part of the picture when at least this bright


def _crop_objects(t: Target, w, k: float, W: int, H: int) -> list[tuple[str, float, float, float]]:
    """The catalogued objects inside the frame that the photo shows: the target itself, plus any other
    object brighter than CENTRE_CROP_MAX_MAG (a faint background galaxy is not part of the picture).
    (id, x, y, size arcmin) in image pixels, top-down; aliases at the same spot counted once."""
    sys.path.insert(0, str(ROOT / "tools"))
    import field_identity as FI
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    bodies, _ = FI.load_bodies()
    tb = _dbe_body(t)
    out = []
    for b in bodies:
        if b.get("ra") is None or b.get("dec") is None:
            continue
        is_t = tb is not None and b.get("id") == tb[2].get("id")
        mag = b.get("magnitude", b.get("mag"))
        if not is_t and (not isinstance(mag, (int, float)) or mag > CENTRE_CROP_MAX_MAG):
            continue
        try:
            sc = SkyCoord(float(b["ra"]) * 15.0, float(b["dec"]), unit=u.deg)   # the catalogue's RA is in hours
        except (TypeError, ValueError):
            continue
        xf, yf = w.world_to_pixel(sc)
        x, y = float(xf) * k, H - 1 - float(yf) * k             # FITS rows run bottom-up
        if not (0 <= x < W and 0 <= y < H):
            continue
        if any(math.hypot(x - o[1], y - o[2]) < 20 for o in out):
            continue
        out.append((str(b.get("id")), x, y, FI._size_arcmin(b)))
    return out


def _not_objects(t: Target, m):
    """Owner 2026-12-04, M 81: "There is something in the lower left that would be preserved from being left
    out" -- the lit-obstruction detector had flagged a blue glow holding NGC 2976 as foliage, so the crop cut
    the galaxy away. A flagged region that contains a catalogued object of the photo (_crop_objects) is
    not an obstruction: dropped. NGC 1365's two real foliage patches hold none and stay flagged."""
    try:
        import cv2 as _cv2
        import numpy as _np
        H, W = m.shape[:2]
        r = _dbe_wcs(t, _local_dir(t) / "output" / f"{t.id}_master.fits", (H, W), solve=False)
        if not r or r[0] is None:
            return m
        objs = _crop_objects(t, r[0], r[1], W, H)
        n, lab = _cv2.connectedComponents((m > 0).astype(_np.uint8))
        out = m.copy()
        for o in objs:
            i = lab[min(max(int(o[2]), 0), H - 1), min(max(int(o[1]), 0), W - 1)]
            if i:
                out[lab == i] = 0
                print(f"  not an obstruction: the flagged patch holds {o[0]}")
        return out
    except Exception as e:                                    # noqa: BLE001
        print(f"  ! obstruction check against the catalogue skipped ({type(e).__name__}: {e})")
        return m


def _centre_crop(t: Target, c: dict) -> dict:
    """Owner 2026-12-04: "for some small objects that are pretty much center frame, a better crop is center
    aligned crop" and "for images with multiple small objects instead of center frame it should be the mean
    position of them." The native crop's box, same size, moved to centre on the object -- or on the mean
    position of the photo's objects when there are several -- clamped inside the frame. Every object must be
    small (<= CENTRE_CROP_MAX_ARCMIN). Measured on the 11 single-object photos: the under-covered share inside
    the box changes by < 0.4 points (IC 1712 17.0% -> 13.7%), so centring costs no clean sky."""
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        W, H = c["of"]
        r = _dbe_wcs(t, _local_dir(t) / "output" / f"{t.id}_master.fits", (H, W), solve=False)
        if not r or r[0] is None:
            return c
        w, k = r
        objs = _crop_objects(t, w, k, W, H)
        tb = _dbe_body(t)
        if tb and not any(o[0] == str(tb[2].get("id")) for o in objs):   # the photo's own object always counts
            xf, yf = w.world_to_pixel(SkyCoord(t.ra, t.dec, unit=(u.hourangle, u.deg)))
            x, y = float(xf) * k, H - 1 - float(yf) * k
            objs = [o for o in objs if math.hypot(o[1] - x, o[2] - y) >= 20] + [(t.obj_name, x, y, tb[0])]
        if not objs or any((o[3] or 0) > CENTRE_CROP_MAX_ARCMIN for o in objs):
            return c
        ox = sum(o[1] for o in objs) / len(objs)
        oy = sum(o[2] for o in objs) / len(objs)
        if len(objs) == 1 and math.hypot(ox - W / 2, oy - H / 2) / min(W, H) > CENTRE_CROP_MAX_OFF:
            return c
        cw, ch = c["width"], c["height"]
        nx = int(round(min(max(ox - cw / 2, 0), W - cw)))
        ny = int(round(min(max(oy - ch / 2, 0), H - ch)))
        what = (f"the mean of {len(objs)} objects ({', '.join(o[0] for o in objs)})" if len(objs) > 1
                else f"the object ({objs[0][3]:.0f}')")
        print(f"  crop box centred on {what}: ({c['left']},{c['top']} -> {nx},{ny})")
        return dict(c, left=nx, top=ny, centred=[o[0] for o in objs], auto_box=[c["left"], c["top"]])
    except Exception as e:                                    # noqa: BLE001
        print(f"  ! crop not centred ({type(e).__name__}: {e})")
        return c


def _crop_shipped(t: Target, dst: Path, record: bool = True) -> dict:
    """The border crop at the telescope's own frame shape (owner 2026-11-28: "crop using the same
    aspect ratio that the native image came in as and you are allowed about maybe 30% of the bad
    edge in the image. I just don't want weird sliver images and we can state that it is cropped").
    From the master's registration record (which subs cover which part of the frame); recorded in
    data/crops.json under the shipped file's name, so the album and the site can say "cropped"."""
    rec_path = ROOT / "data" / "crops.json"
    if t.id in NO_CROP_TARGETS:
        print(f"  not cropped: {t.id} is shipped full frame (the owner's setting)")
        c = {"crop": False, "why": "owner: no crop", "target": t.id, "date": time.strftime("%Y-%m-%d")}
        allc = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
        allc[dst.name] = c                                  # the album must not still say "cropped"
        if record:                                          # album_ready: no album name yet
            rec_path.write_text(json.dumps(allc, indent=1), encoding="utf-8")
        return c
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import registration_record as RR
        from astropy.io import fits as _fits
        from PIL import Image, JpegImagePlugin
        rec = RR.load(t.id, ROOT)
        sub = next(iter(sorted((_local_dir(t) / "subs").glob("*.fit*"))), None)
        if not rec or not rec.get("H") or sub is None:
            c = {"crop": False, "why": "no registration record"}
        else:
            h = _fits.getheader(str(sub))
            # owner 2026-12-13 (NGC 2244: "that border artifact is making it hard to see my signature"): Siril's
            # 2-pass registration maps every sub onto ITS OWN chosen frame (the record's "ref"), then the stack is
            # re-referenced onto the PIN (setref, framing current). The picture has the pin's geometry: on the linear
            # masters the pin's coverage follows the edge noise better on 8 of 8 targets (12-13).
            ref = rec["ref"]
            try:
                pn = Path(_ref_file(t).read_text(encoding="utf-8").split("#")[0].strip()).name
                ref = next((k for k in rec["H"] if Path(k).name == pn), ref)
            except OSError:
                pass
            cov = RR.coverage(rec, ref)
            hard = None
            if True:                                        # lit trees etc., every class (tools/obstruction.py)
                import cv2 as _cv2
                import numpy as _np
                import obstruction as OB
                im = _cv2.imdecode(_np.fromfile(str(dst), _np.uint8), _cv2.IMREAD_COLOR)
                m = OB.detect(im)
                if m.any():
                    m = _not_objects(t, m)                  # a flagged patch holding a catalogued object is sky
                if m.any():
                    hard = OB.cells(m, cov.shape)
                    print(f"  lit obstruction found ({100 * m.mean():.1f}% of the frame): the crop leaves it out")
                # owner 2026-12-13 (NGC 2244 review): "that border artifact is making it hard to see my signature".
                # The record's coverage need not be the picture's (an ASIP 3 render stacked on an older pin), so thin-
                # edge noise SEEN in the signature corner is cut as well (tools/thin_edges.py).
                import thin_edges as TE
                e = TE.edge_mask(im) if t.id in THIN_EDGES_EVERYWHERE else TE.corner_mask(im)
                if e.any():
                    ec = OB.cells(e, cov.shape)                 # picture orientation, like `hard`
                    hard = ec if hard is None else (hard | ec)
                    print(f"  thin stack edge under the signature ({100 * e.mean():.2f}% of the frame): the crop leaves it out")
            c = RR.native_crop(cov, h["NAXIS1"] / h["NAXIS2"], hard=hard)
            if c.get("crop") and hard is None:
                c = _centre_crop(t, c)
        if c.get("crop"):
            im = Image.open(dst)
            sx, sy = im.size[0] / c["of"][0], im.size[1] / c["of"][1]
            box = (round(c["left"] * sx), round(c["top"] * sy),
                   round((c["left"] + c["width"]) * sx), round((c["top"] + c["height"]) * sy))
            kw = dict(qtables=im.quantization, subsampling=JpegImagePlugin.get_sampling(im))
            for k in ("exif", "icc_profile"):
                if im.info.get(k):
                    kw[k] = im.info[k]
            im.crop(box).save(dst, "JPEG", **kw)
            print(f"  cropped to the telescope's {c['aspect']:.4f} frame shape: keeps {100 * c['kept']:.0f}% "
                  f"({box[2] - box[0]} x {box[3] - box[1]})")
        else:
            print(f"  no crop: {c.get('why', '')}")
        allc = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
        allc[dst.name] = dict(c, target=t.id, date=time.strftime("%Y-%m-%d"))
        if record:                                          # album_ready: no album name yet
            rec_path.write_text(json.dumps(allc, indent=1), encoding="utf-8")
        return c
    except Exception as e:                                    # noqa: BLE001
        print(f"  ! crop not applied ({type(e).__name__}: {e})")
        return {"crop": False, "why": str(e)}


def album_ready(t: Target, src: Path, dst: Path) -> dict:
    """Owner 2026-12-13: "I almost expect the images in the review, to be the ones that will go to the real album, so
    signatures should be on there." What ship() does to the album copy -- the telescope-frame crop, then the owner's
    signature when the photo is on data/signature_photos.json -- done when the render ENTERS review, so the photo he
    rates is byte for byte the one that ships. Recorded beside it as <id>.album.json (the crop, for the raw's matching
    crop and the album's "cropped" label; signed; the source and both sha256); the record travels review -> confirm,
    and ship(ready=...) copies the photo verbatim: no second crop, never a second signature."""
    import hashlib
    dst = Path(dst)
    part = dst.with_name(dst.name + ".part")
    shutil.copy2(src, part)
    crop = _crop_shipped(t, part, record=False) if USE_PLAN else {"crop": False, "why": "no crops on this run"}
    signed, tag, tagged, _tag_op = False, None, False, None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import signature
        picked = set(json.loads((ROOT / "data" / "signature_photos.json").read_text(encoding="utf-8")))
        tag = signature.asip_tag(src)                         # "ASIP 3" under the signature (owner 2026-12-13)
        signed = bool(USE_PLAN and t.id in picked and signature.sign(part, tag=tag))
        # owner 2026-12-13: "For every image in our pipeline we should watermark the edge with ASIP 2 or ASIP 3"
        tagged = signed or bool(tag and signature.sign(part, tag=tag, with_marks=False))
        _tag_op = signature.TAG_OPACITY
    except Exception as e:                                    # noqa: BLE001
        tagged = signed
        print(f"  ! signature not applied ({type(e).__name__}: {e})")
    os.replace(part, dst)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()   # noqa: E731
    rec = {"target": t.id, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "crop": crop, "signed": signed,
           "asip_tag": (tag if tagged else None), "tag_opacity": (_tag_op if tagged else None),
           "source": str(src), "source_sha256": sha(src), "sha256": sha(dst)}
    dst.with_suffix(".album.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"  {t.id}: finished for the album in {dst.parent.name}/ ("
          + ("cropped" if crop.get("crop") else "full frame") + (", signed" if signed else "") + ")")
    return rec

def ship(t: Target, preview: Path, ready: dict | None = None) -> Path:
    """Copy the pipeline preview into photos/ as the shipped file.

    Dated from the CAPTURE, not the clock.

    Using today's date is right the night you shoot and wrong every time
    afterwards: re-conditioning NGC 654 and NGC 6712 to repair a black-crushed
    render produced `..._2026-08-19_conditioned.jpg` sitting NEXT TO the broken
    `..._2026-08-04_conditioned.jpg` instead of replacing it, so the album kept
    both and the repair read as a new observation that never happened.

    The date comes from the target's raw stack, which is the album's own
    convention (named from the Seestar's local timestamp) and is guaranteed to
    exist — every published image has a raw stack. Matching it also keeps the
    conditioned render paired with its raw for the compare slider. Falls back
    to today only when no raw is found, which should not happen.
    """
    stem = t.ship_stem or t.obj_name
    photos = ROOT / "photos"
    date = None

    # An already-published render keeps its own name. That name is referenced
    # from data/photo_options.json (the download pair and the compare slider),
    # so renaming it on a re-render orphans those entries and leaves the old
    # file behind as a duplicate.
    #
    # This is not hypothetical: taking the date from the raw instead produced
    # `M 31_2026-06-30_conditioned.jpg` beside the existing
    # `M 31_2026-08-01_conditioned.jpg`, because M 31's raw is
    # `M 31_2026-06-30_raw.jpg` and the two legitimately carry different dates.
    existing = sorted(photos.glob(f"{stem}_*_conditioned.jpg"))
    if existing:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", existing[-1].stem)
        if m:
            date = m.group(1)

    # Only a target being conditioned for the FIRST time needs a date chosen,
    # and then the capture is the right source — not the clock, which would
    # date it whenever the render happened to be run.
    if date is None:
        raws = sorted(p for p in photos.glob(f"{stem}_*.jpg")
                      if "_conditioned" not in p.stem)
        if raws:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", raws[-1].stem)
            if m:
                date = m.group(1)
    # A first-time object whose Seestar stack was never copied into photos/
    # (the 2026-11-23 drop: NGC 253, NGC 520, NGC 300) still has a capture
    # date: the subs its master was built from, named from the Seestar's local
    # timestamp exactly as the album's raws are. Their newest night, so a run
    # that crossed midnight is dated like the raw the Seestar writes last.
    if date is None:
        try:
            names = json.loads((_local_dir(t) / "output" / f"{t.id}_master.subs.json")
                               .read_text(encoding="utf-8")).get("subs", {})
            stamps = sorted(m.group(1) for n in names
                            if (m := re.search(r"_(\d{8})-\d{6}\.fits?$", n)))
            if stamps:
                s = stamps[-1]
                date = f"{s[:4]}-{s[4:6]}-{s[6:]}"
                print(f"  {stem}: no raw in photos/ — dated {date} from its subs")
        except (OSError, ValueError):
            pass
    if date is None:
        date = time.strftime("%Y-%m-%d")
        print(f"  ! no raw stack for {stem} to take a date from — using today. "
              f"A re-render will not replace an earlier one.")
    dst = photos / f"{stem}_{date}_conditioned.jpg"
    existed = dst.exists()
    shutil.copy2(preview, dst)
    print(f"→ {'replaced' if existed else 'shipped'}: {dst}")
    if ready is not None:                                   # finished in review (album_ready): shipped verbatim
        _crop = dict(ready.get("crop") or {"crop": False, "why": "finished in review"})
        _rec = ROOT / "data" / "crops.json"
        _allc = json.loads(_rec.read_text(encoding="utf-8")) if _rec.exists() else {}
        _allc[dst.name] = dict(_crop, target=t.id, date=time.strftime("%Y-%m-%d"))
        _rec.write_text(json.dumps(_allc, indent=1), encoding="utf-8")
        NT.stamp_if("crop", "ran" if _crop.get("crop") else "skipped",
                    "telescope frame crop: made when it entered review (the photo rated is the photo shipped)")
    elif USE_PLAN:
        _crop = _crop_shipped(t, dst)
        NT.stamp_if("crop", "ran" if _crop.get("crop") else "skipped",
                    f"telescope frame crop: {_crop.get('why') or _crop.get('aspect', '')}")
    else:
        NT.stamp_if("crop", "skipped", "shipping does not run crops on this run")
    # the owner's signature, bottom left (owner 2026-11-28); on the shipped copy only, after the
    # copy (and the crop), so a re-render never signs twice and the render in output/ stays clean
    _signed = False
    picked: set = set()
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import signature
        # only the photos the owner picks (owner 2026-11-28: "most of them are low subcount bad images
        # that I probably shouldn't put my signature on"): data/signature_photos.json, target ids
        try:
            picked = set(json.loads((ROOT / "data" / "signature_photos.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            picked = set()
        if ready is not None:                               # signed when it entered review: never twice
            _signed = bool(ready.get("signed"))
        elif USE_PLAN and t.id in picked and signature.sign(dst):
            _signed = True
            print("  signed (bottom left)")
        elif signature.sign(dst, with_marks=False):         # owner 2026-12-13: every pipeline photo carries its ASIP tag
            print(f"  ASIP tag (bottom left): {signature.asip_tag()}")
    except Exception as e:                                    # noqa: BLE001
        print(f"  ! signature not applied ({type(e).__name__}: {e})")
    NT.stamp_if("signature", "ran" if _signed else "skipped",
                "bottom-left signature applied" if _signed else
                "this photo is not in data/signature_photos.json" if t.id not in picked else
                "signature step did not write")
    NT.stamp_if("ship", "ran", f"album copy {dst.name}")
    NT.finish(dst)
    # owner 2026-12-11: the app bakes each photo's identity when ASIP conditions it (capture, integration by filter,
    # Bortle, moon, centre, pipeline version) -> data/image_metadata.json; never fatal
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import image_metadata
        image_metadata.bake([f"photos/{dst.name}"], t.id)
    except Exception as e:                                    # noqa: BLE001
        print(f"  ! image record not baked ({type(e).__name__}: {e})")
    return dst


def _preview_dst(shipped: Path) -> Path:
    """Where the stack preview must land to become `shipped`'s slider "before".

    publish.py builds compare pairs two ways, and the preview has to satisfy
    whichever one applies or it is not a mismatched pair — it is no pair at
    all, and the slider quietly keeps using the Seestar's single-night JPG.

      1. A pair DECLARED in data/photo_options.json wins outright
         (publish.py:399, "1a"). Its raw half is a fixed path, and it is
         routinely dated differently from the render — NGC 6664 pairs a
         2026-08-03 raw with a 2026-08-04 render. Honour that path.
      2. Otherwise publish buckets by date (publish.py:379), so the preview
         needs the SAME date as the render.

    Never the clock. Conditioning that finishes after midnight is normal — the
    observing session itself crosses midnight — and a clock-dated preview then
    misses both routes. That shipped once: NGC 6822's 70-sub preview landed at
    2026-08-20 beside a 2026-08-19 render.
    """
    rel = f"photos/{shipped.name}"
    opts = ROOT / "data" / "photo_options.json"
    if opts.exists():
        try:
            declared = (json.loads(opts.read_text(encoding="utf-8"))
                        .get("byPath") or {}).get(rel)
        except (json.JSONDecodeError, OSError):
            declared = None
        if declared:
            dl = declared.get("downloads") or []
            if len(dl) == 2 and dl[0].get("path"):
                raw = ROOT / dl[0]["path"]
                if raw.name != shipped.name:
                    return raw
    m = re.search(r"_(\d{4}-\d{2}-\d{2})_conditioned", shipped.stem)
    if not m:
        raise RuntimeError(
            f"cannot read a date out of {shipped.name!r} and no pair is "
            f"declared for it; the stack preview would be clock-dated and "
            f"silently unpaired")
    stem = shipped.name.rsplit("_", 2)[0]     # "NGC 6822_2026-08-19_conditioned.jpg" → "NGC 6822"
    return ROOT / "photos" / f"{stem}_{m.group(1)}.jpg"


def run_target(t: Target,
               wait_for_usb: bool = False,
               skip_copy: bool = False,
               classic_stack: bool = False,
               stretch: str = "legacy",
               recipe: str = "galaxy-protected",
               extra_args: list[str] | None = None,
               stack_preview: bool = False) -> Path:
    """End-to-end run for one target. Returns the shipped file path."""
    print(f"\n╔══ target: {t.id.upper()} ({t.obj_name}) preset={t.preset} "
          f"stack={'classic' if classic_stack else 'drizzle'} stretch={stretch} ══╗\n")
    NT.attach_for_preset(f"{t.id}|{time.strftime('%Y%m%d_%H%M%S')}|render", t.preset,
                         _local_dir(t) / "output" / f"{t.id}full_protected.trace.json")
    if wait_for_usb:
        wait_for_capture(t)
    subs_dir = _local_dir(t) / "subs"
    if not skip_copy:
        subs_dir = copy_subs(t)
    if _sub_count(subs_dir) == 0:
        raise RuntimeError(f"No subs found at {subs_dir}. Copy from USB or --skip-copy with local subs.")
    detect_and_reject_trees(subs_dir)
    master = stack(t, subs_dir, classic=classic_stack)
    bgext = master.parent.parent / "work_full" / f"{t.id}full_bgext.fits"
    bgext.parent.mkdir(parents=True, exist_ok=True)
    graxpert_bgext(master, bgext)
    preview = condition(t, bgext, stretch=stretch, recipe=recipe,
                        extra_args=extra_args)
    shipped = ship(t, preview)
    if stack_preview:
        from siril.stack_preview import ship_stack_preview
        # Date the preview from the render it is the "before" FOR, never from
        # the clock. publish.py buckets a compare pair by date
        # (publish.py:379), so a preview stamped with a different date than
        # its conditioned partner is not a mismatched pair — it is no pair at
        # all, and the slider silently falls back to the Seestar's
        # single-night JPG, which is the exact thing --stack-preview exists to
        # avoid. A session that crosses midnight makes those two dates differ
        # whenever conditioning finishes after 00:00, which is normal.
        ship_stack_preview(t.id, t.ship_stem or t.obj_name, t.ra, t.dec,
                           dst=_preview_dst(shipped))
    print(f"\n✓ DONE: {t.obj_name} → {shipped}\n")
    return shipped


def main() -> int:
    ap = argparse.ArgumentParser(description="Astro target pipeline runner")
    ap.add_argument("target", choices=sorted(TARGETS.keys()),
                    help="Which target to process (see TARGETS in this file)")
    ap.add_argument("--preset", choices=["galaxy", "nebula", "cluster"],
                    default=None,
                    help="Override the target's class. Selects the knob set in "
                         "PROTECTED_PRESET_ARGS (see this file)")
    ap.add_argument("--wait-for-usb", action="store_true",
                    help="Wait for Seestar capture to stabilise before copying")
    ap.add_argument("--skip-copy", action="store_true",
                    help="Assume subs are already in siril/<target>/subs/")
    ap.add_argument("--stack-preview", action="store_true",
                    help="Also ship an autostretched JPG of OUR master as the "
                         "compare-slider 'before'. Use whenever the stack draws "
                         "on frames the Seestar's own JPG does not contain "
                         "(i.e. subs combined across nights) — otherwise the "
                         "slider credits conditioning with the extra data, and "
                         "the two images do not share a crop so the slider's "
                         "ORB registration can fail outright. See "
                         "pipeline/stack_preview.py.")
    ap.add_argument("--recipe", choices=["galaxy-protected", "galaxy-gentle", "galaxy-pro", "default"],
                    default="galaxy-protected",
                    help="galaxy-protected (default) = the rebuilt measured "
                         "chain, knobs per --preset; galaxy-pro = the "
                         "SUPERSEDED 2026-07-29 recipe (June tone chain + pro "
                         "finish), kept for reference; default = raw preset knobs")
    ap.add_argument("--drizzle-stack", action="store_true",
                    help="(now the default) CFA drizzle, pixfrac 0.7")
    ap.add_argument("--classic-stack", action="store_true",
                    help="demosaic-first stacking. Was the default until "
                         "2026-08-20; it interpolates the Bayer pattern, "
                         "which averages neighbouring photosites and is the "
                         "single largest source of clumped ('murky') noise "
                         "in the whole chain — measured, it takes the sky's "
                         "lag-1 noise correlation from 0.23 at the sensor to "
                         "0.68 in the master. See experiments/MURK.md")
    ap.add_argument("--stretch", choices=["legacy", "ghs"], default="ghs",
                    help="Conditioning stretch path (default ghs = background-protected "
                         "GHS per PIPELINE_PLAN.md; legacy = pre-2026-07-29 MTF chain)")
    # Unrecognised flags are forwarded verbatim to the protected driver, so
    # every knob it exposes is reachable from here without this parser having
    # to mirror it. The driver rejects genuine typos itself.
    a, extra = ap.parse_known_args()
    t = TARGETS[a.target]
    if a.preset:
        t = Target(**{**t.__dict__, "preset": a.preset})
    if extra and a.recipe != "galaxy-protected":
        raise SystemExit(f"unrecognised arguments {extra} — passthrough only "
                         f"applies to --recipe galaxy-protected")
    run_target(t, wait_for_usb=a.wait_for_usb, skip_copy=a.skip_copy,
               classic_stack=a.classic_stack, stretch=a.stretch,
               recipe=a.recipe, extra_args=extra,
               stack_preview=a.stack_preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
