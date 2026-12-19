#!/bin/bash
# Generic deep-sky pipeline driver. Substitutes target / preset / paths
# into the chosen .ssf template, runs the GraXpert + Siril stages.
#
# Usage:
#   run_preset.sh <preset> <label> <subs_dir> <ra> <dec>
#
# Args:
#   preset    "galaxy" or "nebula" (selects ../presets/<preset>.ssf)
#   label     short basename for outputs (e.g. m31, ngc7000)
#   subs_dir  absolute path to a folder of *.fit raw subs
#             (all .fit files in this dir will be stacked together —
#             pre-filter for the exposure you want)
#   ra        target J2000 RA  "HH:MM:SS"
#   dec       target J2000 Dec "+DD:MM:SS"
#
# Example:
#   run_preset.sh nebula ngc7000 \
#     "~/.../photos/andromeda_stack/NGC 7000_sub" \
#     20:58:48 +44:20:00
#
# Outputs land in ./<label>/output/ next to this driver.

set -e
PRESET=$1
LABEL=$2
SUBS=$3
RA=$4
DEC=$5

if [ -z "$DEC" ]; then
  echo "Usage: $0 <galaxy|nebula> <label> <subs_dir> <ra> <dec>" >&2
  exit 1
fi

PRESETS_DIR=$(cd "$(dirname "$0")" && pwd)
SIRIL_DIR=$(cd "$PRESETS_DIR/.." && pwd)
TARGET_DIR=$SIRIL_DIR/$LABEL
WORK=$TARGET_DIR/work
OUT=$TARGET_DIR/output

mkdir -p "$WORK" "$OUT"
cd "$WORK"

ts() { date +"%H:%M:%S"; }
LOG=$WORK/${LABEL}_run.log
: > "$LOG"

echo "[$(ts)] $LABEL ($PRESET) starting" | tee -a "$LOG"

# ── 1/5 symlink the subs ───────────────────────────────────────────────
i=1
rm -f sub_*.fit
for f in "$SUBS"/*.fit; do
  printf -v name "sub_%03d.fit" "$i"
  ln -s "$f" "$name"
  i=$((i+1))
done
NSUBS=$(ls sub_*.fit 2>/dev/null | wc -l | tr -d ' ')
echo "[$(ts)] linked $NSUBS subs from $SUBS" | tee -a "$LOG"

# ── 2/5 Siril: convert + register + stack ──────────────────────────────
echo "[$(ts)] 2/5 convert + register + stack" | tee -a "$LOG"
cat > /tmp/${LABEL}_stack.ssf <<EOF
requires 1.4.0
setext fit
cd "$WORK"
convert light -debayer
register light
stack r_light rej w 3 3 -norm=addscale -output_norm -out=${LABEL}_master
load ${LABEL}_master
mirrorx
crop 100 100 1960 3640
savetif ${LABEL}_for_graxpert
save ../output/${LABEL}_master
close
EOF
siril-cli -d "$WORK" -s /tmp/${LABEL}_stack.ssf >> "$LOG" 2>&1

# ── 3/5 GraXpert background extraction ─────────────────────────────────
echo "[$(ts)] 3/5 GraXpert background extraction" | tee -a "$LOG"
graxpert -cli -cmd background-extraction \
  -output "$WORK/${LABEL}_bgext.fits" \
  -gpu false \
  "$WORK/${LABEL}_for_graxpert.tif" >> "$LOG" 2>&1

# ── 4/5 GraXpert denoise ───────────────────────────────────────────────
# Strength varies by target class. Galaxy targets have bright cores + fine
# dust-lane detail that softens quickly under aggressive denoise, so 0.3
# keeps structure sharp. Nebulae are lower surface-brightness with fewer
# hard edges — 0.6 crushes shot noise the mag-2 nebula stretch would
# otherwise amplify into visible grain, without visible detail loss.
case "$PRESET" in
  # 0.5 for nebula — iter 14 at 0.4 measured cleaner than M31 numerically
  # but user still saw grain, so pushing GraXpert upstream one notch.
  # Stopping at 0.5 (not 0.6) because 0.6 caused visible "wet paint"
  # smoothing artifacts in earlier iterations.
  nebula)  DENOISE_STRENGTH=0.5 ;;
  galaxy)  DENOISE_STRENGTH=0.3 ;;
  # Iter 15 experiment reverted: GraXpert at 0.45 measured BLOTCHIER
  # than 0.25 (1.60× vs 1.26×) — the AI denoiser at higher strength
  # creates its own "patch" smoothing signature that survives all
  # downstream stages. 0.25 gives the cleanest input to Siril's stretch.
  cluster) DENOISE_STRENGTH=0.10 ;;   # iter 39A: 0.25 → 0.10, test less-upstream-denoise hypothesis
  *)       DENOISE_STRENGTH=0.3 ;;
esac
echo "[$(ts)] 4/5 GraXpert denoise (strength=$DENOISE_STRENGTH, ~14 min CPU)" | tee -a "$LOG"
graxpert -cli -cmd denoising \
  -output "$WORK/${LABEL}_denoised.fits" \
  -gpu false \
  -strength "$DENOISE_STRENGTH" \
  "$WORK/${LABEL}_bgext.fits" >> "$LOG" 2>&1

# ── 5/5 Siril: render the preset ───────────────────────────────────────
echo "[$(ts)] 5/5 render $PRESET preset" | tee -a "$LOG"
sed -e "s|{{WORK}}|$WORK|g" \
    -e "s|{{OUT}}|$OUT|g" \
    -e "s|{{LABEL}}|$LABEL|g" \
    -e "s|{{TARGET_RA}}|$RA|g" \
    -e "s|{{TARGET_DEC}}|$DEC|g" \
    "$PRESETS_DIR/$PRESET.ssf" > /tmp/${LABEL}_final.ssf
siril-cli -d "$WORK" -s /tmp/${LABEL}_final.ssf >> "$LOG" 2>&1

# ── 6/7 GraXpert AI end-pass on the fully-composed image ──────────────
# Nebula preset only: the M20 iteration series proved that fragmented
# in-Siril denoise passes don't fully catch chroma noise once stars +
# starless are merged. Running GraXpert as one unified pass on the
# final TIFF hits the whole image as a single signal — cut blue-channel
# noise ~50%. Galaxy preset skips this because M31's 60-min integration
# doesn't need it (galaxy pipeline is calibrated to iter 15 of the M31
# recipe, no end-pass required).
if [ "$PRESET" = "nebula" ]; then
  echo "[$(ts)] 6/7 GraXpert AI end-pass denoise" | tee -a "$LOG"
  graxpert -cli -cmd denoising \
    -output "$WORK/${LABEL}_endpass" \
    -gpu false \
    -strength 0.6 \
    "$OUT/${LABEL}_16bit.tif" >> "$LOG" 2>&1
  # Convert GraXpert's FITS output back to TIF via Siril. Siril's savetif
  # handles the FITS-bottom-up ↔ TIF-top-down Y-axis conversion cleanly;
  # do NOT add mirrory here (an earlier version did and produced upside-
  # down output — the double conversion re-flipped what savetif already
  # handled).
  cat > /tmp/${LABEL}_endpass_export.ssf <<EOF
requires 1.4.0
setext fits
cd "$WORK"
load ${LABEL}_endpass
savetif $OUT/${LABEL}_16bit
savejpg $OUT/${LABEL}_preview
close
EOF
  siril-cli -d "$WORK" -s /tmp/${LABEL}_endpass_export.ssf >> "$LOG" 2>&1
fi

# ── 7/7 Chroma-only YCbCr denoise ──────────────────────────────────────
# See presets/nebula_finish.py — median + gaussian smooth on Cb/Cr only;
# luminance (Y) untouched so structural detail (stars, dust lanes) is
# preserved. Nebula uses it to knock blue-channel noise ~50% after the
# GraXpert end-pass. Cluster uses it for the same reason: wildfire-smoke
# shots + strong shadow crush leave blue chroma speckle in the dark sky
# that stays uniform after this pass (addresses iter-2 "less blue pixels
# / more uniform dark sky" feedback). Galaxy skips it — M31's 60-min
# integration doesn't need it and it costs no visible benefit.
if [ "$PRESET" = "nebula" ]; then
  echo "[$(ts)] 7/7 chroma-only YCbCr denoise" | tee -a "$LOG"
  python3 "$PRESETS_DIR/nebula_finish.py" \
    "$OUT/${LABEL}_preview.jpg" \
    "$OUT/${LABEL}_preview.jpg" >> "$LOG" 2>&1
elif [ "$PRESET" = "cluster" ]; then
  # Cluster uses its own finisher — extends the nebula YCbCr chroma pass
  # with a dark-sky chroma-neutralize step that eliminates blue tint in
  # the darkest pixels (see cluster_finish.py header).
  echo "[$(ts)] 7/7 cluster chroma denoise + dark-sky neutralize" | tee -a "$LOG"
  python3 "$PRESETS_DIR/cluster_finish.py" \
    "$OUT/${LABEL}_preview.jpg" \
    "$OUT/${LABEL}_preview.jpg" >> "$LOG" 2>&1
fi

# ── auto-number this iteration ────────────────────────────────────────
# Every run gets a permanent iterN_preview.jpg / iterN_16bit.tif copy so
# the last N attempts don't get clobbered by the next re-run. The
# generic `${LABEL}_preview.jpg` is also kept as a "latest" pointer for
# tooling that just wants "the current one".
#
# Detects next N by scanning `${LABEL}_iter*_preview.jpg` in the output
# dir — no state file, no counter to reset. First run for a label lands
# as iter1.
NEXT=1
if compgen -G "$OUT/${LABEL}_iter*_preview.jpg" > /dev/null; then
  NEXT=$(ls "$OUT"/${LABEL}_iter*_preview.jpg 2>/dev/null \
        | sed -E 's|.*/'"${LABEL}"'_iter([0-9]+)_preview\.jpg$|\1|' \
        | sort -n | tail -1)
  NEXT=$((NEXT + 1))
fi
ITER_TAG="iter${NEXT}"
cp "$OUT/${LABEL}_preview.jpg" "$OUT/${LABEL}_${ITER_TAG}_preview.jpg" 2>/dev/null || true
cp "$OUT/${LABEL}_16bit.tif"   "$OUT/${LABEL}_${ITER_TAG}_16bit.tif"   2>/dev/null || true
# Stash the exact preset that produced this iteration so we can trace
# settings back later (parameters drift as we tune between runs).
cp "$PRESETS_DIR/$PRESET.ssf" "$OUT/${LABEL}_${ITER_TAG}_settings.ssf" 2>/dev/null || true

echo "[$(ts)] DONE → $OUT/${LABEL}_${ITER_TAG}_preview.jpg" | tee -a "$LOG"
