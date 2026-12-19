# Astrophotography Preset Design Notes

Consolidated learnings from the M56 iteration series (iter 1–39+, 2026-07-17/18).
These principles apply across cluster / nebula / galaxy targets, and generalize
to any post-processed astro image.

---

## Sky-neutrality rule

**The sky must be uniform neutral black** — R=G=B in dark-sky pixels, no chroma
shift. This is what the eye reads as "real sky at night."

**Stars keep their natural spectral color** — a blue star should render blue, a
red giant should render red. Never strip color from stars in the name of
neutralizing sky.

**How to enforce:**
- Chroma neutralization masked to Y < 0.12–0.20 (dark sky only)
- Warm shift / color correction masked to Y > 0.10–0.15 (non-sky only)
- Verification: R median ≈ G median ≈ B median in dark pixels (delta < 0.005)

## Star-glow is a feature

Natural Gaussian falloff around stars is desired — it's what makes the image
read as real. Only BLUE HALOS (Rayleigh atmospheric scattering artifact) are
the artifact to remove. Never over-sharpen away the glow.

## Restraint over aggression

Every "one more knob" edit compounds artifacts. Iter 6/7/15/28 all failed
because each individual change was locally justifiable but the stack together
produced blocky, blue-halo'd, chroma-noisy output. Iter 8 recovery: delete
half the pipeline stages.

**Warning parameters:**
- unsharp amount > 0.30
- mtf shadow > 0.05
- denoise mod > 0.7
- chroma neutralization threshold > 0.35

## Optimize for the general viewer

Restrained processing = broad appeal. Aggressive processing wins on individual
metrics (sharper, darker, more saturated) but reads as *processed* to a
general viewer. The benchmark's discipline prioritizes broad appeal via
natural gradients, subtle warm palette, and preserved star glow.

---

## Denoise philosophy — the four goals

From M56 iter 38 feedback:

1. **Preserve continuity** — light levels gradually increase from sky to
   stars. No hard boundaries. Star halos have gradual falloff.
2. **Zero blotchiness** — no wave-like undulations in brightness. The sky
   should not have "puddles" of similar-value pixels.
3. **Sharpness preserving** — sharp features present in the original stay
   sharp. Star cores, cluster edges, dust lanes.
4. **Don't crush background to uniformity** — leave SOME original noise/
   texture in the sky. Perfect flatness looks artificial. Residual noise
   should sit BELOW the brightness curve's black-point threshold so
   levels+gamma crushes it to black anyway.

The denoise doesn't need to be perfect — it needs to keep noise BELOW where
the subsequent black-point crush will hide it.

## Puddle detection — quantitative blotchiness metric

Standard variance metrics measure luminance spread; they can't distinguish
random noise from patchy denoise. A puddle is a **connected region of pixels
whose deviation from the local mean is unusually LOW** — the tell-tale
signature of collaborative-filter denoisers (BM3D, NLM, bilateral, DA3D)
grouping similar patches and averaging them.

**Algorithm** (see `pipeline/presets/detect_puddles.py`):
1. Compute Y-channel luminance
2. Local mean via Gaussian blur (sigma ~6 px)
3. Deviation = |Y - local mean|
4. Puddle candidates: deviation < 50% of global-median-deviation
5. Connected components; keep those ≥ 25 px in size
6. Report: count, total area, largest, % of sky affected

**Iter 34 measurements:** 12,503 puddles, 21.6% of sky area
**Benchmark (target):** 3,575 puddles, 9.7% of sky area
**Ratio: 2.2× more puddled than benchmark** — visible to the naked eye.

## Puddle mitigation strategies

**Path A — Less upstream denoise**
- GraXpert strength 0.25 → 0.10
- Siril `denoise -da3d` → disabled
- Downstream BM3D → disabled
- Accept more raw noise. Puddles physically can't form without denoisers.

**Path B — Puddle-disruption via random dither**
- Keep normal denoise stack
- Add ±0.005 random dither to sky pixels only (Y < 0.25)
- Statistically breaks up correlated regions
- Dither amplitude below sky std → invisible in final output after
  levels+gamma crush

Path A is philosophically cleaner ("don't create the problem"). Path B is
useful when upstream can't be reduced (locked-in pipeline).

---

## Brightness transforms — Hubble-style vs S-curve

The classic Hubble press-image aesthetic isn't an S-curve — it's a
**levels + gamma** operation:

```
Y_norm = max(Y - black_point, 0) / (white_point - black_point)
Y_out  = Y_norm ^ gamma        # gamma < 1 brightens mids
```

**Effects:**
1. Anything below `black_point` → pure black (sky vanishes)
2. Gamma 0.4–0.6 on what remains → dramatic mid-tone boost
3. `white_point < 1.0` → soft highlight compression

**Measured on iter 34 base + Hubble D (bp=0.11, gamma=0.5):**
- Y_med: 0.102 → 0.000 (pure black sky)
- p99:   0.199 → 0.316 (bright cluster)
- Y_max: 0.846 → 0.909 (peaks preserved, not clipped)

## S-curve limitations for astro

S-curves have a pivot around the midpoint (0.30-0.40). Below the pivot,
output < input; above, output > input. When the pivot is BELOW your image's
median Y (e.g. pivot=0.10, sky Y=0.10), sky lands on the steep part of the
sigmoid and gets AMPLIFIED — the opposite of what astro wants.

For astro, pivot must be ABOVE sky-Y so shadows land in the compressive toe.
This is equivalent to a levels+gamma operation, so use that directly.

## Filmic Hable/Uncharted-2 mistake

The Hable filmic operator (`(x*(A*x + C*B) + D*E) / (x*(A*x + B) + D*F) - E/F`)
is designed for HDR→SDR mapping where inputs are large (up to `white=11.2`).

Applied to normalized [0,1] astro inputs with the default `white=11.2`, only
the toe of the curve is used — output maxes out at 0.55 = **image gets 45%
DIMMER**. Not what we want.

If using Hable, set `white=2-4` so the input range spans the full curve.
Or use Hubble levels+gamma instead — same idea, simpler formula.

---

## Color correction — additive vs multiplicative

**Additive shift** (rgb += (dR, dG, dB)):
- Fixed constant regardless of pixel brightness
- Helpless against multiplicative boost amplification
- Iter 32 showed that after above-sky-boost 1.6× amplified blue asymmetry,
  a +0.03 R / -0.02 B additive shift barely moved the ratio

**Multiplicative color correction** (rgb *= (mR, mG, mB)):
- Fixes RATIO at every brightness level
- Wildfire-smoke Rayleigh scattering multiplies the blue channel
  proportionally, so the correction should also be multiplicative
- Iter 32: R×1.10, B×0.90 successfully moved cluster core R-B from -0.023
  to +0.010 (approaching benchmark's +0.026)

## Wildfire smoke stress test

The M56 iterations target shots taken during Canadian wildfire smoke coverage
— the hardest possible input. If the preset produces good output on adversarial
data, clean-sky nights of the same rig will look dramatically better:
- Higher input SNR baseline (no smoke absorption)
- Neutral color palette (no atmospheric tint to fight)
- Flatter backgrounds without denoise gymnastics
- Cluster core resolution improved (no smoke blur)

Design against the smoke-degraded case; clean-sky auto-improves.

---

## Star-mask separation (StarNet++-style, classical)

For "dark sky + bright stars" processing without smoothing star cores:

1. `background = grey_opening(Y, size=N)` — morphological opening removes
   bright features smaller than the SE. Result: "starless" luminance.
2. `stars = Y - background` — the point-source layer at exact original
   pixel brightness.
3. Denoise `background` (aggressively if desired — no stars to preserve).
4. Feather star edges with small Gaussian (continuity).
5. Optionally blend 20% original background back for texture preservation.
6. Recombine: `Y_final = background_processed + stars`.

**SE size trade-off:**
- Small SE (5-7 px) — preserves sharp star edges, misses larger diffuse sources
- Large SE (11+ px) — catches diffuse features into background layer, blurs
  star-adjacent regions

## Where puddles come from

The puddle detector revealed that upstream stages (GraXpert AI + Siril
`denoise -da3d`) create the puddles BEFORE cluster_finish.py runs.
Downstream BM3D just adds a fresh layer of BM3D-flavored puddles without
disrupting the upstream ones.

Fix at the source (Path A) is far more effective than layering more denoise
(any path B/C/D). If you can't reduce upstream, add dither.

---

## Pipeline stage ordering

**Working order** (established through iter series):

1. Sub stacking (siril: convert, register, stack)
2. Background extraction (GraXpert AI)
3. Denoise (GraXpert AI — LIGHT strength: 0.10-0.25)
4. Plate solve + PCC (siril, color calibration)
5. Autostretch (siril, target 3% background)
6. GHT stretch (siril, brightness lift)
7. mtf black-point re-anchor (siril, if needed)
8. Saturation (siril, modest 0.15-0.30)
9. Downstream chroma denoise + neutralization (cluster_finish.py)
10. Star-mask separation + light background denoise (cluster_finish.py)
11. Multiplicative color correction / warm shift (cluster_finish.py)
12. Optional above-sky luminance boost or filmic-log (cluster_finish.py)
13. Final saturation touch-up (cluster_finish.py)
14. Save PNG lossless + JPEG q97

## What doesn't work

- `asinh` on top of already-stretched data (double-stretch) — lifts sky
- `mtf 0.02 X 0.6` (highlight compression) — amplifies mid-tone noise
- Median filter Pre-pass (creates piecewise-flat plateaus — visible)
- Aggressive BM3D at sigma > 0.10 (over-smooths cluster diffuse light)
- Additive warm shift against multiplicative color bias
- Multiple denoise stages (each adds its own artifact signature)

---

## Reference measurements (M56 benchmark, iter 34 base)

| Metric                | Benchmark | Iter 34 | Target for iter 40+ |
|-----------------------|-----------|---------|---------------------|
| Y median              | 0.110     | 0.102   | after Hubble D: 0.00 |
| Y p99                 | 0.194     | 0.199   | after Hubble D: 0.32 |
| Y max                 | 0.918     | 0.846   | 0.90+ (natural)     |
| Sky std               | 0.026     | 0.032   | 0.026-0.030         |
| Sky R-B               | +0.000    | +0.014  | +0.010 to +0.020    |
| Cluster core R-B      | +0.026    | +0.014  | +0.020 to +0.030    |
| Puddles detected      | 3,575     | 12,503  | < 5,000             |
| Puddle area fraction  | 9.7%      | 21.6%   | < 12%               |

---

## Internal API

`pipeline/presets/image_inspect.py` consolidates the primitives:

- `find_puddles(rgb)` — puddle detection, returns mask + stats
- `blotchiness_metric(rgb)` — variance-of-local-variance at scales 3/8/15
- `chroma_report(rgb)` — per-Y-band chroma bias
- `sky_stats(rgb)` — luminance median, std, dark-sky R/G/B
- `cluster_core_stats(rgb, cx, cy)` — cluster peak brightness + color
- `star_align(bench, iter)` — astroalign wrapper for iter vs benchmark
- `render_puddle_overlay(rgb, mask)` — red-overlay visualization
- `render_zoom_grid(bench, iter, cx, cy)` — 1×/2×/5× sky comparison
- `render_sxs(images, labels)` — labeled side-by-side
- `apply_brightness_lut(rgb, lut)` — luminance-preserving LUT
- `hubble_levels(rgb, bp, wp, gamma)` — the Hubble look

CLI:
```
python3 pipeline/presets/image_inspect.py puddles      <image.jpg>
python3 pipeline/presets/image_inspect.py blotchiness  <iter.jpg> <bench.jpg>
python3 pipeline/presets/image_inspect.py chroma       <image.jpg>
python3 pipeline/presets/image_inspect.py stats        <image.jpg>
python3 pipeline/presets/image_inspect.py align        <iter.jpg> <bench.jpg>
python3 pipeline/presets/image_inspect.py zoom-grid    <iter.jpg> <bench.jpg>
```
