# lights/

The night's light frames (subs), as captured. Never edited by the app: every step reads them and writes into `work/`.

This night's 4 subs are in this folder, so you can look at a raw sub before downloading anything.

The sample dataset: **the best hour of M 31** out of every night it was photographed, 180 subs of 20 s through the
Seestar S30 Pro's IR-cut filter. Each of the 1,011 subs of that length was measured (star sharpness, roundness, star count,
sky darkness and signal) and the 180 that rank best across all five were kept: 108 from 2026-12-01, 68 from 2026-11-30 and
4 from 2026-09-18.

The pixels are exactly as the telescope saved them. The headers keep what the pipeline needs (exposure, gain, filter,
Bayer pattern, sensor temperature, focus position, pointing, the telescope model) and nothing about where they were taken:
the site's latitude and longitude are removed, the telescope's serial number is cut from TELESCOP, and the clock times are
replaced by a 20 s sequence from 18:00 (the field rotation of an alt-az mount, read against the real times, would give the
place away).

All three nights download from the release, one zip per night (the bigger nights in parts of about 430 MB): https://github.com/nfikes/astro-album-control-center/releases/tag/m31-sample-v1
Unpack them into `aacc_appdata/targets/` and each night lands in its own `M 31/captures/<night>/lights/`, so the first
**Condition images** press works on real data.
