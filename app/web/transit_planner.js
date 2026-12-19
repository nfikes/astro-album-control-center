// Known-transit decision logic (owner 2026-12-08).
//
// Plain functions, no DOM: the planner in app.js renders them, and Claude's
// check calls recommendTransit() from node.  Weather decides the
// recommendation: every forecast hour that overlaps the crossing
// (ingress -> egress) must be cloudless, with total cloud <= the Settings
// value (default 10 %) and no low/mid/high layer above 20 %.  Clouds in the
// 30 min either side are a note, not a veto: they cost the before/after
// comparison.  A transit is only recommended when the crossing is dark and
// the host is above 30 deg throughout.
const TransitPlanner = (function () {
  "use strict";

  const HOUR_MS = 3600e3;
  const MIN_MS = 60e3;
  const DAY_MS = 86400e3;
  const JD_UNIX_EPOCH = 2440587.5;
  const RAD = Math.PI / 180;

  function jdToMs(jd) { return (Number(jd) - JD_UNIX_EPOCH) * DAY_MS; }
  function msToJd(ms) { return Number(ms) / DAY_MS + JD_UNIX_EPOCH; }

  function asNumber(v, fallback) {
    if (v === null || v === undefined || v === "") return fallback;
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  /** Local clock label for an hourly forecast slot, e.g. "02:00". */
  function hourLabel(ms) {
    const d = new Date(ms);
    return `${String(d.getHours()).padStart(2, "0")}:00`;
  }

  /** Angular separation in degrees between two equatorial positions. */
  function angularSeparationDeg(ra1, dec1, ra2, dec2) {
    const r1 = ra1 * RAD, r2 = ra2 * RAD, d1 = dec1 * RAD, d2 = dec2 * RAD;
    const c = Math.sin(d1) * Math.sin(d2) + Math.cos(d1) * Math.cos(d2) * Math.cos(r1 - r2);
    return Math.acos(Math.max(-1, Math.min(1, c))) / RAD;
  }

  /**
   * BJD_TDB minus UTC, in days, for a star at (raDeg, decDeg) -- owner 2026-12-17: "make sure that we are looking at the
   * transit frames correctly". Published mid-times are barycentric (BJD_TDB); a clock reads UTC. The light reaches the
   * Earth up to 8.3 min before or after it reaches the Sun's side of the orbit, plus TDB - UTC = 69.184 s (37 leap
   * seconds, none announced since 2017). WASP-93 on 2026-12-17: +4.9 min, so the 12-16 plan came 4.9 min late.
   * Low-precision Sun (Astronomical Almanac): within ~5 s of a full barycentric reduction.
   */
  function bjdMinusUtcDays(jd, raDeg, decDeg) {
    const n = Number(jd) - 2451545.0;
    const g = (357.528 + 0.9856003 * n) * RAD;
    const lam = (280.460 + 0.9856474 * n + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * RAD;
    const R = 1.00014 - 0.01671 * Math.cos(g) - 0.00014 * Math.cos(2 * g);
    const eps = (23.439 - 0.0000004 * n) * RAD;
    const ra = Number(raDeg) * RAD, dec = Number(decDeg) * RAD;
    if (!Number.isFinite(ra) || !Number.isFinite(dec)) return 69.184 / 86400;
    // the Earth seen from the Sun is the Sun seen from the Earth, turned round
    const ex = -R * Math.cos(lam), ey = -R * Math.cos(eps) * Math.sin(lam), ez = -R * Math.sin(eps) * Math.sin(lam);
    const dot = ex * Math.cos(dec) * Math.cos(ra) + ey * Math.cos(dec) * Math.sin(ra) + ez * Math.sin(dec);
    return (dot * 499.004784 + 69.184) / 86400;
  }

  /** A barycentric Julian date (TDB) as UTC milliseconds, for a star at (raDeg, decDeg). */
  function bjdToMs(bjd, raDeg, decDeg) {
    let jd = Number(bjd) - bjdMinusUtcDays(bjd, raDeg, decDeg);
    jd = Number(bjd) - bjdMinusUtcDays(jd, raDeg, decDeg);
    return jdToMs(jd);
  }

  /**
   * Every transit of `planet` that overlaps [startMs, endMs).
   * Mid = T0 + n*P (BJD_TDB, turned into UTC for the host's position);
   * ingress/egress are half the published duration either side;
   * uncertainty in minutes = sqrt(sT0^2 + (n*sP)^2).
   */
  function predictTransits(planet, startMs, endMs) {
    if (!planet) return [];
    const t0 = asNumber(planet.pl_tranmid, NaN);
    const periodDays = asNumber(planet.pl_orbper, NaN);
    const durationH = asNumber(planet.pl_trandur, NaN);
    if (!Number.isFinite(t0) || !(periodDays > 0) || !(durationH > 0)) return [];
    const periodMs = periodDays * DAY_MS;
    const halfMs = durationH * HOUR_MS / 2;
    const t0Ms = jdToMs(t0);
    const a = Math.min(asNumber(startMs, NaN), asNumber(endMs, NaN));
    const b = Math.max(asNumber(startMs, NaN), asNumber(endMs, NaN));
    if (!Number.isFinite(a) || !Number.isFinite(b)) return [];
    const sT0 = asNumber(planet.pl_tranmiderr1, 0) * DAY_MS / MIN_MS;
    const sP = asNumber(planet.pl_orbpererr1, 0) * DAY_MS / MIN_MS;
    const first = Math.floor((a - halfMs - t0Ms) / periodMs) - 1;
    const last = Math.ceil((b + halfMs - t0Ms) / periodMs) + 1;
    const out = [];
    for (let n = first; n <= last; n++) {
      const mid = bjdToMs(t0 + n * periodDays, planet.ra, planet.dec);
      const ingress = mid - halfMs;
      const egress = mid + halfMs;
      if (egress < a || ingress > b) continue;
      out.push({
        n,
        ingress_ms: ingress,
        mid_ms: mid,
        egress_ms: egress,
        duration_h: durationH,
        uncertainty_min: Math.sqrt(sT0 * sT0 + (n * sP) * (n * sP)),
      });
    }
    out.sort((x, y) => x.mid_ms - y.mid_ms);
    return out;
  }

  /**
   * The noise model, calibrated on this telescope's own transit-field nights (owner 2026-12-17: "transits should show
   * their star dip brightness change so that I know which nights might be easier to capture"). The old model (0.5 % per
   * 10 min at V 10, no baseline) promised WASP-93 b 3.3 sigma; the night reached about 1.2.
   *  - Scatter of one 20 s sub, green channel, 2 px aperture, IRCUT (data/science/fields): WASP-35 G 10.85 -> 3.84 % and
   *    2.82 %, WASP-93 G 10.98 -> 3.53 %; median 3.53 % at G 10.9. Sky-limited, so x10^(0.4 dG) (TOI-6016, G 11.92 at
   *    10 s: 15.0 % measured, 12.8 % predicted).
   *  - Depth errors measured 0.95-1.37x the white-noise value (median 1.16: red noise, systematics).
   *  - A dithered Seestar plan kept 69 % of its possible subs (WASP-93: 344 of 501, the rest lost at 92 dither moves).
   *  - The dip averaged over the crossing is about 0.8 of the published depth (limb darkening, ingress and egress).
   */
  const SUB_PCT_REF = 3.53, G_REF = 10.9, CADENCE_S = 21, KEPT = 0.69, RED = 1.16, MEAN_DIP = 0.8;

  function hostMag(planet) {
    return asNumber(planet && (planet.sy_gaiamag ?? planet.mag), 11);
  }

  /** Scatter of one 20 s sub for a host of this magnitude, in percent. */
  function subNoisePct(mag) {
    return SUB_PCT_REF * Math.pow(10, 0.4 * (asNumber(mag, 11) - G_REF));
  }

  /** Scatter of the average over durationMin minutes (default 10), in percent. */
  function transitNoisePct(mag, durationMin) {
    const n = Math.max(1, asNumber(durationMin, 10) * 60 / CADENCE_S * KEPT);
    return subNoisePct(mag) / Math.sqrt(n);
  }

  /**
   * What one night can show of a transit: inMin minutes of the crossing and baseMin minutes of baseline (both sides
   * together) captured. sigma_pct is the error of the measured dip; snr = mean dip / sigma.
   */
  function transitExpectation(planet, inMin, baseMin) {
    const depth = asNumber(planet && planet.depth_pct, 0);
    const sub = subNoisePct(hostMag(planet));
    const nIn = Math.max(0, asNumber(inMin, 0)) * 60 / CADENCE_S * KEPT;
    const nBase = Math.max(0, asNumber(baseMin, 0)) * 60 / CADENCE_S * KEPT;
    const sigma = nIn >= 1 && nBase >= 1 ? RED * sub * Math.sqrt(1 / nIn + 1 / nBase) : Infinity;
    return { depth_pct: depth, sub_pct: sub, bin10_pct: transitNoisePct(hostMag(planet), 10),
      sigma_pct: sigma, snr: Number.isFinite(sigma) ? MEAN_DIP * depth / sigma : 0 };
  }

  /** How many sigma the dip should reach: the whole crossing and an hour of baseline each side unless given. */
  function transitSignificance(planet, durationMin, baselineMin) {
    if (!planet) return 0;
    const dur = asNumber(durationMin, asNumber(planet.pl_trandur, 1) * 60);
    return transitExpectation(planet, dur, baselineMin === undefined ? 120 : baselineMin).snr;
  }

  function hourBad(h, maxCloud, maxLayer) {
    if (!h) return null;
    const cloud = asNumber(h.cloud, 100);
    if (cloud > maxCloud) return { kind: "clouds", value: cloud, at: h.time_ms };
    for (const [key, name] of [["low", "low clouds"], ["mid", "mid clouds"], ["high", "high clouds"]]) {
      const v = asNumber(h[key], 0);
      if (v > maxLayer) return { kind: name, value: v, at: h.time_ms };
    }
    return null;
  }

  function noteText(h, maxCloud, maxLayer) {
    const bad = hourBad(h, maxCloud, maxLayer);
    if (!bad) return "";
    return `${bad.kind} ${Math.round(bad.value)}% at ${hourLabel(bad.at)}`;
  }

  /**
   * recommendTransit(transit, hours, opts)
   *
   * transit: { ingress_ms, egress_ms, alt_ok, dark_ok, [note] }
   * hours:   [{ time_ms, cloud, low, mid, high }]   (hourly forecast bins)
   * opts:    { maxCloud = 10, maxLayer = 20, baselineMs = 30 min }
   * returns: { recommended: bool, reason: string, note: string }
   */
  function recommendTransit(transit, hours, opts = {}) {
    const maxCloud = asNumber(opts.maxCloud, 10);
    const maxLayer = asNumber(opts.maxLayer, 20);
    const baselineMs = asNumber(opts.baselineMs, 30 * MIN_MS);
    const fail = (reason) => ({ recommended: false, reason, note: "" });

    if (!transit || !Number.isFinite(Number(transit.ingress_ms))
        || !Number.isFinite(Number(transit.egress_ms))
        || !(Number(transit.egress_ms) > Number(transit.ingress_ms))) {
      return fail("no crossing window");
    }
    const ingress = Number(transit.ingress_ms);
    const egress = Number(transit.egress_ms);
    const hs = (Array.isArray(hours) ? hours : [])
      .filter((h) => h && Number.isFinite(Number(h.time_ms)))
      .map((h) => ({ ...h, time_ms: Number(h.time_ms) }))
      .sort((a, b) => a.time_ms - b.time_ms);

    if (!transit.dark_ok) return fail("not dark");
    if (!transit.alt_ok) return fail("host below 30°");
    if (!hs.length) return fail("beyond the forecast");

    // The whole crossing must have a forecast hour behind it.  Hours are
    // bins [time_ms, time_ms + 1 h).
    if (ingress < hs[0].time_ms || egress > hs[hs.length - 1].time_ms + HOUR_MS) {
      return fail("beyond the forecast");
    }

    const crossing = hs.filter((h) => h.time_ms < egress && h.time_ms + HOUR_MS > ingress);
    if (!crossing.length) return fail("beyond the forecast");
    for (const h of crossing) {
      const bad = hourBad(h, maxCloud, maxLayer);
      if (bad) return fail(`${bad.kind} ${Math.round(bad.value)}% at ${hourLabel(bad.at)}`);
    }

    // Baseline either side: report it, never let it veto.
    const notes = [];
    const before = hs.filter((h) => h.time_ms < ingress && h.time_ms + HOUR_MS > ingress - baselineMs);
    const after = hs.filter((h) => h.time_ms >= egress && h.time_ms < egress + baselineMs);
    for (const h of before.concat(after)) {
      const t = noteText(h, maxCloud, maxLayer);
      if (t) notes.push(t);
    }
    return {
      recommended: true,
      reason: "clear through the crossing",
      note: notes.length ? `baseline: ${notes.join(", ")}` : "",
    };
  }

  const api = {
    recommendTransit, predictTransits, transitNoisePct, transitSignificance, transitExpectation, subNoisePct,
    angularSeparationDeg, jdToMs, msToJd, hourLabel, bjdMinusUtcDays, bjdToMs,
  };
  return api;
})();

if (typeof window !== "undefined") window.TransitPlanner = TransitPlanner;
const recommendTransit = TransitPlanner.recommendTransit;

if (typeof module !== "undefined") module.exports = { recommendTransit, TransitPlanner };
