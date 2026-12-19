// Science Lab mathematics (BRIEF 2026-12-09, phase B).
//
// Plain functions, no DOM, no network: app.js renders them and
// experiments/science/test_science_lab.js checks them in node.
//
// Every formula here is the one the Lab prints on screen. The job of this
// module is to make the arithmetic reproducible outside the browser; the
// wording and the comparison with the app's own number live in app.js.
const ScienceLab = (function () {
  "use strict";

  const R_SUN_KM = 696000;              // IAU nominal solar radius, km
  const R_JUP_KM = 71492;               // equatorial Jupiter radius, km
  const R_EARTH_KM = 6371;              // mean Earth radius, km
  const EARTH_MU_KM3_S2 = 398600.4418;  // Earth's standard gravitational parameter
  const EARTH_RADIUS_KM = 6371;         // mean Earth radius for the orbit formula
  const ARCSEC_PER_RAD = 206264.80624709636;

  const finite = (v) => v !== null && v !== undefined && v !== ""
    && Number.isFinite(Number(v));

  // ── brightness ─────────────────────────────────────────────────────
  /** m = ZP - 2.5 log10(F / t); F is counts, t seconds. */
  function magnitudeFromFlux(flux, exposureS, zeroPoint) {
    const f = Number(flux), t = Number(exposureS), zp = Number(zeroPoint);
    if (!(f > 0) || !(t > 0) || !Number.isFinite(zp)) return null;
    return zp - 2.5 * Math.log10(f / t);
  }

  /** The inverse, so an editable "counts" box starts from the measured magnitude. */
  function fluxFromMagnitude(mag, exposureS, zeroPoint) {
    const m = Number(mag), t = Number(exposureS), zp = Number(zeroPoint);
    if (!Number.isFinite(m) || !(t > 0) || !Number.isFinite(zp)) return null;
    return t * Math.pow(10, -0.4 * (m - zp));
  }

  // ── noise ──────────────────────────────────────────────────────────
  /**
   * CCD/CMOS noise budget in electrons.
   *   S = star counts x gain
   *   B = sky counts per pixel x gain
   *   noise = sqrt(S + n(B + RN^2))
   *   SNR = S / noise
   *   predicted magnitude scatter = 1.0857 / SNR
   * The 1.0857 is 2.5 / ln(10): a fractional flux error becomes a magnitude error.
   */
  function noiseBudget(o) {
    const x = o || {};
    const starCounts = Math.max(0, Number(x.starCounts) || 0);
    const skyPerPixel = Math.max(0, Number(x.skyPerPixel) || 0);
    const aperturePixels = Math.max(1, Number(x.aperturePixels) || 1);
    const readNoise = Math.max(0, Number(x.readNoise) || 0);
    const gain = Math.max(1e-9, Number(x.gain) || 1);
    const signal = starCounts * gain;
    const sky = skyPerPixel * gain;
    const shotStar = signal;
    const shotSky = aperturePixels * sky;
    const read = aperturePixels * readNoise * readNoise;
    const variance = shotStar + shotSky + read;
    const noise = Math.sqrt(variance);
    const snr = noise > 0 ? signal / noise : 0;
    return {
      signalElectrons: signal,
      skyElectronsPerPixel: sky,
      shotStar,
      shotSky,
      read,
      variance,
      noise,
      snr,
      scatterMag: snr > 0 ? 1.0857 / snr : null,
      noiseStar: Math.sqrt(shotStar),
      noiseSky: Math.sqrt(shotSky),
      noiseRead: Math.sqrt(read),
    };
  }

  // ── planet size ────────────────────────────────────────────────────
  /**
   * depth = (Rp / Rs)^2, so Rp = Rs sqrt(depth).
   * Rs is in solar radii; the answer is returned in solar, Jupiter and Earth radii.
   * The constants are the classic 696000 / 71492 / 6371 km values, which is why
   * 0.1 R_sun comes out at 0.97 R_Jup and 10.9 R_Earth.
   */
  function planetRadiusFromDepth(depthPct, starRadiusSun) {
    const depth = Number(depthPct), rs = Number(starRadiusSun);
    if (!(depth >= 0) || !(rs > 0)) return null;
    const ratio = Math.sqrt(depth / 100);
    const radiusSun = ratio * rs;
    return {
      depthPct: depth,
      starRadiusSun: rs,
      radiusRatio: ratio,
      radiusSun,
      radiusJup: radiusSun * R_SUN_KM / R_JUP_KM,
      radiusEarth: radiusSun * R_SUN_KM / R_EARTH_KM,
    };
  }

  /** Rp = (Rp/Rs) x Rs, for the catalogue's radius ratio. */
  function planetRadiusFromRatio(radiusRatio, starRadiusSun) {
    const ratio = Number(radiusRatio), rs = Number(starRadiusSun);
    if (!(ratio >= 0) || !(rs > 0)) return null;
    const radiusSun = ratio * rs;
    return {
      radiusRatio: ratio,
      starRadiusSun: rs,
      radiusSun,
      radiusJup: radiusSun * R_SUN_KM / R_JUP_KM,
      radiusEarth: radiusSun * R_SUN_KM / R_EARTH_KM,
    };
  }

  // ── image scale and field of view ──────────────────────────────────
  /** arcsec per pixel = 206.2648 x pixel size (µm) / focal length (mm). */
  function imageScale(pixelSizeUm, focalLengthMm) {
    const px = Number(pixelSizeUm), fl = Number(focalLengthMm);
    if (!(px > 0) || !(fl > 0)) return null;
    return ARCSEC_PER_RAD * px / (fl * 1000);
  }

  /** Field size from the scale and the sensor's pixel dimensions. */
  function fieldOfView(scaleArcsecPerPx, widthPx, heightPx) {
    const s = Number(scaleArcsecPerPx), w = Number(widthPx), h = Number(heightPx);
    if (!(s > 0) || !(w > 0) || !(h > 0)) return null;
    return {
      widthDeg: s * w / 3600,
      heightDeg: s * h / 3600,
      widthArcmin: s * w / 60,
      heightArcmin: s * h / 60,
      widthArcsec: s * w,
      heightArcsec: s * h,
    };
  }

  // ── satellite height ───────────────────────────────────────────────
  /** Angular separation of two RA/Dec points, in degrees (haversine). */
  function angularSeparationDeg(ra1, dec1, ra2, dec2) {
    const rad = Math.PI / 180;
    const a1 = Number(ra1) * rad, d1 = Number(dec1) * rad;
    const a2 = Number(ra2) * rad, d2 = Number(dec2) * rad;
    if (![a1, d1, a2, d2].every(Number.isFinite)) return null;
    const h = Math.sin((d2 - d1) / 2) ** 2
      + Math.cos(d1) * Math.cos(d2) * Math.sin((a2 - a1) / 2) ** 2;
    return 2 * Math.asin(Math.min(1, Math.sqrt(h))) / rad;
  }

  /** Angular speed of a trail from its two track ends and its duration. */
  function trackRateDegPerSec(track, seconds) {
    if (!Array.isArray(track) || track.length < 2 || !(Number(seconds) > 0)) return null;
    const a = track[0], b = track[track.length - 1];
    const sep = angularSeparationDeg(a[0], a[1], b[0], b[1]);
    return sep === null ? null : sep / Number(seconds);
  }

  /**
   * Circular-orbit height from an angular speed, for an overhead pass:
   *   omega = v / (R + h) and v^2 = mu / (R + h)
   *   => (R + h)^3 = mu / omega^2
   * This is an approximation: a real pass is usually not overhead, and the
   * observer's rotation and the satellite's inclination are ignored.
   */
  function satelliteHeight(rateDegPerSec, opts) {
    const o = opts || {};
    const mu = Number(o.mu) > 0 ? Number(o.mu) : EARTH_MU_KM3_S2;
    const radius = Number(o.earthRadiusKm) > 0 ? Number(o.earthRadiusKm) : EARTH_RADIUS_KM;
    const rate = Number(rateDegPerSec);
    if (!(rate > 0)) return null;
    const omega = rate * Math.PI / 180;
    const orbitRadius = Math.cbrt(mu / (omega * omega));
    const height = orbitRadius - radius;
    const periodS = 2 * Math.PI * Math.sqrt((orbitRadius ** 3) / mu);
    return {
      rateDegPerSec: rate,
      radiusKm: orbitRadius,
      heightKm: height,
      periodMin: periodS / 60,
      periodHours: periodS / 3600,
    };
  }

  // ── sky darkness ───────────────────────────────────────────────────
  /** The same nine steps the cards use, from measured sky brightness. */
  function bortleClass(magPerArcsec2) {
    if (!finite(magPerArcsec2)) return null;
    const v = Number(magPerArcsec2);
    if (v >= 21.7) return 1;
    if (v >= 21.5) return 2;
    if (v >= 21.3) return 3;
    if (v >= 20.4) return 4;
    if (v >= 19.1) return 5;
    if (v >= 18.5) return 6;
    if (v >= 18.0) return 7;
    if (v >= 17.5) return 8;
    return 9;
  }

  /** Plain words for a Bortle class: what it means, and the naked-eye limit. */
  function bortleMeaning(cls) {
    const c = Number(cls);
    if (!(c >= 1 && c <= 9)) return null;
    const table = {
      1: ["Excellent dark sky", "the Milky Way casts shadows; faint nebulae and galaxy detail are easy"],
      2: ["Truly dark site", "faint galaxies and nebulae are within reach"],
      3: ["Rural dark sky", "the Milky Way is bright; most deep-sky targets are visible"],
      4: ["Rural / suburban transition", "faint targets need longer integration but are still reachable"],
      5: ["Suburban sky", "only brighter nebulae and galaxies show; faint targets need much more time"],
      6: ["Bright suburban sky", "faint targets are washed out; stay with brighter objects"],
      7: ["Suburban / urban transition", "only the brightest deep-sky objects survive"],
      8: ["City sky", "only clusters, planets and the Moon are easy"],
      9: ["Inner-city sky", "the faintest targets are out of reach"],
    };
    const [label, faint] = table[Math.round(c)];
    const nakedEye = Math.round((8.0 - 0.45 * (c - 1)) * 10) / 10;
    return { cls: Math.round(c), label, faint, nakedEye };
  }

  // ── how long to reach a goal ───────────────────────────────────────
  /**
   * Point-source / one-pixel model, all in counts per second:
   *   s = 10^(-0.4 (m - ZP))        target signal
   *   b = 10^(-0.4 (mu_sky - ZP))   sky per pixel
   *   SNR(t) = s sqrt(t) / sqrt(s + b)
   *   t = (goal / SNR(1 s))^2
   * The target brightness is a surface brightness in mag/arcsec² for an
   * extended object, or a normal magnitude for a point source.
   */
  function hoursToGoal(o) {
    const x = o || {};
    const m = Number(x.targetMag), sky = Number(x.skyMag), zp = Number(x.zeroPoint);
    const goal = Number(x.goalSnr);
    const currentHours = Math.max(0, Number(x.currentHours) || 0);
    const pixels = Math.max(1e-9, Number(x.aperturePixels) || 1);
    if (!Number.isFinite(m) || !Number.isFinite(sky) || !Number.isFinite(zp) || !(goal > 0)) return null;
    const s = Math.pow(10, -0.4 * (m - zp));
    const b = Math.pow(10, -0.4 * (sky - zp));
    const snrPerSec = Math.sqrt(pixels) * s / Math.sqrt(s + b);
    if (!(snrPerSec > 0)) return null;
    const totalHours = Math.pow(goal / snrPerSec, 2) / 3600;
    const currentSnr = snrPerSec * Math.sqrt(currentHours * 3600);
    return {
      signalPerSec: s,
      skyPerSec: b,
      snrPerSec,
      totalHours,
      currentHours,
      currentSnr,
      remainingHours: Math.max(0, totalHours - currentHours),
    };
  }

  /** The app's own scaling: SNR grows as sqrt(time). */
  function hoursFromCurrentSnr(currentHours, currentSnr, goalSnr) {
    const h = Number(currentHours), s = Number(currentSnr), g = Number(goalSnr);
    if (!(h > 0) || !(s > 0) || !(g > 0)) return null;
    return Math.max(0, h * Math.pow(g / s, 2) - h);
  }

  // ── Lomb-Scargle periodogram ───────────────────────────────────────
  /** [t, y] / [t, y, err] arrays or {t|mjd, y|mag, err} objects -> clean triples. */
  function cleanPoints(points) {
    const out = [];
    for (const p of points || []) {
      let t, y, e;
      if (Array.isArray(p)) { [t, y, e] = p; } else if (p && typeof p === "object") {
        t = p.t ?? p.mjd ?? p.time ?? p.x;
        y = p.y ?? p.mag ?? p.value;
        e = p.err ?? p.error ?? p.e;
      }
      if (finite(t) && finite(y)) out.push([Number(t), Number(y), finite(e) ? Number(e) : null]);
    }
    out.sort((a, b) => a[0] - b[0]);
    return out;
  }

  /**
   * Classic Lomb-Scargle on unevenly spaced data, frequency-uniform grid with a
   * local refinement around the best peak. Returns the period in the same time
   * unit as the input (days when the points are MJD) and a coarse curve for a chart.
   */
  function lombScargle(points, opts) {
    const o = opts || {};
    const pts = cleanPoints(points);
    if (pts.length < 4) return { period: null, power: null, curve: [], n: pts.length };
    const t0 = pts[0][0];
    const t = pts.map((p) => p[0] - t0);
    const y = pts.map((p) => p[1]);
    const span = t[t.length - 1] - t[0];
    const baseSpan = span > 0 ? span : 1;
    const minPeriod = Number(o.minPeriod) > 0 ? Number(o.minPeriod) : Math.max(0.02, baseSpan / 500);
    const maxPeriod = Number(o.maxPeriod) > 0 ? Number(o.maxPeriod) : Math.max(minPeriod * 2, baseSpan / 2);
    const fMin = 1 / maxPeriod;
    const fMax = 1 / minPeriod;
    if (!(fMin > 0) || !(fMax > fMin)) return { period: null, power: null, curve: [], n: pts.length };
    const mean = y.reduce((a, b) => a + b, 0) / y.length;
    const yc = y.map((v) => v - mean);
    const varSum = yc.reduce((a, b) => a + b * b, 0);
    if (!(varSum > 0)) return { period: null, power: null, curve: [], n: pts.length };

    function powerAt(f) {
      const w = 2 * Math.PI * f;
      let sumSin2 = 0, sumCos2 = 0;
      for (let i = 0; i < t.length; i++) {
        sumSin2 += Math.sin(2 * w * t[i]);
        sumCos2 += Math.cos(2 * w * t[i]);
      }
      const tau = Math.atan2(sumSin2, sumCos2) / (2 * w);
      let c2 = 0, s2 = 0, ycSum = 0, ysSum = 0;
      for (let i = 0; i < t.length; i++) {
        const a = w * (t[i] - tau);
        const c = Math.cos(a), s = Math.sin(a);
        c2 += c * c; s2 += s * s;
        ycSum += yc[i] * c; ysSum += yc[i] * s;
      }
      let p = 0;
      if (c2 > 0) p += (ycSum * ycSum) / c2;
      if (s2 > 0) p += (ysSum * ysSum) / s2;
      return 0.5 * p / varSum;
    }

    const nfreq = Math.max(200, Math.min(20000, Number(o.nfreq) || 3000));
    const step = (fMax - fMin) / nfreq;
    const curve = [];
    let bestF = fMin, bestPower = -Infinity;
    for (let i = 0; i <= nfreq; i++) {
      const f = fMin + step * i;
      const p = powerAt(f);
      curve.push({ frequency: f, period: 1 / f, power: p });
      if (p > bestPower) { bestPower = p; bestF = f; }
    }
    // Refine between the two neighbouring grid points: one coarse step can be
    // ~1 % of the period, and the brief asks for 1 % on a synthetic sinusoid.
    const lo = Math.max(fMin, bestF - step);
    const hi = Math.min(fMax, bestF + step);
    const refine = Math.max(400, Math.min(8000, Number(o.refine) || 2200));
    for (let i = 0; i <= refine; i++) {
      const f = lo + (hi - lo) * i / refine;
      const p = powerAt(f);
      if (p > bestPower) { bestPower = p; bestF = f; }
    }
    return {
      period: 1 / bestF,
      frequency: bestF,
      power: bestPower,
      curve,
      n: pts.length,
      baseline: span,
      minPeriod,
      maxPeriod,
    };
  }

  /** Fold a light curve at a period; returns phase 0..1 and relative brightness %. */
  function foldLightCurve(points, period, opts) {
    const o = opts || {};
    const pts = cleanPoints(points);
    const per = Number(period);
    if (!(per > 0) || !pts.length) return [];
    const t0 = Number.isFinite(Number(o.t0)) ? Number(o.t0) : pts[0][0];
    const mags = pts.map((p) => p[1]).sort((a, b) => a - b);
    const base = finite(o.baseMag) ? Number(o.baseMag) : mags[Math.floor((mags.length - 1) / 2)];
    return pts.map((p) => {
      let phase = ((p[0] - t0) / per) % 1;
      if (phase < 0) phase += 1;
      return {
        phase,
        mag: p[1],
        err: p[2],
        relPct: (Math.pow(10, -0.4 * (p[1] - base)) - 1) * 100,
      };
    }).sort((a, b) => a.phase - b.phase);
  }

  // ── small comparisons and CSV ──────────────────────────────────────
  /** A difference and a plain verdict; formatting stays in the caller. */
  function compare(yours, app, tolerance, unit, opts) {
    const o = opts || {};
    const a = Number(yours), b = Number(app), tol = Number(tolerance);
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      return { diff: null, ok: false, text: "no app number to compare with" };
    }
    const diff = a - b;
    const ok = Math.abs(diff) <= tol;
    const digits = Number.isFinite(Number(o.digits)) ? Number(o.digits) : 2;
    const fmt = (v) => {
      if (Math.abs(v) >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: digits });
      return v.toFixed(digits);
    };
    const u = unit ? ` ${unit}` : "";
    return {
      diff,
      ok,
      text: ok ? `matches within ${fmt(tol)}${u}` : `differs by ${fmt(Math.abs(diff))}${u}`,
    };
  }

  /** RFC-4180-ish CSV: quote anything that could break a cell. */
  function toCSV(headers, rows) {
    const esc = (v) => {
      const s = v === null || v === undefined ? "" : String(v);
      return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const lines = [];
    if (headers && headers.length) lines.push(headers.map(esc).join(","));
    for (const row of rows || []) lines.push((row || []).map(esc).join(","));
    return lines.join("\r\n") + (lines.length ? "\r\n" : "");
  }

  return {
    R_SUN_KM, R_JUP_KM, R_EARTH_KM, EARTH_MU_KM3_S2, EARTH_RADIUS_KM, ARCSEC_PER_RAD,
    magnitudeFromFlux, fluxFromMagnitude,
    noiseBudget,
    planetRadiusFromDepth, planetRadiusFromRatio,
    imageScale, fieldOfView,
    angularSeparationDeg, trackRateDegPerSec, satelliteHeight,
    bortleClass, bortleMeaning,
    hoursToGoal, hoursFromCurrentSnr,
    lombScargle, foldLightCurve,
    compare, toCSV,
  };
})();

if (typeof window !== "undefined") window.ScienceLab = ScienceLab;
if (typeof module !== "undefined") module.exports = ScienceLab;
