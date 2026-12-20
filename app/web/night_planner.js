// Plan the night (owner 2026-12-08: "build a plan using your saved obstruction
// profile and other things that come in and out ... recommend which targets
// should get which filters based on data").
//
// PURE: no DOM, no network, no storage, no site.  The observer's position lives
// only in the caller's altAz closure.  The app in app.js supplies the closures;
// node tests and Claude's check supply synthetic ones.
//
// NightPlanner.planNight(input) -> { blocks, skipped, notes }
// NightPlanner.windowLayers(rows) -> { wall[360], ceiling[360] }
// NightPlanner.timeline(input)   -> the per-step grid the app draws
//
// The input shape is the one in the brief.  Optional extras are additive and
// ignored when absent: target.snr (measured subject SNR), target.snrHours,
// input.goalSnr (default 24).  They carry data/integration_needs.json from the
// app into the value function without the module ever reading a file.
const NightPlanner = (function () {
  "use strict";

  const STEP_DEFAULT = 15;
  const MIN_BLOCK_DEFAULT = 60;
  const SWITCH_DEFAULT = 5;
  const ALT_MIN_DEFAULT = 30;
  const ALT_MAX_DEFAULT = 80;
  const ALT_PREFER_DEFAULT = 30;
  const SUN_MAX_DEFAULT = -18;
  const CLOUD_MAX_DEFAULT = 30;
  const GOAL_SNR_DEFAULT = 24;
  // Owner 2026-12-18: "50 degrees didn't work for my obstruction plan because 50 degrees bisects the roof [of] the
  // house" / "Maybe we try to pick targets far away from the obstruction limits." A target on the drawn line counted as
  // clear; now it must keep clearDeg of sky between it and every wall, ceiling and block edge (sideways too). 0 = the
  // old on-the-line test; the app passes the owner's choice.
  const CLEAR_DEFAULT = 0;
  // Owner 2026-12-19: "we shouldn't plan anywhere near one full frame rotation plus a buffer near the obstruction border
  // for the robotic auto plan for the full night." On an alt-az mount the frame turns about where the telescope points,
  // sweeping a circle of its half-diagonal; with opts.frameDeg [w, h] that circle plus TURN_BUFFER_DEG is the least
  // clearance kept, whatever was chosen. And a step is judged at its middle while the sky moves at most SKY_DEG_MIN
  // cos(dec) degrees a minute, so the clearance asked there grows by that over half a step: it then holds at EVERY
  // minute of the step (measured: experiments/night_planner/turn_clear.js).
  const TURN_BUFFER_DEG = 1, SKY_DEG_MIN = 360 / 1436.07;
  const turnFloor = (frameDeg) => (Array.isArray(frameDeg) && frameDeg.length === 2
    ? Math.hypot(Number(frameDeg[0]) || 0, Number(frameDeg[1]) || 0) / 2 + TURN_BUFFER_DEG : 0);

  /** Why (alt, az) is too close to a drawn obstruction, or "" when it keeps m degrees of sky clear all round.
   *  Small-angle distance from the target to the blocked part of each column az' within reach: the wall blocks
   *  alt' <= h(az'), the ceiling alt' >= c(az'); dx = (az' - az) cos(alt). A column with no wall (h <= 0) or no
   *  ceiling (c >= 90) blocks nothing; the plain horizon is altMin's job. */
  function clearWhy(alt, az, horizonAt, ceilingAt, m) {
    if (!(m > 0) || !Number.isFinite(alt) || !Number.isFinite(az)) return "";
    const ca = Math.max(0.2, Math.cos(alt * Math.PI / 180));
    const reach = Math.min(180, Math.ceil(m / ca));
    let wall = false, ceil = false;
    for (let d = -reach; d <= reach; d++) {
      const dx = Math.abs(d) * ca;
      if (dx >= m) continue;
      const z = ((az + d) % 360 + 360) % 360;
      // a side already found is not asked again (2026-12-19: a complex profile made the plan pause; same verdicts)
      if (!wall) {
        let h = 0;
        try { h = Number(horizonAt(z)); } catch (e) { h = 0; }
        if (Number.isFinite(h) && h > 0 && Math.hypot(dx, Math.max(0, alt - h)) < m) wall = true;
      }
      if (!ceil && ceilingAt) {
        let c = 90;
        try { c = Number(ceilingAt(z)); } catch (e) { c = 90; }
        if (Number.isFinite(c) && c < 90 && Math.hypot(dx, Math.max(0, c - alt)) < m) ceil = true;
      }
      if (wall && (ceil || !ceilingAt)) break;
    }
    return wall ? "too close to the wall" : ceil ? "too close to the ceiling" : "";
  }

  // Value-function constants.  They are deliberately few and explicit so the
  // report can state them and a change is visible in one place.
  const SHORT_SCALE_H = 2;      // saturation scale of the filter shortfall
  const SNR_WEIGHT = 0.65;      // measured SNR shortfall vs. filter mix shortfall
  const QUALITY_WEIGHT = 0.4;   // Tonight's-Best-like quality term
  const NEED_WEIGHT = 0.6;      // shortfall term (sums to 1 with quality)
  // Owner 2026-12-11: "make the app basically ... calculate what needs more integration the most and which ones
  // are not worth it to keep adding to."  A MEASURED target is ranked by what one more hour buys: SNR grows with
  // the square root of the time, so an hour lifts the measured SNR to snr * sqrt((h+1)/h); its value is that gain
  // as a share of the goal.  The catalogue size/brightness term only speaks for targets never measured.
  const MEASURED_NEED_WEIGHT = 0.9;
  const NOT_WORTH_GAIN = 0.02;  // an hour adds < 2 % of the SNR goal ...
  const NOT_WORTH_SHORT_H = 0.25; // ... and no filter is 15+ min below its share of the hours shot -> not worth adding
  const MIN_USEFUL_MIN = 15;    // never schedule a block shorter than this (a 1-minute tail block is noise) // ... and neither filter is more than 15 min short of its mix -> not worth adding
  const URGENCY_GAIN = 1.0;     // window-end urgency bonus
  const URGENCY_SCALE_H = 1.5;  // how quickly urgency decays with the window left
  const MOON_BRIGHT = 0.5;      // illum at which LP takes over an IRCUT advice
  const MOON_IRCUT_BONUS = 1.15; // dark sky: broadband time is worth more
  const MOON_LP_BONUS = 0.95;

  const RAD = Math.PI / 180;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const num = (v, d) => {
    if (v === null || v === undefined || v === "") return d;
    const n = Number(v);
    return Number.isFinite(n) ? n : d;
  };
  const cmpId = (a, b) => String(a && a.id || "").localeCompare(String(b && b.id || ""));

  let _fa = null;
  function filterAdvice() {
    if (_fa) return _fa;
    if (typeof window !== "undefined" && window.FilterAdvice) _fa = window.FilterAdvice;
    else if (typeof require === "function") {
      try { _fa = require("./filter_advice.js"); } catch (e) { _fa = null; }
    }
    return _fa;
  }

  /** {IRCUT:{hours},LP:{hours}} from either the brief's shape or the app's
   *  filter_inventory shape ({filters:{IRCUT:{hours}}}). */
  function capturedHours(captured) {
    const src = captured && captured.filters ? captured.filters : (captured || {});
    const out = { IRCUT: { hours: 0 }, LP: { hours: 0 } };
    for (const f of ["IRCUT", "LP"]) {
      const v = src[f];
      const h = v && typeof v === "object" ? Number(v.hours) : Number(v);
      out[f].hours = Number.isFinite(h) && h > 0 ? h : 0;
    }
    return out;
  }

  function adviceFor(t) {
    const FA = filterAdvice();
    if (!FA || typeof FA.adviseFilter !== "function") {
      return { filter: "IRCUT", mix: { IRCUT: 0.5, LP: 0.5 }, short: { IRCUT: 0, LP: 0 },
               hours: { IRCUT: 0, LP: 0 }, kind: "broadband", label: "broadband target" };
    }
    const a = FA.adviseFilter(t.type, capturedHours(t.captured), { preset: t.preset });
    if (!a || !a.filter) {
      return { filter: "IRCUT", mix: { IRCUT: 0.5, LP: 0.5 }, short: { IRCUT: 0, LP: 0 },
               hours: capturedHours(t.captured), kind: "broadband", label: "broadband target" };
    }
    return a;
  }

  /** Filter for one block, including the moon rule. */
  function filterAt(t, moonAt, sunAlt) {
    const adv = t._advice;
    let filter = adv.filter || "IRCUT";
    const m = moonAt || { alt: -90, illum: 0 };
    const moonUp = Number(m.alt) > 0;
    const bright = moonUp && Number(m.illum) >= MOON_BRIGHT;
    if (bright && filter === "IRCUT" && adv.mix && Number(adv.mix.LP) > 0) filter = "LP";
    const short = Math.max(0, num(adv.short && adv.short[filter], 0));
    return { filter, short, moonUp, bright, adv };
  }

  function qualityOf(t) {
    // Tonight's Best ranks by apparent size and brightness; without a telescope
    // in the input, the neutral optimum is a ~40' target (fits a small frame
    // with context) and a bright magnitude.
    const size = num(t.sizeArcmin, 0);
    let sizeQ = 0.5;
    if (size > 0) {
      const x = Math.log(size / 40);
      sizeQ = Math.exp(-(x * x) / (2 * 1.1 * 1.1));
    }
    const mag = num(t.mag, NaN);
    const magQ = Number.isFinite(mag) ? clamp((12 - mag) / 8, 0, 1) : 0.5;
    return 0.6 * sizeQ + 0.4 * magQ;
  }

  function airmassFactor(alt, opts) {
    // Below altPrefer the target is still usable (the brief: obstructions are
    // worse than 18 deg) but each hour is worth less: linear from 1 at
    // altPrefer down to 0.75 at altMin.
    const lo = num(opts.altMin, ALT_MIN_DEFAULT);
    const pref = Math.max(lo, num(opts.altPrefer, ALT_PREFER_DEFAULT));
    if (!(pref > lo) || alt >= pref) return 1;
    return 0.75 + 0.25 * clamp((alt - lo) / (pref - lo), 0, 1);
  }

  /** Owner 2026-12-11: "NGC584 is pretty small so after some point adding integration for it is not as worth it as
   *  some other big targets that really get good detail."  Under ~100 px across (6' at the Seestar's 3.74"/px, the
   *  scope-fit line measured 2026-11-28) more time buys signal but not resolution, so a small target's SNR goal is
   *  cut in proportion to its span, down to DETAIL_FLOOR.  Returns {factor, px} (factor 1 when the size is unknown). */
  const SCOPE_ARCSEC_PX = 3.74;
  const DETAIL_FULL_PX = 100;
  const DETAIL_FLOOR = 0.5;     // not yet anchored to owner-judged images
  function detailOf(t) {
    const size = num(t.sizeArcmin, 0);
    if (!(size > 0)) return { factor: 1, px: null };
    const px = size * 60 / SCOPE_ARCSEC_PX;
    return { factor: clamp(px / DETAIL_FULL_PX, DETAIL_FLOOR, 1), px };
  }

  /** What one more hour buys a measured target: {gain: share of the full SNR goal, perHour: SNR added,
   *  toGoal: hours to the target's own goal, goal: that goal (smaller for small targets), detail}. */
  function snrGain(t, goalSnr) {
    const snr = Number(t.snr);
    if (!(Number.isFinite(snr) && snr > 0)) return null;
    const goalFull = Number.isFinite(goalSnr) && goalSnr > 0 ? goalSnr : GOAL_SNR_DEFAULT;
    const detail = detailOf(t);
    const goal = goalFull * detail.factor;
    const h0 = Number(t.snrHours);
    const gap = Math.max(0, goal - snr);
    const after = Number.isFinite(h0) && h0 > 0 ? snr * Math.sqrt((h0 + 1) / h0) : goal;
    const perHour = Math.max(0, after - snr);
    const toGoal = gap <= 0 ? 0 : (Number.isFinite(h0) && h0 > 0 ? h0 * ((goal / snr) ** 2 - 1) : null);
    return { gain: Math.min(gap, perHour) / goalFull, perHour, toGoal, gap, goal, detail };
  }

  /** Hours this target still needs tonight: to its SNR goal when measured, else its largest filter shortfall. */
  function needCapHours(t, goalSnr) {
    const g = snrGain(t, goalSnr);
    if (g && g.toGoal != null) return g.toGoal;
    const shorts = Object.values((t._advice && t._advice.short) || {}).map((v) => num(v, 0));
    const m = shorts.length ? Math.max.apply(null, shorts) : 0;
    return m > 0 ? m : null;
  }

  /** Value of one hour on this target at this time (the report lists the maths). */
  function valueAt(t, alt, moonAt, opts, goalSnr) {
    const f = filterAt(t, moonAt);
    const shortNeed = 1 - Math.exp(-f.short / SHORT_SCALE_H);
    let need = shortNeed;
    const g = snrGain(t, goalSnr);
    // Measured: the SNR one hour buys leads; a filter short of its mix (star colour, an H-alpha layer) is a floor at
    // half weight, because luminance SNR cannot see what a missing filter adds.
    if (g) need = Math.max(g.gain, 0.5 * shortNeed);
    const w = g ? MEASURED_NEED_WEIGHT : NEED_WEIGHT;
    let v = w * need + (1 - w) * qualityOf(t);
    if (f.filter === "IRCUT") v *= f.moonUp && f.bright ? 0.9 : MOON_IRCUT_BONUS;
    else v *= f.moonUp && f.bright ? MOON_IRCUT_BONUS : MOON_LP_BONUS;
    return v * airmassFactor(alt, opts);
  }

  function normaliseInput(input) {
    if (!input || !(input.start instanceof Date) || !(input.end instanceof Date)) return null;
    const startMs = input.start.getTime(), endMs = input.end.getTime();
    if (!(Number.isFinite(startMs) && Number.isFinite(endMs) && endMs > startMs)) return null;
    const o = input.opts || {};
    const opts = {
      stepMin: Math.max(1, num(o.stepMin, STEP_DEFAULT)),
      altMin: num(o.altMin, ALT_MIN_DEFAULT),
      altMax: num(o.altMax, ALT_MAX_DEFAULT),
      sunMax: num(o.sunMax, SUN_MAX_DEFAULT),
      minBlockMin: Math.max(0, num(o.minBlockMin, MIN_BLOCK_DEFAULT)),
      switchMin: Math.max(0, num(o.switchMin, SWITCH_DEFAULT)),
      cloudMax: num(o.cloudMax, CLOUD_MAX_DEFAULT),
      altPrefer: num(o.altPrefer, ALT_PREFER_DEFAULT),
      clearDeg: Math.max(0, num(o.clearDeg, CLEAR_DEFAULT), turnFloor(o.frameDeg)),
    };
    opts.altPrefer = Math.max(opts.altMin, opts.altPrefer);
    const stepMs = opts.stepMin * 60e3;
    const step = { start: [], end: [], time: [], sunAlt: [], moon: [], cloud: [] };
    for (let t = startMs; t < endMs; t += stepMs) {
      const e = Math.min(endMs, t + stepMs);
      step.start.push(t);
      step.end.push(e);
      step.time.push(new Date(t + (e - t) / 2));
    }
    const n = step.start.length;
    const call = (fn, d, fallback) => {
      try {
        const v = fn(d);
        return v === undefined ? fallback : v;
      } catch (e) { return fallback; }
    };
    for (let i = 0; i < n; i++) {
      step.sunAlt.push(num(call(input.sunAlt, step.time[i], 0), 0));
      const m = call(input.moon, step.time[i], null);
      step.moon.push(m && typeof m === "object"
        ? { alt: num(m.alt, -90), illum: clamp(num(m.illum, 0), 0, 1), raDeg: num(m.raDeg, 0), decDeg: num(m.decDeg, 0) }
        : { alt: -90, illum: 0, raDeg: 0, decDeg: 0 });
      const c = call(input.cloudAt, step.time[i], null);
      step.cloud.push(c === null || c === undefined || !Number.isFinite(Number(c)) ? null : Number(c));
    }
    const targets = Array.isArray(input.targets) ? input.targets.filter((t) => t && t.id !== undefined) : [];
    for (const t of targets) {
      t._captured = capturedHours(t.captured);
      t._advice = adviceFor(t);
      t._alt = new Array(n);
      t._az = new Array(n);
      t._ok = new Array(n);
      t._runs = [];
      t._planned = false;
      t._skipWhy = undefined;
    }
    return { input, opts, stepMs, startMs, endMs, step, targets, n };
  }

  function buildGrid(input) {
    const cfg = normaliseInput(input);
    if (!cfg) return null;
    const { step, targets, opts } = cfg;
    const n = step.start.length;
    for (const t of targets) {
      const alt = new Array(n), az = new Array(n), ok = new Array(n);
      const clear = opts.clearDeg > 0 ? opts.clearDeg + SKY_DEG_MIN * Math.abs(Math.cos(Number(t.dec) * Math.PI / 180) || 1) * opts.stepMin / 2 : 0;
      for (let i = 0; i < n; i++) {
        let p = null;
        try { p = input.altAz(Number(t.ra), Number(t.dec), step.time[i]); } catch (e) { p = null; }
        const a = p && Number.isFinite(Number(p.alt)) ? Number(p.alt) : -90;
        const z = p && Number.isFinite(Number(p.az)) ? Number(p.az) : 0;
        alt[i] = a; az[i] = z;
        let h = 0, c = 90;
        try { h = Number(input.horizonAt(z)); } catch (e) { h = 0; }
        try { c = input.ceilingAt ? Number(input.ceilingAt(z)) : 90; } catch (e) { c = 90; }
        if (!Number.isFinite(h)) h = 0;
        if (!Number.isFinite(c)) c = 90;
        const dark = step.sunAlt[i] <= opts.sunMax;
        const cloudOk = step.cloud[i] === null || step.cloud[i] <= opts.cloudMax;
        ok[i] = dark && cloudOk && a >= opts.altMin && a <= opts.altMax && a >= h && a <= c
          && (!(clear > 0) || !clearWhy(a, z, input.horizonAt, input.ceilingAt, clear));
      }
      t._alt = alt; t._az = az; t._ok = ok;
      const runs = [];
      for (let i = 0; i < n; i++) {
        if (!ok[i]) continue;
        let j = i;
        while (j + 1 < n && ok[j + 1]) j++;
        runs.push({ i0: i, i1: j, start: step.start[i], end: step.end[j] });
        i = j;
      }
      t._runs = runs;
      t._hours = runs.reduce((s, r) => s + (r.end - r.start) / 3600e3, 0);
      t._firstStart = runs.length ? runs[0].start : null;
      t._lastEnd = runs.length ? runs[runs.length - 1].end : null;
    }
    return cfg;
  }

  function indexAt(cfg, ms) {
    const { startMs, stepMs, step } = cfg;
    let i = Math.floor((ms - startMs) / stepMs);
    if (i < 0) i = 0;
    if (i >= step.start.length) i = step.start.length - 1;
    return i;
  }

  function blockerAt(cfg, t, i) {
    const o = cfg.opts;
    if (!t || i < 0 || i >= cfg.step.start.length) return "";
    if (cfg.step.sunAlt[i] > o.sunMax) return "not dark";
    if (cfg.step.cloud[i] !== null && cfg.step.cloud[i] > o.cloudMax) return "cloudy";
    const alt = t._alt[i], az = t._az[i];
    let h = 0, c = 90;
    try { h = Number(cfg.input.horizonAt(az)); } catch (e) { h = 0; }
    try { c = cfg.input.ceilingAt ? Number(cfg.input.ceilingAt(az)) : 90; } catch (e) { c = 90; }
    if (!Number.isFinite(h)) h = 0;
    if (!Number.isFinite(c)) c = 90;
    if (alt > c) return "above the ceiling";
    if (alt < h) return "behind the wall";
    const near = clearWhy(alt, az, cfg.input.horizonAt, cfg.input.ceilingAt, o.clearDeg);
    if (near) return `${near} (keeps ${o.clearDeg}° clear)`;
    if (alt < o.altMin) return `below ${o.altMin}°`;
    if (alt > o.altMax) return "near the zenith";
    return "";
  }

  function neverUsableWhy(cfg, t) {
    const counts = { dark: 0, cloud: 0, wall: 0, ceiling: 0, near: 0, low: 0, high: 0 };
    for (let i = 0; i < cfg.step.start.length; i++) {
      if (t._ok[i]) continue;
      if (cfg.step.sunAlt[i] > cfg.opts.sunMax) counts.dark++;
      else if (cfg.step.cloud[i] !== null && cfg.step.cloud[i] > cfg.opts.cloudMax) counts.cloud++;
      else {
        const why = blockerAt(cfg, t, i);
        if (why === "above the ceiling") counts.ceiling++;
        else if (why === "behind the wall") counts.wall++;
        else if (why.startsWith("too close")) counts.near++;
        else if (why === "near the zenith") counts.high++;
        else counts.low++;
      }
    }
    let key = "low", label = `below ${cfg.opts.altMin}°`;
    for (const [k, txt] of [["dark", "not dark"], ["cloud", "cloudy"], ["ceiling", "above the ceiling"],
      ["wall", "behind the wall"], ["near", `within ${cfg.opts.clearDeg}° of the obstruction`], ["high", "near the zenith"],
      ["low", `below ${cfg.opts.altMin}°`]]) {
      if (counts[k] > counts[key]) { key = k; label = txt; }
    }
    return `never usable: ${label}`;
  }

  function fmtTime(ms) {
    const d = new Date(ms);
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  }

  function fmtHours(h) {
    return `${(Math.round(h * 100) / 100).toFixed(2)} h`;
  }

  function blockReasons(cfg, t, start, end, filter, extra) {
    const mid = start + (end - start) / 2;
    const mi = indexAt(cfg, mid);
    const m = cfg.step.moon[mi];
    const i0 = indexAt(cfg, start);
    const i1 = indexAt(cfg, Math.max(start, end - 1));
    const r = [];
    const adv = t._advice;
    const short = Math.max(0, num(adv.short && adv.short[filter], 0));
    const cap = t._captured;
    const pct = (f) => Math.round(100 * num(adv.mix && adv.mix[f], 0));
    r.push(`${filter} — ${fmtHours(short)} short of the ${pct("IRCUT")}% IRCUT / ${pct("LP")}% LP mix`);
    r.push(`captured IRCUT ${fmtHours(cap.IRCUT.hours)} · LP ${fmtHours(cap.LP.hours)}`);
    r.push(`usable ${fmtTime(start)}–${fmtTime(end)}`);
    if (i0 > 0) {
      const why = blockerAt(cfg, t, i0 - 1);
      if (why) r.push(`${why} until ${fmtTime(start)}`);
    } else if (!t._ok[0]) {
      r.push(`block starts after the night's first usable step`);
    }
    if (i1 + 1 < cfg.step.start.length) {
      const why = blockerAt(cfg, t, i1 + 1);
      if (why) r.push(`${why} after ${fmtTime(end)}`);
      if (t._alt[i1 + 1] < cfg.opts.altMin && t._alt[i1] >= cfg.opts.altMin
          && !(t._alt[i0] > t._alt[i1])) {
        r.push(`sets at ${fmtTime(end)}`);
      }
    }
    if (t._alt[i0] > t._alt[i1]) r.push(`sets at ${fmtTime(end)}`);
    if (Number.isFinite(Number(t.snr))) {
      const g = snrGain(t, cfg.goalSnr);
      const full = num(cfg.goalSnr, GOAL_SNR_DEFAULT);
      r.push(`measured SNR ${Number(t.snr).toFixed(1)} of goal ${g ? Math.round(g.goal) : full}`
        + (g && g.detail.factor < 1 ? ` (small: ${Math.round(g.detail.px)} px across, so the goal is cut from ${full})` : "")
        + (g ? ` · one more hour adds +${g.perHour.toFixed(1)} (${Math.round(100 * g.gain)} % of the full goal)`
          + (g.toGoal != null ? ` · ${fmtHours(g.toGoal)} to reach it` : "") : ""));
    }
    r.push(`moon ${Math.round(m.illum * 100)} % ${m.alt > 0 ? "up" : "down"}`);
    if (t.pinned) r.push("your pick (shot list)");
    if (extra) r.push(extra);
    return r;
  }

  function makeBlock(cfg, t, start, end) {
    if (!(end > start)) return null;
    const mid = start + (end - start) / 2;
    const f = filterAt(t, cfg.step.moon[indexAt(cfg, mid)]);
    return {
      start: new Date(start),
      end: new Date(end),
      id: t.id,
      filter: f.filter,
      reasons: blockReasons(cfg, t, start, end, f.filter),
      _startMs: start, _endMs: end,
    };
  }

  function freeParts(run, blocked, switchMs) {
    const out = [];
    let cur = run.start;
    for (const b of blocked) {
      if (b.end <= cur) continue;
      if (b.start >= run.end) break;
      if (b.start > cur) out.push({ start: cur, end: Math.min(b.start, run.end) });
      cur = Math.max(cur, b.end);
      if (cur >= run.end) break;
    }
    if (cur < run.end) out.push({ start: cur, end: run.end });
    for (const p of out) {
      for (const b of blocked) {
        if (b.end <= p.start && p.start - b.end < switchMs) p.start = Math.min(p.end, b.end + switchMs);
        if (b.start >= p.end && b.start - p.end < switchMs) p.end = Math.max(p.start, b.start - switchMs);
      }
    }
    return out.filter((p) => p.end > p.start);
  }

  function planPinned(cfg, planned, pinned, blocked) {
    for (const t of pinned) {
      let best = null;
      for (const run of t._runs) {
        for (const p of freeParts(run, blocked, cfg.opts.switchMin * 60e3)) {
          const dur = p.end - p.start;
          if (!best || dur > best.dur || (dur === best.dur && p.start < best.start)) {
            best = { start: p.start, end: p.end, dur };
          }
        }
      }
      if (!best) { t._skipWhy = "pinned but no free usable stretch"; continue; }
      const b = makeBlock(cfg, t, best.start, best.end);
      if (!b) { t._skipWhy = "pinned but no free usable stretch"; continue; }
      planned.push(b);
      blocked.push({ start: best.start, end: best.end, id: t.id });
      t._planned = true;
    }
  }

  function earliestStart(cfg, t, cursor, gapEnd) {
    const n = cfg.step.start.length;
    let i = indexAt(cfg, cursor);
    for (; i < n; i++) {
      if (!t._ok[i]) continue;
      if (cfg.step.end[i] <= cursor) continue;
      const s = Math.max(cursor, cfg.step.start[i]);
      if (s >= gapEnd) return null;
      return s;
    }
    return null;
  }

  function runEnd(cfg, t, start, gapEnd) {
    const n = cfg.step.start.length;
    let i = indexAt(cfg, start);
    let end = start;
    while (i < n) {
      if (!t._ok[i]) break;
      const segEnd = Math.min(cfg.step.end[i], gapEnd);
      if (segEnd > end) end = segEnd;
      if (cfg.step.end[i] >= gapEnd) break;
      i++;
    }
    return end;
  }

  function nextUsableStart(cfg, t, afterMs, gapEnd) {
    const n = cfg.step.start.length;
    let i = indexAt(cfg, afterMs);
    if (t._ok[i] && cfg.step.end[i] > afterMs) return afterMs;
    for (i++; i < n; i++) {
      if (!t._ok[i]) continue;
      const s = Math.max(afterMs, cfg.step.start[i]);
      if (s >= gapEnd) return null;
      return s;
    }
    return null;
  }

  function fillGap(cfg, gap, infos, planned, shortState) {
    const switchMs = cfg.opts.switchMin * 60e3;
    const minMs = cfg.opts.minBlockMin * 60e3;
    const stepMs = cfg.stepMs;
    let cursor = gap.start;
    let guard = 0;
    while (cursor < gap.end - 1 && guard++ < 500) {
      const choices = [];
      for (const t of infos) {
        if (t._planned) continue;
        const es = earliestStart(cfg, t, cursor, gap.end);
        if (es === null) continue;
        let end = runEnd(cfg, t, es, gap.end);
        if (end - es < MIN_USEFUL_MIN * 60e3 - 1) continue;
        const fullEnd = end;
        // Adaptive length (owner 2026-12-11): stop once the target has what it needs -- a measured target at the
        // hours that reach its SNR goal, a never-measured one at its filter shortfall -- never under a legal block.
        const capH = needCapHours(t, cfg.goalSnr);
        if (capH != null) end = Math.min(end, es + Math.max(minMs, Math.ceil(capH * 3600e3 / stepMs) * stepMs));
        const dur = end - es;
        const alt = t._alt[indexAt(cfg, es + dur / 2)];
        const val = valueAt(t, alt, cfg.step.moon[indexAt(cfg, es + dur / 2)], cfg.opts, cfg.goalSnr);
        const leftH = Math.max(0, (t._lastEnd - es) / 3600e3);
        const urgency = 1 + URGENCY_GAIN / (1 + leftH / URGENCY_SCALE_H);
        // Rank by what an hour here is worth, not by block length: a target that needs only an hour must not lose
        // to a long block of a lesser one (a block under the minimum length still counts only its own share).
        choices.push({ t, es, end, fullEnd, dur, score: val * Math.min(1, dur / minMs) * urgency });
      }
      if (!choices.length) break;
      const minEs = Math.min.apply(null, choices.map((c) => c.es));
      const pool = choices.filter((c) => c.es <= minEs + 1);
      const long = pool.filter((c) => c.dur >= minMs - 1);
      if (!long.length && shortState.used) break;
      const pickPool = long.length ? long : pool;
      pickPool.sort((a, b) => (b.score - a.score) || (b.dur - a.dur) || cmpId(a.t, b.t));
      const pick = pickPool[0];
      // Protect a later, narrow window: if another target cannot start yet but
      // its whole remaining window closes before this block would end, stop
      // this block early enough to leave it a switch.  Only when the shortened
      // part is still a legal block.
      let end = pick.end;
      // The need cap only frees time another target can use; otherwise the block keeps its whole run.
      if (pick.fullEnd > end && !infos.some((o) => {
        if (o === pick.t || o._planned) return false;
        const ns = nextUsableStart(cfg, o, end, gap.end);
        return ns !== null && ns < pick.fullEnd
          && Math.min(gap.end, o._lastEnd || gap.end) - Math.max(ns, end + switchMs) >= MIN_USEFUL_MIN * 60e3;
      })) end = pick.fullEnd;
      for (const o of infos) {
        if (o === pick.t || o._planned) continue;
        const ns = nextUsableStart(cfg, o, pick.es, gap.end);
        if (ns === null || ns <= pick.es || ns >= end) continue;
        if (o._lastEnd >= end) continue;
        const cap = ns - switchMs;
        if (cap - pick.es >= minMs - 1) end = Math.min(end, cap);
      }
      if (end - pick.es < minMs - 1) {
        if (shortState.used) break;
        shortState.used = true;
      }
      const b = makeBlock(cfg, pick.t, pick.es, end);
      if (!b) break;
      planned.push(b);
      pick.t._planned = true;
      cursor = end + (switchMs > 0 ? switchMs : stepMs);
      if (cursor <= pick.es) cursor = pick.es + stepMs;
    }
  }

  function planNight(input) {
    const cfg = buildGrid(input);
    if (!cfg) return { blocks: [], skipped: [], notes: [] };
    cfg.goalSnr = num(input.goalSnr, GOAL_SNR_DEFAULT);
    const infos = cfg.targets;
    const planned = [];
    const blocked = [];
    const pinned = infos.filter((t) => t.pinned && t._runs.length)
      .sort((a, b) => (a._firstStart - b._firstStart) || (a._lastEnd - b._lastEnd) || cmpId(a, b));
    planPinned(cfg, planned, pinned, blocked);
    // Free gaps between the pinned anchors, with a switch at each side.
    const anchorBlocks = planned.slice().sort((a, b) => a._startMs - b._startMs);
    const gaps = [];
    let cur = cfg.startMs;
    for (const b of anchorBlocks) {
      if (b._startMs > cur) gaps.push({ start: cur, end: b._startMs, before: b });
      cur = Math.max(cur, b._endMs);
    }
    if (cur < cfg.endMs) gaps.push({ start: cur, end: cfg.endMs, before: null });
    const switchMs = cfg.opts.switchMin * 60e3;
    for (const g of gaps) {
      if (g.before) g.end = Math.max(g.start, g.end - switchMs);
      // A gap that begins right after an anchor also needs its switch.
      const after = anchorBlocks.find((b) => Math.abs(b._endMs - g.start) < 1);
      if (after) g.start = Math.min(g.end, g.start + switchMs);
    }
    // Not worth adding to: measured, an hour buys under 2 % of the SNR goal, and no filter is short of its mix.
    for (const t of infos) {
      if (t.pinned || t._skipWhy) continue;
      // Done by class (owner 12-18, M 35: "I feel like it is done"): a photographed open cluster's subject is stars,
      // so the measuring tool marks it done instead of measuring a faint body; never plan it as a fresh target.
      if (t.doneWhy) { t._notWorth = true; t._skipWhy = `not worth adding: ${t.doneWhy}`; continue; }
      const g = snrGain(t, cfg.goalSnr);
      if (!g) continue;
      // The advice's "short" already books the NEXT hour into the mix, so it is never zero; judge the hours
      // already shot instead: how far each filter sits below its share of them (M 8: 8.7 h LP, 0 IRCUT -> 1.7 h).
      const adv = t._advice || {}, hrs = adv.hours || {}, mix = adv.mix || {};
      const tot = Object.values(hrs).reduce((a, v) => a + num(v, 0), 0);
      const maxShort = Math.max(0, ...Object.keys(mix).map((k) => num(mix[k], 0) * tot - num(hrs[k], 0)));
      if (g.gain < NOT_WORTH_GAIN && maxShort < NOT_WORTH_SHORT_H) {
        t._notWorth = true;
        t._skipWhy = g.gap <= 0
          ? `not worth adding: already at its SNR goal (${Number(t.snr).toFixed(1)} of ${Math.round(g.goal)}`
            + (g.detail.factor < 1 ? `, small: ${Math.round(g.detail.px)} px across)` : ")")
          : `not worth adding: one more hour adds +${g.perHour.toFixed(2)} SNR (${(100 * g.gain).toFixed(1)} % of the goal);`
            + (g.toGoal != null ? ` ${fmtHours(g.toGoal)} to reach it` : "");
      }
    }
    const fillInfos = infos.filter((t) => !t.pinned && !t._notWorth);
    const shortState = { used: false };
    for (const g of gaps) {
      if (g.end > g.start) fillGap(cfg, g, fillInfos, planned, shortState);
    }
    planned.sort((a, b) => (a._startMs - b._startMs) || cmpId(a, b));
    // Blocks are returned with exactly the documented fields.
    const blocks = planned.map((b) => ({ start: b.start, end: b.end, id: b.id, filter: b.filter, reasons: b.reasons }));
    const plannedIds = new Set(planned.map((b) => b.id));
    const skipped = [];
    for (const t of infos) {
      if (plannedIds.has(t.id)) continue;
      let why = t._skipWhy;
      if (!why) why = t._runs.length ? `usable ${fmtHours(t._hours)} but not chosen (lower value / no room)` : neverUsableWhy(cfg, t);
      const entry = { id: t.id, why };
      // Usable but not chosen: its best value and when, so the copy can name backups if a block fails.
      if (!t._skipWhy && t._runs.length) {
        let best = -1, bestRun = null;
        for (const r of t._runs) {
          const i = indexAt(cfg, r.start + (r.end - r.start) / 2);
          const v = valueAt(t, t._alt[i], cfg.step.moon[i], cfg.opts, cfg.goalSnr);
          if (v > best) { best = v; bestRun = r; }
        }
        entry.value = Math.round(best * 1000) / 1000;
        entry.window = `${fmtTime(bestRun.start)}–${fmtTime(bestRun.end)}`;
        entry.windowH = Math.round((bestRun.end - bestRun.start) / 36e3) / 100;
        entry.filter = (t._advice && t._advice.filter) || "";
      }
      skipped.push(entry);
    }
    // Notes: moon, forecast holes, and the fill.
    const notes = [];
    const m0 = cfg.step.moon[0];
    if (m0) notes.push(`moon ${Math.round(m0.illum * 100)} % ${m0.alt > 0 ? "up" : "down"}`);
    let nullFrom = null;
    for (let i = 0; i < cfg.step.start.length; i++) {
      const isNull = cfg.step.cloud[i] === null;
      if (isNull && nullFrom === null) nullFrom = i;
      if (!isNull && nullFrom !== null) {
        notes.push(`no forecast ${fmtTime(cfg.step.start[nullFrom])}–${fmtTime(cfg.step.end[i - 1])}`);
        nullFrom = null;
      }
    }
    if (nullFrom !== null) {
      if (nullFrom === 0) notes.push("no forecast for this night");
      else notes.push(`no forecast after ${fmtTime(cfg.step.start[nullFrom])}`);
    }
    const plannedMs = planned.reduce((s, b) => s + (b._endMs - b._startMs), 0);
    let usableMs = 0;
    const anyOk = new Array(cfg.step.start.length).fill(false);
    for (const t of infos) for (let i = 0; i < t._ok.length; i++) if (t._ok[i]) anyOk[i] = true;
    for (let i = 0; i < anyOk.length; i++) if (anyOk[i]) usableMs += cfg.step.end[i] - cfg.step.start[i];
    notes.push(`${fmtHours(plannedMs / 3600e3)} planned of ${fmtHours(usableMs / 3600e3)} usable`);
    return { blocks, skipped, notes };
  }

  /**
   * The numeric-obstruction editor's conversion.  Rows are clockwise; the
   * window spans clockwise from the first row's azimuth to the last's (it may
   * cross north).  Between rows both edges interpolate linearly per 1-degree
   * bucket.  Outside the span ceiling is 0 (nothing visible).  90 = no ceiling.
   */
  function windowLayers(rows) {
    const wall = new Array(360).fill(0);
    const ceiling = new Array(360).fill(0);
    const list = (Array.isArray(rows) ? rows : [])
      .map((r) => ({ az: ((num(r && r.az, 0) % 360) + 360) % 360, min: clamp(num(r && r.min, 0), 0, 90), max: clamp(num(r && r.max, 0), 0, 90) }))
      .filter((r) => Number.isFinite(r.az));
    if (!list.length) return { wall, ceiling };
    if (list.length === 1) {
      for (let b = 0; b < 360; b++) { wall[b] = list[0].min; ceiling[b] = list[0].max; }
      return { wall, ceiling };
    }
    const seg = [];
    let total = 0;
    for (let i = 0; i + 1 < list.length; i++) {
      const a = list[i], c = list[i + 1];
      const span = ((c.az - a.az) % 360 + 360) % 360;
      seg.push({ a, c, from: total, span });
      total += span;
    }
    if (!(total > 0)) return { wall, ceiling };
    for (let b = 0; b < 360; b++) {
      const az = b + 0.5;
      const off = ((az - list[0].az) % 360 + 360) % 360;
      if (off > total + 1e-9) continue;
      let s = seg[seg.length - 1];
      for (const x of seg) if (off >= x.from - 1e-9 && off <= x.from + x.span + 1e-9) { s = x; break; }
      const t = s.span > 0 ? clamp((off - s.from) / s.span, 0, 1) : 1;
      wall[b] = Math.round((s.a.min + (s.c.min - s.a.min) * t) * 100) / 100;
      ceiling[b] = Math.round((s.a.max + (s.c.max - s.a.max) * t) * 100) / 100;
    }
    return { wall, ceiling };
  }

  /** The per-step grid the app draws under the plan.  Same rules as planNight. */
  function timeline(input) {
    const cfg = buildGrid(input);
    if (!cfg) return { start: null, end: null, stepMin: null, steps: [], targets: [] };
    return {
      start: cfg.startMs,
      end: cfg.endMs,
      stepMin: cfg.opts.stepMin,
      opts: cfg.opts,
      steps: cfg.step.start.map((s, i) => ({
        time: s,
        start: s,
        end: cfg.step.end[i],
        sunAlt: cfg.step.sunAlt[i],
        moonAlt: cfg.step.moon[i].alt,
        moonIllum: cfg.step.moon[i].illum,
        cloud: cfg.step.cloud[i],
      })),
      targets: cfg.targets.map((t) => ({
        id: t.id,
        name: t.name || t.id,
        filter: t._advice.filter,
        hours: t._hours,
        usable: t._ok.slice(),
      })),
    };
  }

  return {
    planNight,
    windowLayers,
    timeline,
    clearWhy,
    turnFloor,
    TURN_BUFFER_DEG,
    SKY_DEG_MIN,
    DEFAULTS: {
      stepMin: STEP_DEFAULT, altMin: ALT_MIN_DEFAULT, altMax: ALT_MAX_DEFAULT,
      altPrefer: ALT_PREFER_DEFAULT, sunMax: SUN_MAX_DEFAULT,
      minBlockMin: MIN_BLOCK_DEFAULT, switchMin: SWITCH_DEFAULT, cloudMax: CLOUD_MAX_DEFAULT,
      goalSnr: GOAL_SNR_DEFAULT, clearDeg: CLEAR_DEFAULT,
    },
    _valueConstants: { SHORT_SCALE_H, SNR_WEIGHT, QUALITY_WEIGHT, NEED_WEIGHT, URGENCY_GAIN, URGENCY_SCALE_H, MOON_BRIGHT, MOON_IRCUT_BONUS, MOON_LP_BONUS },
  };
})();

if (typeof window !== "undefined") window.NightPlanner = NightPlanner;
if (typeof module !== "undefined" && module.exports) module.exports = NightPlanner;
