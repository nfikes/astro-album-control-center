// The sky dome as a lifetime project (owner 2026-12-14): which frames to take tonight so the dome always gets deeper, and
// how long the whole sky takes with this telescope.
//
// data/sky_plan.json (tools/raw_sky_plan.py) says how deep every patch is. Here, for each frame's slot of the night, every
// place the telescope can see then is tried: the frame is laid on the sky at the angle the mount gives it at that minute,
// and the place whose patches gain the most signal to noise wins. Small holes count extra, so they close. The next slot
// starts from the sky with the last frame already in it.
//
// Owner 2026-12-17: "Make sure the system smartly chooses dome items" -- an alt-az mount twists the field fastest where a
// target crosses the meridian high up (rate ~ cos(lat) cos(az) / cos(alt)), and pointings off to the east or west fare far
// better at the same height. A part of the frame counts only where the twist in one sub draws an arc of at most
// plan.arc_px binned px (the same rule tools/raw_sky_plan.py counts depth by), so a frame is worth only its sharp part.
// Calibrated on the 28 dome captures of 12-17: the turn raw_sky.smear measures in the stars was 0.96x this prediction
// (rank correlation 0.97); captures past ~6 px at the corners also lost 26-35 % of their frames, one stopped after 2.
//
// SkyPlan.* is plain arithmetic (node can test it); the planner's panel at the end uses app.js's globals.
(function (root) {
  "use strict";
  const D2R = Math.PI / 180, N = 128, PATCHES = 12 * N * N, SQDEG = 41252.96 / PATCHES;
  const JR = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], JP = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

  function centre(i) {                                         // patch -> [ra, dec] degrees (healpix_tiles.xyf2ang)
    const f = Math.floor(i / (N * N)), r = i % (N * N), x = (r % N + 0.5) / N, y = (Math.floor(r / N) + 0.5) / N;
    return xyf(x, y, f);
  }
  function xyf(x, y, f) {
    const jr = JR[f] - x - y, nr = jr < 1 ? jr : jr > 3 ? 4 - jr : 1;
    const z = jr < 1 ? 1 - nr * nr / 3 : jr > 3 ? nr * nr / 3 - 1 : (2 - jr) * 2 / 3;
    let t = JP[f] * nr + x - y;
    t = t < 0 ? t + 8 : t >= 8 ? t - 8 : t;
    return [nr < 1e-12 ? 0 : 45 * t / nr, Math.asin(Math.max(-1, Math.min(1, z))) / D2R];
  }
  function patchOf(ra, dec) {                                  // degrees -> patch (healpix_tiles.ang2xyf)
    const z = Math.sin(dec * D2R), za = Math.abs(z), tt = (((ra / 90) % 4) + 4) % 4;
    let x, y, f;
    if (za <= 2 / 3) {
      const jp = 0.5 + tt - 0.75 * z, jm = 0.5 + tt + 0.75 * z, ip = Math.floor(jp), im = Math.floor(jm);
      f = ip === im ? (ip | 4) : ip < im ? ip : im + 8;
      x = jm - im; y = 1 - (jp - ip);
    } else {
      const n = Math.min(3, Math.floor(tt)), tp = tt - n, s = Math.sqrt(3 * (1 - za));
      const a = Math.min(tp * s, 1), b = Math.min((1 - tp) * s, 1);
      if (z >= 0) { f = n; x = 1 - b; y = 1 - a; } else { f = n + 8; x = a; y = b; }
    }
    const i = (v) => Math.min(N - 1, Math.max(0, Math.floor(v * N)));
    return (f * N + i(y)) * N + i(x);
  }

  function depthMap(plan) {
    const W = new Float32Array(PATCHES);
    plan.patch.forEach((p, i) => { W[p] = plan.depth[i]; });
    return W;
  }
  const worth = (w, target) => Math.min(1, Math.sqrt(w / target));      // signal to noise, 1 = the target

  /* The frame's sample points, degrees from the middle of what the camera sees, every ~24'. */
  function raster(fr) {
    const w = fr.w * fr.px_deg, h = fr.h * fr.px_deg, nx = Math.max(1, Math.round(w / 0.4)), ny = Math.max(1, Math.round(h / 0.4)), out = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out.push([((i + 0.5) / nx - 0.5) * w * 0.97, ((j + 0.5) / ny - 0.5) * h * 0.97]);
    return out;
  }
  /* Sky positions of those points when the telescope is sent to (ra, dec) and the frame is turned by `rot`. */
  function footprint(ra, dec, rot, fr, pts) {
    const c = Math.cos(rot * D2R), s = Math.sin(rot * D2R), sd = Math.sin(dec * D2R), cd = Math.cos(dec * D2R), out = new Array(pts.length);
    const ox = (fr.dx || 0) * fr.px_deg, oy = (fr.dy || 0) * fr.px_deg;
    for (let k = 0; k < pts.length; k++) {
      const u = pts[k][0] - ox, v = pts[k][1] - oy, xi = (u * c - v * s) * D2R, et = (u * s + v * c) * D2R, b = cd - et * sd;
      const dr = Math.atan2(xi, b);
      out[k] = patchOf(ra + dr / D2R, Math.atan2((sd + et * cd) * Math.cos(dr), b) / D2R);
    }
    return out;
  }
  /* The camera's turn on an alt-az mount (tools/footprint.py: rotation = -parallactic angle - 179.76). */
  function turn(decDeg, alt, az, lat) {
    const q = Math.atan2(-Math.sin(az * D2R) * Math.cos(lat * D2R), (Math.sin(lat * D2R) - Math.sin(alt * D2R) * Math.sin(decDeg * D2R)) / Math.max(1e-6, Math.cos(alt * D2R)));
    return -q / D2R - 179.76;
  }

  const CENTRES = (() => { const o = []; for (let f = 0; f < 12; f++) for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) o.push(xyf((x + 0.5) / 64, (y + 0.5) / 64, f)); return o; })();

  const VEC = CENTRES.map(([ra, dec]) => [Math.cos(dec * D2R) * Math.cos(ra * D2R), Math.cos(dec * D2R) * Math.sin(ra * D2R), Math.sin(dec * D2R)]);

  /* Bare patches with photographed sky most of the way round: the small holes. */
  function enclosed(W) {
    const E = new Uint8Array(PATCHES), seen = new Set();
    const ring = Array.from({ length: 16 }, (_, k) => [1.1 * Math.cos(k * Math.PI / 8), 1.1 * Math.sin(k * Math.PI / 8)]);
    for (let i = 0; i < PATCHES; i++) if (W[i] > 0) {
      const [ra, dec] = centre(i);
      for (const r of [0.5, 1]) for (const [x, y] of ring) seen.add(patchOf(ra + r * x / Math.max(0.05, Math.cos(dec * D2R)), Math.max(-89.9, Math.min(89.9, dec + r * y))));
    }
    for (const i of seen) if (!(W[i] > 0)) {
      const [ra, dec] = centre(i);
      let n = 0;
      for (const [x, y] of ring) if (W[patchOf(ra + x / Math.max(0.05, Math.cos(dec * D2R)), Math.max(-89.9, Math.min(89.9, dec + y)))] > 0) n++;
      if (n >= 11) E[i] = 1;
    }
    return E;
  }

  /* o: {plan, start, end (ms), count, minutes, move (min between frames), altMin, altMax, lat, lst(date) in degrees,
   *     horizonAt(az), ceilingAt(az), moon(date), cloudAt(date), mount} -> {frames: [...], notes: [...]}
   * The first of four or more frames goes to the small holes, if there are any in the window. */
  /* Owner 12-19: "if we bias the dome to interesting spots, it can open up a large enough area for me to plan what I call
   * a neighborhood shot". o.interest (interestMap) lifts a frame's score by bias x its mean interest; o.mask
   * (neighborhoodMask) counts only the sky inside a neighborhood, deepened to o.target (deeper than the dome's); o.W
   * carries one depth map through several nights (it is deepened in place). */
  function tonight(o) {
    const W = o.W || depthMap(o.plan), T = o.target || o.plan.target, fr = o.plan.frame, pts = raster(fr), rate = o.plan.rate.IRCUT || [2, 8, 20];
    const IM = o.interest || null, bias = o.interestBias == null ? INTEREST_BIAS : o.interestBias, M = o.mask || null;
    const subS = o.subS || o.plan.sub_s || 20, arcPx = o.arcPx || o.plan.arc_px || 1.5;
    const rpx = pts.map(([u, v]) => Math.hypot(u, v) / fr.px_deg);              // binned px from the frame centre
    const frames = [], notes = [], sl = Math.sin(o.lat * D2R), cl = Math.cos(o.lat * D2R), E = o.count >= 4 && !M ? enclosed(W) : null;
    curLat = o.lat;
    const up = (v, date) => {                                                    // unit vector -> {alt, az}
      const l = o.lst(date) * D2R, x = v[0] * Math.cos(l) + v[1] * Math.sin(l), y = -v[0] * Math.sin(l) + v[1] * Math.cos(l);
      return { alt: Math.asin(Math.max(-1, Math.min(1, x * cl + v[2] * sl))) / D2R, az: (Math.atan2(y, v[2] * cl - x * sl) / D2R + 360) % 360 };
    };
    // one or more windows (owner 12-16: the gaps between targets go to the dome too); one depth map runs through all of them
    const slots = [];
    for (const w of o.windows || [{ start: o.start, end: o.end }])
      for (let s = w.start; s + o.minutes * 60e3 <= w.end + 1; s += (o.minutes + o.move) * 60e3) slots.push(s);
    for (let n = 0; n < Math.min(o.count, slots.length); n++) {
      const t = slots[n];
      const mid = new Date(t + o.minutes * 30e3), a = new Date(t), b = new Date(t + o.minutes * 60e3), moon = o.moon ? o.moon(mid) : null;
      const mv = moon && moon.alt > 0 ? [Math.cos(moon.decDeg * D2R) * Math.cos(moon.raDeg * D2R), Math.cos(moon.decDeg * D2R) * Math.sin(moon.raDeg * D2R), Math.sin(moon.decDeg * D2R)] : null;
      const l = o.lst(mid) * D2R, zen = [cl * Math.cos(l), cl * Math.sin(l), sl], lo = Math.sin(o.altMin * D2R), hi = Math.sin(o.altMax * D2R);
      let best = null, hole = null, spare = null, free = null;
      for (let i = 0; i < CENTRES.length; i++) {
        const v = VEC[i], sa = v[0] * zen[0] + v[1] * zen[1] + v[2] * zen[2];
        if (sa < lo || sa > hi) continue;
        const p = up(v, mid), [ra, dec] = CENTRES[i];
        const pa = up(v, a), pb = up(v, b);
        if (pa.alt > o.altMax || pb.alt > o.altMax) continue;                    // the whole slot under the ceiling, not its middle
        if (!open(o, p) || !open(o, pa) || !open(o, pb)) continue;               // after the cheap test: open() walks columns
        let dim = Math.pow(sa, 1.2);                                             // thicker air and more glow lower down
        if (mv) {
          const sep = Math.acos(Math.max(-1, Math.min(1, v[0] * mv[0] + v[1] * mv[1] + v[2] * mv[2]))) / D2R;
          if (sep < 25 && moon.illum > 0.2) continue;
          dim /= 1 + 3 * moon.illum * moon.illum * Math.sin(moon.alt * D2R) * (1 + 60 / (sep + 20));
        }
        const add = rate[1] * 1.25 * o.minutes * dim, rot = o.mount === "eq" ? 0 : turn(dec, p.alt, p.az, o.lat);
        const cells = footprint(ra, dec, rot, fr, pts);
        const lim = o.mount === "eq" ? Infinity : arcPx / Math.max(1e-12, subS * Math.max(twist(pa), twist(p), twist(pb)));
        let gain = 0, bare = 0, holes = 0, sharp = 0, lift = 0, rel = 0, gainAll = 0;
        for (let k = 0; k < cells.length; k++) {
          const c = cells[k];
          if (IM) lift += IM[c];
          if (M && rpx[k] <= lim) gainAll += worth(W[c] + add, T) - worth(W[c], T); // what the slot would give the whole dome
          if (M && !(M[c] > 0)) continue;                                        // a neighborhood counts its own sky only
          if (rpx[k] <= lim) { gain += worth(W[c] + add, T) - worth(W[c], T); rel += add / (W[c] + add); sharp++; }
          if (!(W[c] > 0)) { bare++; if (E && E[c]) holes++; }
        }
        gain /= cells.length;
        const edge = 1 - bare / cells.length;
        // new sky that touches the old: a little overlap joins them and leaves no gap between (the dome only)
        const c = { score: gain * (!M && edge > 0.03 && edge < 0.2 ? 1.12 : 1) * (IM ? 1 + bias * lift / cells.length : 1), holes: holes / cells.length, gain, ra, dec, alt: p.alt, az: p.az, rot, add, cells, lim,
                    sharp: sharp / cells.length, fresh: bare / cells.length };
        // owner 12-20 "did not go all the way from 00:40 to 5:50": the lean toward interesting sky could crown a frame
        // that gains nothing, and the slot was then dropped although other sky still gained; only a frame that gains competes
        if (c.gain >= 0.01 && (!best || c.score > best.score)) best = c;
        c.rel = rel / cells.length;                                              // signal added relative to what is there
        if (!spare || c.rel > spare.rel) spare = c;
        c.gainAll = gainAll / cells.length;
        if (M && (!free || c.gainAll > free.gainAll)) free = c;
        if (E && n === 0 && c.holes > 0.05 && (!hole || c.holes + 0.2 * c.gain > hole.holes + 0.2 * hole.gain)) hole = c;
      }
      best = hole || best;
      // owner 12-20 (a dome night 00:40-05:50 stopped at 04:36): the sky a balcony reaches can all sit at the target depth
      // by morning; the slot then deepens it further (the frame adding most signal for what is there) instead of standing empty
      // owner 12-20: a super target out of reach (set, or behind the line) left the rest of the night empty; that slot
      // fills the dome instead
      let toDome = false;
      if (M && (!best || best.gain < 0.01) && free && free.gainAll >= 0.01) { best = free; toDome = true; notes.push("the super target is out of reach here: this slot fills the dome"); }
      else if ((!best || best.gain < 0.01) && spare && spare.rel > 0) { best = spare; notes.push("past the target depth here: this frame deepens sky already at its target"); }
      if (!best || (best.gain < 0.01 && best !== spare && !toDome)) { notes.push("nothing in the window gains anything at this hour"); continue; }
      for (const c of new Set(best.cells.filter((c, k) => rpx[k] <= best.lim))) W[c] += best.add;    // only the sharp part deepens
      frames.push({ start: t, end: t + o.minutes * 60e3, ra: best.ra, dec: best.dec, alt: best.alt, az: best.az, rot: best.rot, hole: best === hole, sharp: best.sharp, dome: toDome,
                    gain: best.gain, fresh: best.fresh, snr: best.cells.reduce((s, c) => s + worth(W[c], T), 0) / best.cells.length,
                    cloud: o.cloudAt ? o.cloudAt(mid) : null });
    }
    return { frames, notes };
  }
  /* How fast the field turns on an alt-az mount, radians a second (the rate grows as 1/cos(alt) toward the zenith). */
  function twist(p) {
    return Math.abs(7.2921159e-5 * Math.cos(curLat * D2R) * Math.cos(p.az * D2R) / Math.max(1e-3, Math.cos(p.alt * D2R)));
  }
  let curLat = 0;
  function open(o, p) {
    if (!(p.alt >= o.horizonAt(p.az) && (!o.ceilingAt || !(o.ceilingAt(p.az) < 90) || p.alt <= o.ceilingAt(p.az)))) return false;
    // owner 2026-12-18: frames keep the same clearance from the drawn obstruction as the targets (night_planner.js clearWhy);
    // owner 12-19: never less than the frame's turning circle plus a buffer, for every minute of the slot (clearFor)
    const np = typeof NightPlanner !== "undefined" ? NightPlanner : (typeof window !== "undefined" && window.NightPlanner);
    const m = clearFor(o);
    return !(m > 0 && np && np.clearWhy) || !np.clearWhy(p.alt, p.az, o.horizonAt, o.ceilingAt, m);
  }
  // the corner of the frame farthest from where the telescope points (the frame sits off centre: dx, dy), in degrees
  const turnRadius = (fr) => Math.hypot(fr.w / 2 + Math.abs(fr.dx || 0), fr.h / 2 + Math.abs(fr.dy || 0)) * fr.px_deg;
  function clearFor(o) {
    if (o._clear !== undefined) return o._clear;
    const np = typeof NightPlanner !== "undefined" ? NightPlanner : (typeof window !== "undefined" && window.NightPlanner);
    const buf = np && np.TURN_BUFFER_DEG != null ? np.TURN_BUFFER_DEG : 1, sky = np && np.SKY_DEG_MIN ? np.SKY_DEG_MIN : 0.2507;
    const floor = o.mount === "eq" || !o.plan ? 0 : turnRadius(o.plan.frame) + buf;
    o._clear = Math.max(o.clearDeg || 0, floor) + (o.minutes ? sky * o.minutes / 4 : 0);
    return o._clear;
  }

  /* How much sky ever comes by, how much of it is deep enough, and the frames that leaves. `use` = the part of a frame that
   * is new sky when frames must overlap to leave no gaps (they turn with the hour on an alt-az mount). */
  function whole(o) {
    const W = o.plan ? depthMap(o.plan) : new Float32Array(PATCHES), T = o.plan ? o.plan.target : 1;
    const sl = Math.sin(o.lat * D2R), cl = Math.cos(o.lat * D2R);
    let seen = 0, done = 0, some = 0;
    for (let i = 0; i < CENTRES.length; i += 5) {                              // every fifth place is plenty for a total
      const [ra, dec] = CENTRES[i];
      const sd = Math.sin(dec * D2R), cd = Math.cos(dec * D2R);
      let ok = false;
      for (let h = -180; h < 180 && !ok; h += 5) {
        const alt = Math.asin(sl * sd + cl * cd * Math.cos(h * D2R)) / D2R;
        if (alt < o.altMin || alt > o.altMax) continue;
        const az = (Math.atan2(-cd * Math.sin(h * D2R), sd * cl - cd * sl * Math.cos(h * D2R)) / D2R + 360) % 360;
        ok = open(o, { alt, az });
      }
      if (!ok) continue;
      seen++;
      const v = W[patchOf(ra, dec)] / T;
      done += Math.min(1, v);
      if (v > 0.02) some++;
    }
    const sq = 41252.96 / Math.ceil(CENTRES.length / 5), area = seen * sq, fov = o.fovSqDeg, use = o.use || 0.8;
    return { area, part: seen ? done / seen : 0, touched: seen ? some / seen : 0, frames: Math.ceil(area * (1 - (seen ? done / seen : 0)) / (fov * use)), all: Math.ceil(area / (fov * use)) };
  }

  /* data/sky_interest.json (tools/sky_interest.py) -> 0-1 per patch. */
  function interestMap(j) {
    const I = new Float32Array(PATCHES);
    if (j && j.patch) j.patch.forEach((p, i) => { I[p] = j.interest[i]; });
    return I;
  }
  /* A neighborhood: a w x h degree rectangle centred on (ra, dec), its width axis turned pa degrees from east toward north.
   * -> {mask (1 inside, per patch), n (patches inside)}. The tangent plane is flat enough for a frame up to ~20 degrees. */
  function neighborhoodMask(nb) {
    const M = new Float32Array(PATCHES), s0 = Math.sin(nb.dec * D2R), c0 = Math.cos(nb.dec * D2R), cp = Math.cos((nb.pa || 0) * D2R), sp = Math.sin((nb.pa || 0) * D2R);
    let n = 0;
    for (let i = 0; i < PATCHES; i++) {
      const [ra, dec] = centre(i), sd = Math.sin(dec * D2R), cd = Math.cos(dec * D2R), dr = (ra - nb.ra) * D2R;
      const k = s0 * sd + c0 * cd * Math.cos(dr);
      if (k <= 0.9) continue;                                                     // over ~25 degrees away
      const x = cd * Math.sin(dr) / k / D2R, y = (c0 * sd - s0 * cd * Math.cos(dr)) / k / D2R;
      if (Math.abs(x * cp + y * sp) <= nb.w / 2 && Math.abs(-x * sp + y * cp) <= nb.h / 2) { M[i] = 1; n++; }
    }
    return { mask: M, n };
  }
  /* Share of a neighborhood at its depth (signal to noise >= 0.9 of the target), and its mean signal to noise. */
  function neighborhoodDone(W, M, T) {
    let n = 0, done = 0, snr = 0;
    for (let i = 0; i < PATCHES; i++) if (M[i] > 0) { n++; const s = worth(W[i], T); snr += s; if (s >= 0.9) done++; }
    return { part: n ? done / n : 0, snr: n ? snr / n : 0, n };
  }
  const INTEREST_BIAS = 5;                                                        // the app's "medium lean" (sky_plan.js SKY_LEAN; probe: experiments/neighborhood)

  const hms = (ra) => { let s = Math.round(((ra % 360) + 360) % 360 * 240); const h = Math.floor(s / 3600); s -= h * 3600; return `${String(h % 24).padStart(2, "0")}h ${String(Math.floor(s / 60)).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`; };
  const dms = (d) => { let s = Math.round(Math.abs(d) * 3600); const g = Math.floor(s / 3600); s -= g * 3600; return `${d < 0 ? "−" : "+"}${String(g).padStart(2, "0")}° ${String(Math.floor(s / 60)).padStart(2, "0")}′ ${String(s % 60).padStart(2, "0")}″`; };

  root.SkyPlan = { centre, patchOf, depthMap, enclosed, footprint, raster, turn, twist: (p, lat) => { curLat = lat; return twist(p); },
                   tonight, whole, hms, dms, worth, SQDEG, PATCHES, interestMap, neighborhoodMask, neighborhoodDone, INTEREST_BIAS };
})(typeof window !== "undefined" ? window : globalThis);
if (typeof module !== "undefined") module.exports = globalThis.SkyPlan;

// ── The planner's "Sky dome" panel ─────────────────────────────────────────────────────────────────────────────────────
// Uses app.js's globals: state, saveState, currentDevice, currentNightPlanInput, nightPlanWindow, lstHours, julianDate,
// hhmmLabel, compassDir, escapeHtml.
const _skyPlan = { data: undefined, interest: null, key: "", made: null, sky: null, skyKey: "", masks: new Map() };
// Minutes a frame, and to the next one. The Seestar's own plans run back-to-back slots on a 10-minute grid with the slew
// inside the slot, so frames tile the dome hours with no gap (owner 12-14: "There are some holes in the 2 hours of dome
// aquisition frames"; 2.5-minute moves on the grid left one every fourth frame).
const SKY_PLAN_MIN = [10, 20, 30], SKY_PLAN_MOVE = 0;

// the frames that fit the hours the plan keeps for the dome (app.js nightDomeHours)
function skyPlanCount(hours) { return Math.max(0, Math.floor((hours * 60 + SKY_PLAN_MOVE + 1e-6) / (skyPlanMin() + SKY_PLAN_MOVE))); }
function skyPlanMin() { return SKY_PLAN_MIN.includes(Number(state.skyPlanMin)) ? Number(state.skyPlanMin) : 10; }

async function skyPlanData() {
  if (_skyPlan.data !== undefined) return _skyPlan.data;
  const get = (u) => fetch(`${u}?t=${Date.now()}`, { cache: "no-store" }).then(r => (r.ok ? r.json() : null)).catch(() => null);
  const [data, interest] = await Promise.all([get("data/sky_plan.json"), get("data/sky_interest.json"), restoreSuperTargets()]);
  _skyPlan.interest = interest && interest.patch ? SkyPlan.interestMap(interest) : null;    // tools/sky_interest.py
  _skyPlan.data = data;
  return _skyPlan.data;
}

/* How hard the dome's own frames lean toward interesting sky (owner 12-19: "if we bias the dome to interesting spots, it
 * can open up a large enough area for me to plan what I call a neighborhood shot"). Measured on three nights at lat 40
 * (experiments/neighborhood/probe.js): of 24 frames, light puts 1-2 on interesting sky for 4% less depth, medium 2-4 for
 * 11% less, strong 4-8 for 17-28% less. */
const SKY_LEAN = [["off", 0], ["light", 2], ["medium", 5], ["strong", 10]];
function skyLean() { const k = SKY_LEAN.find(([n]) => n === state.skyLean); return k ? k[1] : 5; }

/* SUPER TARGETS (owner 2026-12-19: "in the dome I position a yellow frame that I can choose and it will be recognized in
 * the system as a super target with much more work to put it together"; "a fixed seestar mosaic ... that I can place in
 * the dome and get a ton of items"). A frame kept from the dome's Capture Mode is stored here in the region's own terms
 * (centre c, width axis r, up u, half-angles). Chosen in the Sky dome panel, it takes the dome's slots: the planner tiles
 * it with panels night after night until every point holds its hours, and the progress is the dome's own depth ledger
 * (tools/raw_sky_plan.py), so a panel counts as soon as its night is deposited. ASIP stacks and finishes the result. */
const SUPER_HOURS = [0.5, 1, 2, 4];
const SKY_FEW = 6;                                 // dome frames listed before "Show all"
/* Owner 12-20: "domes can be done anytime ... some superframes are going to be in the sky tonight, it might be good to
 * actually do normal data capture routine with the dome bias towards superframe areas." SUPER_ALL in the dome panel's
 * picker: the night's dome slots go to EVERY super target in reach (the union of their masks, each point deepened to the
 * largest "h a point" among them), and a slot where none is in reach fills the whole dome as before (SkyPlan.tonight). */
const SUPER_ALL = "*all";
function superUnion(sups) {
  const k = "all|" + sups.map(t => [t.id, t.ra, t.dec, t.w, t.h, t.pa].join("|")).join(",");
  if (!_skyPlan.masks.has(k)) {
    const M = new Float32Array(SkyPlan.PATCHES);
    for (const t of sups) { const m = superMask(t).mask; for (let i = 0; i < M.length; i++) if (m[i] > 0) M[i] = 1; }
    _skyPlan.masks.set(k, { mask: M });
  }
  return _skyPlan.masks.get(k);
}
function superTargets() { return Array.isArray(state.superTargets) ? state.superTargets : []; }
function superTargetRegions() { return superTargets().map(t => ({ id: t.id, name: t.name, c: t.c, r: t.r, u: t.u, hwRad: t.hwRad, hhRad: t.hhRad })); }
/* Kept on disk (data/super_targets.json through serve.py /super-targets): THE APP's window keeps nothing between runs, so a
 * frame placed tonight must still be there after a restart. Read once before the first look or change. */
let _superRestore = null;
function restoreSuperTargets() {
  if (Array.isArray(state.superTargets)) return Promise.resolve();
  if (!_superRestore) _superRestore = fetch(`data/super_targets.json?t=${Date.now()}`, { cache: "no-store" }).then(r => (r.ok ? r.json() : null)).catch(() => null);
  return _superRestore.then((j) => {
    if (Array.isArray(state.superTargets)) return;
    state.superTargets = j && Array.isArray(j.targets) ? j.targets : [];
    if (j && j.chosen && (j.chosen === SUPER_ALL || state.superTargets.some(t => t.id === j.chosen)) && !state.skyPlanSuper) state.skyPlanSuper = j.chosen;
    saveState();
  });
}
function storeSuperTargets() {
  return fetch("/super-targets", { method: "POST", headers: { "Content-Type": "application/json" },
                                   body: JSON.stringify({ targets: superTargets(), chosen: state.skyPlanSuper || "" }) })
    .then(r => r.json()).catch(e => ({ ok: false, error: String((e && e.message) || e) }));
}
async function deleteSuperTarget(id) {
  await restoreSuperTargets();
  const t = superTargets().find(x => x.id === id);
  if (!t) return { ok: false, error: "no such super target" };
  state.superTargets = superTargets().filter(x => x.id !== id);
  if (state.skyPlanSuper === id) state.skyPlanSuper = "";
  const r = await superTargetsChanged();
  return { ok: !!(r && r.ok), name: t.name, error: r && r.error };
}
// -> {ra, dec (deg), w, h (tangent-plane deg), pa (width axis, deg from east toward north)}: SkyPlan.neighborhoodMask's terms
function superGeometry(reg) {
  const c = reg.c, D = 180 / Math.PI, dec = Math.asin(Math.max(-1, Math.min(1, c[2]))), ra = Math.atan2(c[1], c[0]);
  const e = [-Math.sin(ra), Math.cos(ra), 0], n = [-Math.sin(dec) * Math.cos(ra), -Math.sin(dec) * Math.sin(ra), Math.cos(dec)];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return { ra: ((ra * D) % 360 + 360) % 360, dec: dec * D, w: 2 * Math.tan(reg.hwRad) * D, h: 2 * Math.tan(reg.hhRad) * D,
           pa: Math.atan2(dot(reg.r, n), dot(reg.r, e)) * D };
}
// named for the album's catalogue objects inside it, largest first
function superTargetName(g) {
  const R = Math.PI / 180, s0 = Math.sin(g.dec * R), c0 = Math.cos(g.dec * R), cp = Math.cos(g.pa * R), sp = Math.sin(g.pa * R);
  const inside = (typeof domeCatalogue === "function" ? domeCatalogue() : []).filter((o) => {
    const sd = Math.sin(o.dec * R), cd = Math.cos(o.dec * R), dr = (o.ra - g.ra) * R, k = s0 * sd + c0 * cd * Math.cos(dr);
    if (k <= 0.5) return false;
    const x = cd * Math.sin(dr) / k / R, y = (c0 * sd - s0 * cd * Math.cos(dr)) / k / R;
    return Math.abs(x * cp + y * sp) <= g.w / 2 && Math.abs(-x * sp + y * cp) <= g.h / 2;
  }).sort((a, b) => b.r - a.r);
  const top = inside.slice(0, 3).map(o => o.n);
  return { name: top.length ? top.join(", ") + (inside.length > 3 ? ` +${inside.length - 3}` : "") : `${SkyPlan.hms(g.ra)} ${SkyPlan.dms(g.dec)}`,
           short: top.length ? top[0] : `${SkyPlan.hms(g.ra).slice(0, 7)}` };
}
async function saveSuperTarget(region) {
  await restoreSuperTargets();
  const g = superGeometry(region), nm = superTargetName(g), r3 = (v) => v.map(x => +x.toFixed(6));
  const t = { id: "st" + Date.now().toString(36), name: nm.name, short: nm.short, c: r3(region.c), r: r3(region.r), u: r3(region.u),
              hwRad: +region.hwRad.toFixed(6), hhRad: +region.hhRad.toFixed(6), ra: +g.ra.toFixed(4), dec: +g.dec.toFixed(4),
              w: +g.w.toFixed(3), h: +g.h.toFixed(3), pa: +g.pa.toFixed(2), hours: 1, made: new Date().toISOString().slice(0, 16) };
  state.superTargets = [...superTargets(), t];
  state.skyPlanSuper = t.id;
  const r = await superTargetsChanged();
  return { ...t, stored: r };
}
async function renameSuperTarget(id, name) {
  await restoreSuperTargets();
  const t = superTargets().find(x => x.id === id), v = String(name || "").replace(/\s+/g, " ").trim().slice(0, 60);
  if (!t || !v) return { ok: false, error: t ? "an empty name" : "no such super target" };
  if (!t.named) t.contents = t.contents || t.name;                         // what it holds, kept for the hover
  t.name = v; t.short = v; t.named = true;
  const r = await superTargetsChanged();
  return { ok: !!(r && r.ok), name: v, error: r && r.error };
}
function superTargetsChanged() {
  _skyPlan.key = "";
  saveState();
  const stored = storeSuperTargets();
  const w = typeof _dome === "object" && _dome && _dome.frame && _dome.frame.contentWindow;
  if (w) { w.DOME_SUPER = superTargetRegions(); if (w.SkyDome && w.SkyDome.redraw) w.SkyDome.redraw(); }
  const host = document.querySelector(".np-sky");
  if (host) renderSkyPlan(host);
  return stored;
}
function superMask(t) {
  const k = [t.id, t.ra, t.dec, t.w, t.h, t.pa].join("|");
  if (!_skyPlan.masks.has(k)) _skyPlan.masks.set(k, SkyPlan.neighborhoodMask(t));
  return _skyPlan.masks.get(k);
}
// what the super target still lacks: the sum over its points of how far each falls short of 0.9 of its signal to noise
function superShort(W, M, T) {
  let s = 0;
  for (let i = 0; i < M.length; i++) if (M[i] > 0) s += Math.max(0, 0.9 - SkyPlan.worth(W[i], T));
  return s;
}

// Without a ledger of its own the sky starts empty and a minute is worth what a sixtieth of an hour-long goal is.
function skyPlanInput(data) {
  const d = currentDevice(), own = !!(data && d.key === "s30pro");
  const frame = own ? data.frame : { px_deg: d.scale * 2 / 3600, w: d.w / 2, h: d.h / 2, dx: 0, dy: 0 };
  return { own, d, fov: d.fovW * d.fovH / 3600,
           plan: { target: data ? data.target : 120, patch: data ? data.patch : [], depth: data ? data.depth : [],
                   rate: data ? data.rate : { IRCUT: [2, 8, 20] }, frame } };
}

// Owner 2026-12-17: "In ALT AZ mode so many subs are failing at 80 degrees. So when doing dome frames they can't be higher
// than 70 degrees." Near the zenith an alt-az mount turns the field fastest (rate ~ cos(az) / cos(alt)): measured on 22,472
// dome subs, corner stars run along the turn from 75 degrees up (0.09-0.18 deg turned in a 10 s sub, arcs of 2-4 binned px
// at the corners), and sky shot only there stays stretched however the subs are weighed.
const DOME_ALTAZ_MAX = 70;

function skyPlanMake(data) {
  const win = _nightPlanState.dome, inp = win && currentNightPlanInput(win.start, win.end);
  if (!inp) return null;
  const allWins = win.windows || [{ start: win.start, end: win.end }];
  // owner 12-21: windows tagged with a super target (the plan booked it, app.js nightPlanSuperWindows) get that super
  // target's tiles; the rest are the dome's as before. One depth map runs through both, so the later frames know.
  const supWins = allWins.filter((w) => w.sup && superTargets().some((t) => t.id === w.sup)), wins = allWins.filter((w) => !supWins.includes(w));
  const count = wins.reduce((n, w) => n + skyPlanCount((w.end - w.start) / 3600e3), 0);
  const s = skyPlanInput(data), altMin = Math.max(30, inp.opts.altMin);
  const altMax = s.d.mount === "eq" ? inp.opts.altMax : Math.min(inp.opts.altMax, DOME_ALTAZ_MAX);
  const base = { plan: s.plan, lat: state.lat, altMin, altMax, horizonAt: inp.horizonAt, ceilingAt: inp.ceilingAt, clearDeg: inp.opts.clearDeg || 0 };
  const all = state.skyPlanSuper === SUPER_ALL && superTargets().length ? superTargets() : null;
  const sup = all ? null : superTargets().find(t => t.id === state.skyPlanSuper) || null;
  const allH = all ? Math.max(...all.map(t => t.hours || 1)) : 0;
  const key = [state.lat, state.lon, allWins.map((w) => `${w.start}-${w.end}${w.sup ? ":" + w.sup : ""}`).join(","), count, skyPlanMin(), s.d.key, s.d.fovW, state.horizonActive || "", altMax, base.clearDeg, data ? data.made : "",
               supWins.map((w) => { const t = superTargets().find((x) => x.id === w.sup); return [t.id, t.ra, t.dec, t.w, t.h, t.pa, t.hours || 1].join("/"); }).join(","),
               all ? `all:${allH}:${all.map(t => [t.id, t.ra, t.dec, t.w, t.h, t.pa].join("/")).join(",")}` :
               sup ? `${sup.id}:${sup.hours || 1}` : `dome:${_skyPlan.interest ? skyLean() : 0}`,
               typeof windSwayDeg === "function" ? `sway:${windSwayDeg().deg}` : ""].join("|");
  if (key !== _skyPlan.key) {
    _skyPlan.key = key;
    const extra = {};
    let M = null, W0 = null, T = 0;
    if (all) {
      M = superUnion(all).mask; W0 = SkyPlan.depthMap(s.plan); T = (s.plan.rate.IRCUT || [2, 8, 20])[1] * 1.25 * 60 * allH;
      Object.assign(extra, { mask: M, W: SkyPlan.depthMap(s.plan), target: T });
    } else if (sup) {
      M = superMask(sup).mask; W0 = SkyPlan.depthMap(s.plan); T = (s.plan.rate.IRCUT || [2, 8, 20])[1] * 1.25 * 60 * (sup.hours || 1);
      Object.assign(extra, { mask: M, W: SkyPlan.depthMap(s.plan), target: T });
    } else if (_skyPlan.interest) Object.assign(extra, { interest: _skyPlan.interest, interestBias: skyLean() });
    const common = { minutes: skyPlanMin(), move: SKY_PLAN_MOVE, lst: (d) => lstHours(julianDate(d), state.lon) * 15, moon: inp.moon, cloudAt: inp.cloudAt, mount: s.d.mount };
    // the plan's super blocks first: each one's tiles go where that super target is most short (SkyPlan.tonight with its
    // mask, deepened to its own hours a point); a slot none of it can reach fills the dome, as the dome panel's super does
    const supRows = [], supFrames = [], supNotes = [];
    if (supWins.length) {
      const Wsh = SkyPlan.depthMap(s.plan), rate = (s.plan.rate.IRCUT || [2, 8, 20])[1];
      for (const id of [...new Set(supWins.map((w) => w.sup))]) {
        const t = superTargets().find((x) => x.id === id), gw = supWins.filter((w) => w.sup === id).sort((a, b) => a.start - b.start);
        const M = superMask(t).mask, T = rate * 1.25 * 60 * (t.hours || 1), before = SkyPlan.neighborhoodDone(Wsh, M, T);
        const n = gw.reduce((k, w) => k + skyPlanCount((w.end - w.start) / 3600e3), 0);
        const r = SkyPlan.tonight({ ...base, ...common, mask: M, W: Wsh, target: T, start: gw[0].start, end: gw[gw.length - 1].end, windows: gw, count: n });
        for (const f of r.frames) if (!f.dome) f.superName = t.short || t.name;
        supFrames.push(...r.frames); supNotes.push(...r.notes.map((x) => `${t.short || t.name}: ${x}`));
        supRows.push({ t, before, after: SkyPlan.neighborhoodDone(Wsh, M, T), frames: r.frames.filter((f) => !f.dome).length });
      }
      if (!extra.W) extra.W = Wsh;                                               // the dome's own slots see the tiles
    }
    _skyPlan.made = wins.length ? SkyPlan.tonight({ ...base, ...extra, ...common, start: win.start, end: win.end, windows: wins, count })
      : { frames: [], notes: [] };
    _skyPlan.made.super = null;
    if (all) {
      // each frame belongs to the super target holding most of its footprint (its name goes on the Seestar row); one row per
      // super target: its share at depth before and after tonight, and how many of tonight's frames went to it
      const fr = s.plan.frame, pts = SkyPlan.raster(fr), masks = all.map(t => superMask(t).mask), got = all.map(() => 0);
      for (const f of _skyPlan.made.frames) {
        if (f.dome) continue;
        const cells = SkyPlan.footprint(f.ra, f.dec, f.rot, fr, pts);
        let bi = -1, bn = 0;
        masks.forEach((m, i) => { const n = cells.filter(c => m[c] > 0).length; if (n > bn) { bn = n; bi = i; } });
        if (bi >= 0) { f.superName = all[bi].short || all[bi].name; got[bi]++; }
      }
      const rows = all.map((t, i) => ({ t, before: SkyPlan.neighborhoodDone(W0, masks[i], T), after: SkyPlan.neighborhoodDone(extra.W, masks[i], T), frames: got[i] }));
      _skyPlan.made.super = { all: true, t: { id: SUPER_ALL, name: "Superframes in the sky", short: "Superframe", hours: allH }, rows,
                              dome: _skyPlan.made.frames.filter(f => f.dome).length };
    } else if (sup) {
      // nights left at tonight's pace: what is still short after tonight over what tonight closed
      const before = SkyPlan.neighborhoodDone(W0, M, T), after = SkyPlan.neighborhoodDone(extra.W, M, T);
      const s0 = superShort(W0, M, T), s1 = superShort(extra.W, M, T);
      _skyPlan.made.super = { t: sup, before, after, nights: after.part >= 0.95 ? 0 : s0 - s1 > 1e-6 ? Math.ceil(s1 / (s0 - s1)) : Infinity };
    }
    if (supWins.length) {
      // the plan's super targets lead the panel: one row each, before and after tonight, and how many tiles went to it
      _skyPlan.made.frames = [...supFrames, ..._skyPlan.made.frames].sort((a, b) => a.start - b.start);
      _skyPlan.made.notes = [...supNotes, ...(_skyPlan.made.notes || [])];
      _skyPlan.made.super = { all: true, plan: true, t: { id: SUPER_ALL, name: "Superframes in the plan", short: "Superframe", hours: Math.max(...supRows.map((r) => r.t.hours || 1)) },
                              rows: supRows, dome: _skyPlan.made.frames.filter((f) => f.dome || !f.superName).length };
    }
  }
  const skyKey = [state.lat, s.d.key, s.d.fovW, s.d.fovH, state.horizonActive || "", altMin, altMax, base.clearDeg, data ? data.made : ""].join("|");
  if (skyKey !== _skyPlan.skyKey) {
    _skyPlan.skyKey = skyKey;
    _skyPlan.sky = SkyPlan.whole({ ...base, fovSqDeg: s.fov, use: s.d.mount === "eq" ? 0.85 : 0.8 });
  }
  return { ...s, count, made: _skyPlan.made, sky: _skyPlan.sky, clear: data && data.days > 30 ? Math.min(1, data.nights / data.days) : 0.35 };
}

const skyPlanSpan = (nights, clear) => {
  const y = nights / (365.25 * clear);
  return y >= 100 ? `${Math.round(y).toLocaleString()} years` : y >= 1 ? `${y.toFixed(1)} years` : `${Math.max(1, Math.round(y * 12))} months`;
};

function skyPlanText(p) {
  return p.made.frames.map(f => `${hhmmLabel(f.start)}-${hhmmLabel(f.end)}  RA ${SkyPlan.hms(f.ra)}  Dec ${SkyPlan.dms(f.dec)}  (${f.ra.toFixed(4)}, ${f.dec.toFixed(4)})  IRCUT`).join("\n");
}

// The same list for the whole plan's copy (app.js nightPlanText).
function skyPlanLines() {
  const p = _skyPlan.data !== undefined && skyPlanMake(_skyPlan.data);
  return p && p.made.frames.length ? ["Sky dome:", ...skyPlanText(p).split("\n")] : [];
}

/** Owner 12-20: "It draws dots and lines for normal targets, it would be nice to see the sky dome rectangles too." Tonight's
 *  dome frames on the plan's obstruction chart (rim = horizon, centre = zenith): each frame's outline on the sky at the
 *  middle of its slot, from the geometry the planner tiles with (SkyPlan.footprint: the frame turned by f.rot about its
 *  pointing, the mount's offset included), five points an edge so the warp of the projection shows. */
function skyPlanDomeOverlay(p) {
  const svg = document.querySelector(".np-hz-svg");
  if (!svg || typeof hzPoint !== "function" || typeof hzRadiusForAlt !== "function") return;
  const old = svg.querySelector(".np-hz-dome");
  if (old) old.remove();
  if (!p || !p.made || !p.made.frames.length || state.lat == null || state.lon == null) return;
  const fr = p.plan.frame, D = Math.PI / 180, w = fr.w * fr.px_deg, h = fr.h * fr.px_deg;
  const ox = (fr.dx || 0) * fr.px_deg, oy = (fr.dy || 0) * fr.px_deg, per = [];
  for (let k = 0; k < 4; k++) per.push([-w / 2 + w * k / 4, -h / 2]);
  for (let k = 0; k < 4; k++) per.push([w / 2, -h / 2 + h * k / 4]);
  for (let k = 0; k < 4; k++) per.push([w / 2 - w * k / 4, h / 2]);
  for (let k = 0; k < 4; k++) per.push([-w / 2, h / 2 - h * k / 4]);
  const polys = p.made.frames.map((f, i) => {
    const c = Math.cos(f.rot * D), s = Math.sin(f.rot * D), sd = Math.sin(f.dec * D), cd = Math.cos(f.dec * D), mid = new Date((f.start + f.end) / 2);
    const pts = [];
    for (const [x, y] of per) {
      const u = x - ox, v = y - oy, xi = (u * c - v * s) * D, et = (u * s + v * c) * D, b = cd - et * sd, dr = Math.atan2(xi, b);
      const ra = ((f.ra + dr / D) % 360 + 360) % 360, dec = Math.atan2((sd + et * cd) * Math.cos(dr), b) / D;
      const q = altAz(ra / 15, dec, state.lat, state.lon, mid);
      if (!(q.alt > 0)) return "";
      const pt = hzPoint(q.az, hzRadiusForAlt(q.alt));
      pts.push(`${pt.x.toFixed(1)},${pt.y.toFixed(1)}`);
    }
    return `<polygon points="${pts.join(" ")}"><title>${p.made.super ? escapeHtml(p.made.super.t.short || "Super target") : "Sky dome"} ${i + 1}: ${hhmmLabel(f.start)}–${hhmmLabel(f.end)}</title></polygon>`;
  }).join("");
  const at = svg.querySelector(".np-hz-track, .hz-card");
  const g = `<g class="np-hz-dome${p.made.super ? " np-hz-super" : ""}">${polys}</g>`;
  if (at) at.insertAdjacentHTML("beforebegin", g); else svg.insertAdjacentHTML("beforeend", g);
}

async function renderSkyPlan(host) {
  if (!host) return;
  const data = await skyPlanData();
  if (!host.isConnected) return;
  const p = skyPlanMake(data);
  skyPlanDomeOverlay(p);
  if (!p) { host.innerHTML = ""; return; }
  const pick = (cls, list, v, unit) => `<select class="${cls}">${list.map(n => `<option value="${n}"${n === v ? " selected" : ""}>${n}${unit}</option>`).join("")}</select>`;
  // owner 12-20 "clustered": 60 rows pushed everything under them off the screen; the first SKY_FEW show, Copy and the
  // Seestar QR always carry every frame
  const allRows = !!state.skyPlanAllRows, nF = p.made.frames.length;
  const rows = (allRows ? p.made.frames : p.made.frames.slice(0, SKY_FEW)).map(f => `<tr>
      <td class="np-time">${hhmmLabel(f.start)}–${hhmmLabel(f.end)}</td>
      <td class="np-sky-pos" title="${f.ra.toFixed(4)}°, ${f.dec.toFixed(4)}°">${SkyPlan.hms(f.ra)}</td><td class="np-sky-pos">${SkyPlan.dms(f.dec)}</td>
      <td>${Math.round(f.alt)}° ${compassDir(f.az)}</td><td title="${f.hole ? "Closes a hole: " : ""}the part of this frame that was never photographed">${f.hole ? "hole" : Math.round(f.fresh * 100) + "%"}</td>
      <td title="Signal to noise after this frame, of the target">${Math.round(f.snr * 100)}%</td></tr>`).join("");
  const n = Math.max(1, p.count), left = p.sky.frames, all = p.sky.all, fmt = (x) => Math.ceil(x).toLocaleString();
  const perFrames = [...new Set([1, n])], su0 = p.made.super, su = su0 && !su0.all ? su0 : null, sups = superTargets();
  const supPick = sups.length ? `<select class="np-sky-super" title="Super targets: frames you placed in the dome (Capture Mode → Super target)">
      <option value="">Whole dome</option><option value="${SUPER_ALL}"${su0 && su0.all && !su0.plan ? " selected" : ""} title="Tonight's dome frames go to every super target in reach; the whole dome when none is">Superframes in the sky</option>${sups.map(t => `<option value="${escapeHtml(t.id)}"${su && su.t.id === t.id ? " selected" : ""}>${escapeHtml(t.name)}</option>`).join("")}</select>` : "";
  const lean = !su0 && _skyPlan.interest ? `<select class="np-sky-lean" title="How hard the dome's frames lean toward nebulae, galaxies and clusters">${SKY_LEAN.map(([k]) =>
      `<option value="${k}"${SKY_LEAN.find(([x]) => x === k)[1] === skyLean() ? " selected" : ""}>${k === "off" ? "no lean" : `${k} lean`}</option>`).join("")}</select>` : "";
  // owner 12-20 named his five ("Orion Superframe", "Galactic Anticenter Superframe", ...): Name gives a frame its own name;
  // what the frame holds (the name it was saved with) stays as `contents`, shown on hover
  const supCtl = su ? `${pick("np-sky-h", SUPER_HOURS, su.t.hours || 1, " h a point")}<button type="button" class="np-sky-name" title="Give this super target its own name">Name</button><button type="button" class="np-sky-del" title="Forget this super target (its frames stay in the dome)">Remove</button>` : "";
  // wind sway (owner 12-20): what auto decided, and the owner's own choice
  const sw = typeof windSwayDeg === "function" ? windSwayDeg() : null;
  const sway = sw ? `<select class="np-sky-sway" title="Swaying branches: the obstruction line is widened sideways (never raised) on windy nights${sw.kmh !== null ? `. Forecast wind tonight up to ${Math.round(sw.kmh)} km/h` : ""}">
      ${WIND_SWAY_CHOICES.map(v => `<option value="${v}"${(v === "auto" ? state.windSway == null || state.windSway === "auto" : state.windSway === v) ? " selected" : ""}>${v === "auto"
        ? `wind auto${sw.auto ? ` (${sw.deg ? `${sw.deg}° sideways` : "off"}${sw.kmh !== null ? `, ${Math.round(sw.kmh)} km/h` : ""})` : ""}` : v === 0 ? "no wind margin" : `${v}° sideways`}</option>`).join("")}</select>` : "";
  const supRows = su0 && su0.all ? su0.rows.map(r => `<tr><td title="${escapeHtml(r.t.contents || r.t.name)}">${escapeHtml(r.t.name)}</td>
      <td title="Share of the frame at 90% of its signal to noise, before and after tonight's panels; in brackets its mean depth (signal to noise as a share of the goal), which moves with every tile">${Math.round(r.before.part * 100)}% → ${Math.round(r.after.part * 100)}% (mean ${Math.round(r.before.snr * 100)}% → ${Math.round(r.after.snr * 100)}%)</td>
      <td>${r.frames || "–"}</td></tr>`).join("") : "";
  const allTable = su0 && su0.all ? `<table class="np-table np-sky-fill"><thead><tr><th title="Each point deepened to ${su0.t.hours} h">Superframe · ${su0.t.hours} h a point</th><th>At depth</th><th>Frames tonight</th></tr></thead><tbody>${supRows}
      ${su0.dome ? `<tr><td colspan="2">Whole dome, where no superframe is in reach</td><td>${su0.dome}</td></tr>` : ""}</tbody></table>` : "";
  host.innerHTML = `<div class="np-sky-head"><span class="np-title">${su ? "Super target" : su0 ? "Superframes" : "Sky dome"}</span>
      ${p.made.frames.length} × ${pick("np-sky-m", SKY_PLAN_MIN, skyPlanMin(), " min")}
      <span class="np-filter np-filter-ircut">IRCUT</span><button type="button" class="np-sky-copy" title="Copy the list with its coordinates">Copy</button></div>
    <div class="np-sky-ctl">${supPick}${lean}${sway}${supCtl}</div>
    ${rows ? `<table class="np-table np-sky-table"><thead><tr><th>When</th><th>RA</th><th>Dec</th><th>Alt</th><th>New</th><th>SNR</th></tr></thead><tbody>${rows}</tbody></table>${
      nF > SKY_FEW ? `<button type="button" class="np-sky-more">${allRows ? "Show the first " + SKY_FEW : `Show all ${nF} frames`}</button>` : ""}`
           : `<div class="np-empty">No frame fits this window. ${escapeHtml(p.made.notes[0] || "")}</div>`}
    ${su ? `<table class="np-table np-sky-fill"><thead><tr><th title="${escapeHtml(su.t.contents || su.t.name)}">${escapeHtml(su.t.name)}</th><th>At depth</th><th>Nights left</th></tr></thead><tbody>
      <tr><td title="${su.after.n.toLocaleString()} sections of the dome">${su.t.w.toFixed(1)}° × ${su.t.h.toFixed(1)}° · ${su.t.hours || 1} h a point</td>
      <td title="Share of the frame at 90% of its signal to noise, before and after tonight's panels">${Math.round(su.before.part * 100)}% → ${Math.round(su.after.part * 100)}%</td>
      <td title="At tonight's pace">${su.nights === 0 ? "done" : isFinite(su.nights) ? `about ${su.nights.toLocaleString()}` : "none tonight"}</td></tr></tbody></table>` : ""}${allTable}
    <table class="np-table np-sky-fill"${su0 ? " hidden" : ""}><thead><tr><th title="${escapeHtml(p.d.name)}: ${(p.d.fovW / 60).toFixed(2)}° × ${(p.d.fovH / 60).toFixed(2)}° a frame">${escapeHtml(p.d.name)}</th><th>Nights</th><th title="At ${Math.round(p.clear * 100)}% clear nights">Time</th></tr></thead><tbody>
      ${perFrames.map(k => `<tr><td>${k} a night · ${fmt(left)} frames left</td><td>${fmt(left / k)}</td><td>${skyPlanSpan(left / k, p.clear)}</td></tr>`).join("")}
      <tr><td title="${fmt(p.sky.area)} square degrees pass through your window above 30°">Done · ${(p.sky.part * 100).toFixed(1)}% of your sky</td><td colspan="2">${fmt(all)} frames in all</td></tr></tbody></table>`;
  const again = () => { const t = _nightPlanState; t.touchedAt = Date.now(); saveState(); renderSkyPlan(host); };
  host.querySelector(".np-sky-m").addEventListener("change", e => { state.skyPlanMin = Number(e.target.value); again(); });
  const on = (cls, ev, f) => { const el = host.querySelector(cls); if (el) el.addEventListener(ev, f); };
  on(".np-sky-super", "change", e => { state.skyPlanSuper = e.target.value; storeSuperTargets(); again(); });
  on(".np-sky-lean", "change", e => { state.skyLean = e.target.value; again(); });
  on(".np-sky-more", "click", () => { state.skyPlanAllRows = !state.skyPlanAllRows; again(); });
  on(".np-sky-sway", "change", e => {                                      // both plans read the line through horizonSnapshot
    const v = e.target.value; state.windSway = v === "auto" ? "auto" : Number(v); _skyPlan.key = "";
    if (typeof renderNightPlan === "function") { try { renderNightPlan(); } catch (err) {} }
    again();
  });
  on(".np-sky-h", "change", e => { if (su) { su.t.hours = Number(e.target.value); storeSuperTargets(); again(); } });
  on(".np-sky-name", "click", e => {                                       // the button becomes a text box: Enter keeps, Esc leaves it
    const b = e.currentTarget, box = document.createElement("input");
    box.type = "text"; box.className = "np-sky-name-box"; box.value = su.t.name; box.maxLength = 60; box.size = Math.min(34, su.t.name.length + 2);
    let done = false;
    const finish = (keep) => {
      if (done) return; done = true;
      const v = box.value.replace(/\s+/g, " ").trim();
      if (keep && v && v !== su.t.name) renameSuperTarget(su.t.id, v); else renderSkyPlan(host);
    };
    box.addEventListener("keydown", k => { if (k.key === "Enter") finish(true); else if (k.key === "Escape") finish(false); });
    box.addEventListener("blur", () => finish(true));
    b.replaceWith(box); box.focus(); box.select();
  });
  on(".np-sky-del", "click", e => {                                        // a second press forgets it; nothing else is deleted
    const b = e.currentTarget;
    if (b.dataset.sure !== "1") { b.dataset.sure = "1"; b.textContent = "Remove?"; setTimeout(() => { if (b.isConnected) { b.dataset.sure = ""; b.textContent = "Remove"; } }, 3000); return; }
    deleteSuperTarget(su.t.id);
  });
  host.querySelector(".np-sky-copy").addEventListener("click", e => {
    const b = e.currentTarget, said = (t) => { b.textContent = t; setTimeout(() => { if (b.isConnected) b.textContent = "Copy"; }, 1200); };
    navigator.clipboard.writeText(skyPlanText(p)).then(() => said("Copied"), () => said("Not copied"));
  });
}

/* Collection's "Sky dome": the sky photographed so far, counted in frames of the chosen telescope, of the whole sphere
 * (owner 2026-12-14: "shows how many frames worth of area (rounded to nearest frame) I have for my telescope and the total
 * amount of frames to fill the entire dome"). Without a ledger the plate solves of the photos say it (data/milestones.json). */
async function renderDomeCell(el) {
  if (!el) return;
  const data = await skyPlanData();
  const area = data && data.area ? data.area
    : await fetch("data/milestones.json", { cache: "no-cache" }).then(r => (r.ok ? r.json() : null)).then(m => (m && m.sky && m.sky.deg2) || 0).catch(() => 0);
  if (!el.isConnected) return;
  const d = currentDevice(), fov = d.fovW * d.fovH / 3600, have = Math.round(area / fov), all = Math.round(41252.96 / fov), pct = 100 * area / 41252.96;
  el.className = "cs-cell" + (typeof openDomeScreen === "function" ? " cs-dome-cell" : "");
  el.title = `${Math.round(area).toLocaleString()} of 41,253 square degrees: ${pct.toFixed(2)}% of the sky, in frames of ${d.name} (${(d.fovW / 60).toFixed(2)}° × ${(d.fovH / 60).toFixed(2)}°)`;
  el.innerHTML = `<div class="cs-row"><span class="cs-icon">◓</span><span class="cs-label">Sky dome</span>
      <span class="cs-count">${have.toLocaleString()}<span class="cs-of">/${all.toLocaleString()} frames</span></span></div>
    <div class="cs-bar"><div class="cs-fill" style="width:${pct.toFixed(1)}%"></div></div><span class="cs-pct">${collectionPct(pct)}</span>`;
  el.hidden = false;
}
