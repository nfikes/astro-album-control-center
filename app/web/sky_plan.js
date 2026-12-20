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
  function tonight(o) {
    const W = depthMap(o.plan), T = o.plan.target, fr = o.plan.frame, pts = raster(fr), rate = o.plan.rate.IRCUT || [2, 8, 20];
    const subS = o.subS || o.plan.sub_s || 20, arcPx = o.arcPx || o.plan.arc_px || 1.5;
    const rpx = pts.map(([u, v]) => Math.hypot(u, v) / fr.px_deg);              // binned px from the frame centre
    const frames = [], notes = [], sl = Math.sin(o.lat * D2R), cl = Math.cos(o.lat * D2R), E = o.count >= 4 ? enclosed(W) : null;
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
      let best = null, hole = null;
      for (let i = 0; i < CENTRES.length; i++) {
        const v = VEC[i], sa = v[0] * zen[0] + v[1] * zen[1] + v[2] * zen[2];
        if (sa < lo || sa > hi) continue;
        const p = up(v, mid), [ra, dec] = CENTRES[i];
        const pa = up(v, a), pb = up(v, b);
        if (!open(o, p) || !open(o, pa) || !open(o, pb)) continue;
        if (pa.alt > o.altMax || pb.alt > o.altMax) continue;                    // the whole slot under the ceiling, not its middle
        let dim = Math.pow(sa, 1.2);                                             // thicker air and more glow lower down
        if (mv) {
          const sep = Math.acos(Math.max(-1, Math.min(1, v[0] * mv[0] + v[1] * mv[1] + v[2] * mv[2]))) / D2R;
          if (sep < 25 && moon.illum > 0.2) continue;
          dim /= 1 + 3 * moon.illum * moon.illum * Math.sin(moon.alt * D2R) * (1 + 60 / (sep + 20));
        }
        const add = rate[1] * 1.25 * o.minutes * dim, rot = o.mount === "eq" ? 0 : turn(dec, p.alt, p.az, o.lat);
        const cells = footprint(ra, dec, rot, fr, pts);
        const lim = o.mount === "eq" ? Infinity : arcPx / Math.max(1e-12, subS * Math.max(twist(pa), twist(p), twist(pb)));
        let gain = 0, bare = 0, holes = 0, sharp = 0;
        for (let k = 0; k < cells.length; k++) {
          const c = cells[k];
          if (rpx[k] <= lim) { gain += worth(W[c] + add, T) - worth(W[c], T); sharp++; }
          if (!(W[c] > 0)) { bare++; if (E && E[c]) holes++; }
        }
        gain /= cells.length;
        const edge = 1 - bare / cells.length;
        // new sky that touches the old: a little overlap joins them and leaves no gap between
        const c = { score: gain * (edge > 0.03 && edge < 0.2 ? 1.12 : 1), holes: holes / cells.length, gain, ra, dec, alt: p.alt, az: p.az, rot, add, cells, lim,
                    sharp: sharp / cells.length, fresh: bare / cells.length };
        if (!best || c.score > best.score) best = c;
        if (E && n === 0 && c.holes > 0.05 && (!hole || c.holes + 0.2 * c.gain > hole.holes + 0.2 * hole.gain)) hole = c;
      }
      best = hole || best;
      if (!best || best.gain < 0.01) { notes.push("nothing in the window gains anything at this hour"); continue; }
      for (const c of new Set(best.cells.filter((c, k) => rpx[k] <= best.lim))) W[c] += best.add;    // only the sharp part deepens
      frames.push({ start: t, end: t + o.minutes * 60e3, ra: best.ra, dec: best.dec, alt: best.alt, az: best.az, rot: best.rot, hole: best === hole, sharp: best.sharp,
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
    // owner 2026-12-18: frames keep the same clearance from the drawn obstruction as the targets (night_planner.js clearWhy)
    const np = typeof NightPlanner !== "undefined" ? NightPlanner : (typeof window !== "undefined" && window.NightPlanner);
    return !(o.clearDeg > 0 && np && np.clearWhy) || !np.clearWhy(p.alt, p.az, o.horizonAt, o.ceilingAt, o.clearDeg);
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

  const hms = (ra) => { let s = Math.round(((ra % 360) + 360) % 360 * 240); const h = Math.floor(s / 3600); s -= h * 3600; return `${String(h % 24).padStart(2, "0")}h ${String(Math.floor(s / 60)).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`; };
  const dms = (d) => { let s = Math.round(Math.abs(d) * 3600); const g = Math.floor(s / 3600); s -= g * 3600; return `${d < 0 ? "−" : "+"}${String(g).padStart(2, "0")}° ${String(Math.floor(s / 60)).padStart(2, "0")}′ ${String(s % 60).padStart(2, "0")}″`; };

  root.SkyPlan = { centre, patchOf, depthMap, enclosed, footprint, raster, turn, twist: (p, lat) => { curLat = lat; return twist(p); },
                   tonight, whole, hms, dms, worth, SQDEG, PATCHES };
})(typeof window !== "undefined" ? window : globalThis);
if (typeof module !== "undefined") module.exports = globalThis.SkyPlan;

// ── The planner's "Sky dome" panel ─────────────────────────────────────────────────────────────────────────────────────
// Uses app.js's globals: state, saveState, currentDevice, currentNightPlanInput, nightPlanWindow, lstHours, julianDate,
// hhmmLabel, compassDir, escapeHtml.
const _skyPlan = { data: undefined, key: "", made: null, sky: null, skyKey: "" };
// Minutes a frame, and to the next one. The Seestar's own plans run back-to-back slots on a 10-minute grid with the slew
// inside the slot, so frames tile the dome hours with no gap (owner 12-14: "There are some holes in the 2 hours of dome
// aquisition frames"; 2.5-minute moves on the grid left one every fourth frame).
const SKY_PLAN_MIN = [10, 20, 30], SKY_PLAN_MOVE = 0;

// the frames that fit the hours the plan keeps for the dome (app.js nightDomeHours)
function skyPlanCount(hours) { return Math.max(0, Math.floor((hours * 60 + SKY_PLAN_MOVE + 1e-6) / (skyPlanMin() + SKY_PLAN_MOVE))); }
function skyPlanMin() { return SKY_PLAN_MIN.includes(Number(state.skyPlanMin)) ? Number(state.skyPlanMin) : 10; }

async function skyPlanData() {
  if (_skyPlan.data !== undefined) return _skyPlan.data;
  _skyPlan.data = await fetch(`data/sky_plan.json?t=${Date.now()}`, { cache: "no-store" }).then(r => (r.ok ? r.json() : null)).catch(() => null);
  return _skyPlan.data;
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
  const wins = win.windows || [{ start: win.start, end: win.end }];
  const count = wins.reduce((n, w) => n + skyPlanCount((w.end - w.start) / 3600e3), 0);
  const s = skyPlanInput(data), altMin = Math.max(30, inp.opts.altMin);
  const altMax = s.d.mount === "eq" ? inp.opts.altMax : Math.min(inp.opts.altMax, DOME_ALTAZ_MAX);
  const base = { plan: s.plan, lat: state.lat, altMin, altMax, horizonAt: inp.horizonAt, ceilingAt: inp.ceilingAt, clearDeg: inp.opts.clearDeg || 0 };
  const key = [state.lat, state.lon, wins.map((w) => `${w.start}-${w.end}`).join(","), count, skyPlanMin(), s.d.key, s.d.fovW, state.horizonActive || "", altMax, base.clearDeg, data ? data.made : ""].join("|");
  if (key !== _skyPlan.key) {
    _skyPlan.key = key;
    _skyPlan.made = SkyPlan.tonight({ ...base, start: win.start, end: win.end, windows: wins, count, minutes: skyPlanMin(), move: SKY_PLAN_MOVE,
                                      lst: (d) => lstHours(julianDate(d), state.lon) * 15, moon: inp.moon, cloudAt: inp.cloudAt, mount: s.d.mount });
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

async function renderSkyPlan(host) {
  if (!host) return;
  const data = await skyPlanData();
  if (!host.isConnected) return;
  const p = skyPlanMake(data);
  if (!p) { host.innerHTML = ""; return; }
  const pick = (cls, list, v, unit) => `<select class="${cls}">${list.map(n => `<option value="${n}"${n === v ? " selected" : ""}>${n}${unit}</option>`).join("")}</select>`;
  const rows = p.made.frames.map(f => `<tr>
      <td class="np-time">${hhmmLabel(f.start)}–${hhmmLabel(f.end)}</td>
      <td class="np-sky-pos" title="${f.ra.toFixed(4)}°, ${f.dec.toFixed(4)}°">${SkyPlan.hms(f.ra)}</td><td class="np-sky-pos">${SkyPlan.dms(f.dec)}</td>
      <td>${Math.round(f.alt)}° ${compassDir(f.az)}</td><td title="${f.hole ? "Closes a hole: " : ""}the part of this frame that was never photographed">${f.hole ? "hole" : Math.round(f.fresh * 100) + "%"}</td>
      <td title="Signal to noise after this frame, of the target">${Math.round(f.snr * 100)}%</td></tr>`).join("");
  const n = Math.max(1, p.count), left = p.sky.frames, all = p.sky.all, fmt = (x) => Math.ceil(x).toLocaleString();
  const perFrames = [...new Set([1, n])];
  host.innerHTML = `<div class="np-sky-head"><span class="np-title">Sky dome</span>
      ${p.made.frames.length} × ${pick("np-sky-m", SKY_PLAN_MIN, skyPlanMin(), " min")}
      <span class="np-filter np-filter-ircut">IRCUT</span><button type="button" class="np-sky-copy" title="Copy the list with its coordinates">Copy</button></div>
    ${rows ? `<table class="np-table np-sky-table"><thead><tr><th>When</th><th>RA</th><th>Dec</th><th>Alt</th><th>New</th><th>SNR</th></tr></thead><tbody>${rows}</tbody></table>`
           : `<div class="np-empty">No frame fits this window. ${escapeHtml(p.made.notes[0] || "")}</div>`}
    <table class="np-table np-sky-fill"><thead><tr><th title="${escapeHtml(p.d.name)}: ${(p.d.fovW / 60).toFixed(2)}° × ${(p.d.fovH / 60).toFixed(2)}° a frame">${escapeHtml(p.d.name)}</th><th>Nights</th><th title="At ${Math.round(p.clear * 100)}% clear nights">Time</th></tr></thead><tbody>
      ${perFrames.map(k => `<tr><td>${k} a night · ${fmt(left)} frames left</td><td>${fmt(left / k)}</td><td>${skyPlanSpan(left / k, p.clear)}</td></tr>`).join("")}
      <tr><td title="${fmt(p.sky.area)} square degrees pass through your window above 30°">Done · ${(p.sky.part * 100).toFixed(1)}% of your sky</td><td colspan="2">${fmt(all)} frames in all</td></tr></tbody></table>`;
  const again = () => { const t = _nightPlanState; t.touchedAt = Date.now(); saveState(); renderSkyPlan(host); };
  host.querySelector(".np-sky-m").addEventListener("change", e => { state.skyPlanMin = Number(e.target.value); again(); });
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
