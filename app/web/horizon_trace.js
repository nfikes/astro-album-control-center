// Trace an obstruction profile on a stitched wide-camera panorama.
//
// Owner 2026-12-18: "I'm going to do some shots starting from east and going south direction getting 40 degree alt
// shots. Then we stitch them together and then I draw the line where the obstructions are and we generate a pattern
// from it."
//
// tools/horizon_pano.py stitches the night's wide-camera frames onto an altitude/azimuth grid (zenith up, azimuth
// growing to the right, measured on real frames). Here the observer clicks along the roof or wall edge; the points
// join left to right into a line; the line becomes a NEW obstruction profile in the same layers the + Wall /
// + Ceiling / Window tools write (wall = lowest visible altitude, ceiling = highest, ceiling 0 = nothing visible).
// No dragging: a click adds a point, Undo takes the last one back.
//
// The pure part (lineAt, makeProfile) is tested by experiments/horizon_trace/test_horizon_trace.js.
(function (root) {
  "use strict";

  const r2 = (v) => Math.round(v * 100) / 100;

  /** Linear interpolation of a line (points sorted by x) at x; null outside its ends. */
  function lineAt(pts, x) {
    if (!Array.isArray(pts) || !pts.length) return null;
    if (pts.length === 1) return Math.abs(pts[0].x - x) <= 0.5 ? pts[0].alt : null;
    if (x < pts[0].x - 1e-9 || x > pts[pts.length - 1].x + 1e-9) return null;
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i], b = pts[i + 1];
      if (x >= a.x - 1e-9 && x <= b.x + 1e-9) {
        const t = b.x > a.x ? (x - a.x) / (b.x - a.x) : 0;
        return a.alt + (b.alt - a.alt) * Math.max(0, Math.min(1, t));
      }
    }
    return null;
  }

  /**
   * The traced lines as profile layers, one entry per 1-degree azimuth bucket (bucket b = azimuth [b, b+1)).
   * x is degrees of azimuth from meta.az_start. Conservative inside a bucket: the wall takes the line's HIGHEST
   * point over the bucket, the ceiling its LOWEST. A bucket no line reaches is `rest`: "blocked" (ceiling 0,
   * nothing visible, as the Window tool does outside its span) or "open" (wall 0, ceiling 90).
   */
  function makeProfile(lines, meta, rest) {
    const wallPts = ((lines && lines.wall) || []).slice().sort((a, b) => a.x - b.x);
    const ceilPts = ((lines && lines.ceiling) || []).slice().sort((a, b) => a.x - b.x);
    const blocked = rest !== "open";
    const wall = new Array(360).fill(0);
    const ceiling = new Array(360).fill(blocked ? 0 : 90);
    const start = Number(meta && meta.az_start) || 0;
    let traced = 0;
    for (let b = 0; b < 360; b++) {
      const x0 = (((b - start) % 360) + 360) % 360;
      const xs = [x0, x0 + 0.5, x0 + 1 - 1e-6];          // bucket b is azimuth [b, b+1): its end is not in it
      for (const p of wallPts.concat(ceilPts)) if (p.x > x0 && p.x < x0 + 1) xs.push(p.x);
      const w = xs.map((x) => lineAt(wallPts, x)).filter((v) => v !== null);
      const c = xs.map((x) => lineAt(ceilPts, x)).filter((v) => v !== null);
      if (!w.length && !c.length) continue;
      traced++;
      wall[b] = w.length ? r2(Math.max(0, Math.min(90, Math.max(...w)))) : 0;
      ceiling[b] = c.length ? r2(Math.max(0, Math.min(90, Math.min(...c)))) : 90;
    }
    return { wall, ceiling, traced };
  }

  // ------------------------------------------------------------------ the panel (browser only)
  const ZOOMS = [3, 5, 8, 12];
  const S = {
    sessions: null, sid: "", meta: null, zoom: 5, kind: "wall", rest: "blocked",
    lines: { wall: [], ceiling: [] }, hist: [], busy: "", msg: "", scroll: null, asked: false,
    name: "", refocus: null,          // the panel re-draws on its own (catalog updates): keep the typed name and caret
  };
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const CARD = { 0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW" };

  async function getJSON(url, opts) {
    const r = await fetch(url, Object.assign({ cache: "no-store" }, opts || {}));
    let j = null;
    try { j = await r.json(); } catch (e) { j = null; }
    if (!r.ok || !j || j.ok === false) throw new Error((j && j.error) || `HTTP ${r.status}`);
    return j;
  }

  async function loadSessions(h) {
    S.busy = "Looking for wide-camera photos…"; h.rerender();
    try {
      const j = await getJSON("/horizon-pano/sessions");
      S.sessions = (j.sessions || []).slice().sort((a, b) => (a.night < b.night ? 1 : a.night > b.night ? -1 : 0));
      if (!S.sid && S.sessions.length) S.sid = S.sessions[0].id;
      S.busy = "";
      if (S.sid && (S.sessions.find((s) => s.id === S.sid) || {}).built) await loadMeta(h);
    } catch (e) { S.busy = ""; S.msg = `Could not list the photos: ${e.message}`; }
    h.rerender();
  }

  async function loadMeta(h) {
    try { S.meta = (await getJSON(`/horizon-pano/meta?id=${encodeURIComponent(S.sid)}`)).meta; }
    catch (e) { S.meta = null; }
    h.rerender();
  }

  async function stitch(h) {
    const s = (S.sessions || []).find((x) => x.id === S.sid);
    if (!s) return;
    S.busy = `Stitching ${s.frames} frames…`; S.msg = ""; h.rerender();
    try {
      S.meta = (await getJSON("/horizon-pano/build", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: S.sid }) })).meta;
      s.built = true;
      S.msg = `Stitched ${S.meta.frames} pointings. Click along the edge of what blocks the sky.`;
    } catch (e) { S.msg = `Stitching failed: ${e.message}`; }
    S.busy = ""; h.rerender();
  }

  function svgLayer(m, z, profile) {
    const W = m.az_span * z, H = (m.alt_max - m.alt_min) * z;
    const X = (x) => (x * z).toFixed(1), Y = (alt) => ((m.alt_max - alt) * z).toFixed(1);
    const out = [];
    // what will be saved: shaded blocked sky, per bucket
    const P = makeProfile(S.lines, m, S.rest);
    for (let x = 0; x < m.az_span; x++) {
      const b = Math.floor((m.az_start + x) % 360);
      const w = P.wall[b], c = P.ceiling[b];
      if (c <= m.alt_min + 1e-9 || c <= w) { out.push(`<rect class="hzt-blk" x="${X(x)}" y="0" width="${z}" height="${H}"/>`); continue; }
      if (w > m.alt_min) out.push(`<rect class="hzt-blk" x="${X(x)}" y="${Y(w)}" width="${z}" height="${(H - Number(Y(w))).toFixed(1)}"/>`);
      if (c < m.alt_max) out.push(`<rect class="hzt-blk" x="${X(x)}" y="0" width="${z}" height="${Y(c)}"/>`);
    }
    // grid: every 10 deg, labels every 10 deg of azimuth (cardinals named) and altitude
    for (let a = Math.ceil(m.alt_min / 10) * 10; a <= m.alt_max; a += 10) {
      out.push(`<line class="hzt-grid" x1="0" x2="${W}" y1="${Y(a)}" y2="${Y(a)}"/><text class="hzt-lab" x="3" y="${(Number(Y(a)) - 2).toFixed(1)}">${a}°</text>`);
    }
    for (let x = 0; x <= m.az_span; x++) {
      const az = (m.az_start + x) % 360;
      if (az % 10) continue;
      out.push(`<line class="hzt-grid${az % 45 ? "" : " hzt-grid-card"}" x1="${X(x)}" x2="${X(x)}" y1="0" y2="${H}"/>`
        + `<text class="hzt-lab" x="${(x * z + 3).toFixed(1)}" y="11">${az}°${CARD[az] ? " " + CARD[az] : ""}</text>`);
    }
    // the chosen profile, faint, for comparison
    if (profile && Array.isArray(profile.wall)) {
      const wl = [], cl = [];
      for (let x = 0; x < m.az_span; x++) {
        const b = Math.floor((m.az_start + x) % 360);
        const w = typeof profile.wall[b] === "number" ? profile.wall[b] : 0;
        const c = profile.ceiling && typeof profile.ceiling[b] === "number" ? profile.ceiling[b] : 90;
        wl.push(`${X(x)},${Y(Math.max(m.alt_min, Math.min(m.alt_max, w)))} ${X(x + 1)},${Y(Math.max(m.alt_min, Math.min(m.alt_max, w)))}`);
        cl.push(`${X(x)},${Y(Math.max(m.alt_min, Math.min(m.alt_max, c)))} ${X(x + 1)},${Y(Math.max(m.alt_min, Math.min(m.alt_max, c)))}`);
      }
      out.push(`<polyline class="hzt-old" points="${wl.join(" ")}"/><polyline class="hzt-old" points="${cl.join(" ")}"/>`);
    }
    for (const k of ["wall", "ceiling"]) {
      const pts = S.lines[k];
      if (pts.length > 1) out.push(`<polyline class="hzt-line hzt-${k}" points="${pts.map((p) => `${X(p.x)},${Y(p.alt)}`).join(" ")}"/>`);
      for (const p of pts) out.push(`<circle class="hzt-pt hzt-${k}" cx="${X(p.x)}" cy="${Y(p.alt)}" r="3.5"><title>${((m.az_start + p.x) % 360).toFixed(1)}° az · ${p.alt.toFixed(1)}° alt</title></circle>`);
    }
    return `<svg class="hzt-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${out.join("")}</svg>`;
  }

  function html(ctx) {
    ctx = ctx || {};
    const a = typeof document !== "undefined" ? document.activeElement : null;
    S.refocus = a && a.classList && a.classList.contains("hzt-name") ? [a.selectionStart, a.selectionEnd] : null;
    const ses = S.sessions;
    const opt = (v, cur, label) => `<option value="${esc(v)}"${String(v) === String(cur) ? " selected" : ""}>${esc(label)}</option>`;
    const sesSel = ses && ses.length
      ? `<label>photos <select class="hzt-session">${ses.map((s) => opt(s.id, S.sid, `${s.label || `${s.night} · ${s.folder} · ${s.frames} frames`}${s.built ? " · stitched" : ""}`)).join("")}</select></label>
         <button type="button" class="hzt-stitch"${S.busy ? " disabled" : ""}>${(ses.find((s) => s.id === S.sid) || {}).built ? "Stitch again" : "Stitch"}</button>`
      : ses ? `<span class="hz-wall-note">No wide-camera photos yet. Shoot with the wide camera, press Deposit, then come back.</span>` : "";
    const m = S.meta && S.meta.id === S.sid ? S.meta : null;
    const n = S.lines.wall.length + S.lines.ceiling.length;
    const tools = m ? `
      <label>line <select class="hzt-kind">${opt("wall", S.kind, "wall: blocked BELOW the line")}${opt("ceiling", S.kind, "ceiling: blocked ABOVE the line")}</select></label>
      <label>zoom <select class="hzt-zoom">${ZOOMS.map((z) => opt(z, S.zoom, `${z} px per °`)).join("")}</select></label>
      <button type="button" class="hzt-undo"${S.hist.length ? "" : " disabled"}>Undo point</button>
      <button type="button" class="hzt-clear"${S.lines[S.kind].length ? "" : " disabled"}>Clear ${S.kind} line</button>
      <label>sky outside the lines <select class="hzt-rest">${opt("blocked", S.rest, "blocked")}${opt("open", S.rest, "open")}</select></label>
      <label>name <input class="hzt-name" type="text" maxlength="32" placeholder="Balcony (traced)" value="${esc(S.name)}" /></label>
      <button type="button" class="hzt-save"${n ? "" : " disabled"}>Save as new profile</button>` : "";
    const view = m ? `
      <div class="hzt-view"><div class="hzt-canvas" style="width:${m.az_span * S.zoom}px;height:${(m.alt_max - m.alt_min) * S.zoom}px">
        <img class="hzt-img" src="/horizon-pano/image?id=${encodeURIComponent(S.sid)}&v=${encodeURIComponent(m.built || "")}" alt="" draggable="false" />
        ${svgLayer(m, S.zoom, ctx.profile)}
      </div></div>
      <div class="hz-wall-note">Click along the edge of the roof or wall; points join left to right. Shaded = blocked in the profile you will save; dashed = the chosen profile now. ${S.lines.wall.length} wall · ${S.lines.ceiling.length} ceiling points.</div>` : "";
    return `<div class="hz-wall-form hz-trace">${sesSel}${tools}
      ${S.busy ? `<span class="hzt-busy">${esc(S.busy)}</span>` : ""}${S.msg ? `<span class="hzt-msg">${esc(S.msg)}</span>` : ""}</div>${view}`;
  }

  function wire(panel, h) {
    if (!S.asked) { S.asked = true; loadSessions(h); }
    const q = (s) => panel.querySelector(s);
    q(".hzt-session")?.addEventListener("change", (e) => {
      S.sid = e.target.value; S.meta = null; S.lines = { wall: [], ceiling: [] }; S.hist = []; S.msg = "";
      if ((S.sessions.find((s) => s.id === S.sid) || {}).built) loadMeta(h); else h.rerender();
    });
    q(".hzt-stitch")?.addEventListener("click", () => stitch(h));
    const nameBox = q(".hzt-name");
    if (nameBox) {
      nameBox.addEventListener("input", () => { S.name = nameBox.value; });
      if (S.refocus) { nameBox.focus({ preventScroll: true }); try { nameBox.setSelectionRange(S.refocus[0], S.refocus[1]); } catch (e) { /* ok */ } }
    }
    S.refocus = null;
    q(".hzt-kind")?.addEventListener("change", (e) => { S.kind = e.target.value === "ceiling" ? "ceiling" : "wall"; h.rerender(); });
    q(".hzt-zoom")?.addEventListener("change", (e) => {
      const v = q(".hzt-view"), old = S.zoom;
      S.zoom = Number(e.target.value) || 5;
      if (v) S.scroll = v.scrollLeft * S.zoom / old;
      h.rerender();
    });
    q(".hzt-rest")?.addEventListener("change", (e) => { S.rest = e.target.value === "open" ? "open" : "blocked"; h.rerender(); });
    q(".hzt-undo")?.addEventListener("click", () => {
      const k = S.hist.pop();
      if (k && S.lines[k].length) {
        const last = S.lines[k]._last || [];
        const p = last.pop();
        S.lines[k] = S.lines[k].filter((x) => x !== p);
        S.lines[k]._last = last;
      }
      h.rerender();
    });
    q(".hzt-clear")?.addEventListener("click", () => { S.lines[S.kind] = []; S.hist = S.hist.filter((k) => k !== S.kind); h.rerender(); });
    q(".hzt-save")?.addEventListener("click", () => {
      const name = (q(".hzt-name")?.value || "").trim();
      if (!name) { S.msg = "Type a name for the new profile."; h.rerender(); return; }
      if ((h.names() || []).includes(name)) { S.msg = `“${name}” is taken; profiles are never overwritten. Pick another name.`; h.rerender(); return; }
      const P = makeProfile(S.lines, S.meta, S.rest);
      const s = (S.sessions || []).find((x) => x.id === S.sid) || {};
      const ok = h.save(name, { wall: P.wall, ceiling: P.ceiling, source: `traced on wide-camera photos, ${s.night || ""}` });
      S.msg = ok === true ? `Saved “${name}” (${P.traced}° traced) and chose it.` : `Not saved: ${ok}`;
      h.rerender();
    });
    const v = q(".hzt-view");
    if (v) {
      if (S.scroll !== null) v.scrollLeft = S.scroll;
      v.addEventListener("scroll", () => { S.scroll = v.scrollLeft; });
    }
    q(".hzt-svg")?.addEventListener("click", (e) => {
      const m = S.meta;
      if (!m) return;
      const r = e.currentTarget.getBoundingClientRect();
      const x = Math.round(((e.clientX - r.left) / S.zoom) * 10) / 10;
      const alt = Math.round((m.alt_max - (e.clientY - r.top) / S.zoom) * 10) / 10;
      if (!(x >= 0 && x <= m.az_span && alt >= m.alt_min && alt <= m.alt_max)) return;
      const L = S.lines[S.kind];
      const p = { x, alt };
      const keep = L.filter((o) => Math.abs(o.x - x) >= 0.05);
      keep.push(p);
      keep.sort((a, b) => a.x - b.x);
      keep._last = (L._last || []).filter((o) => keep.includes(o)).concat([p]);
      S.lines[S.kind] = keep;
      S.hist.push(S.kind);
      h.rerender();
    });
  }

  const api = { lineAt, makeProfile, html, wire, _state: S };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HorizonTrace = api;
})(typeof window !== "undefined" ? window : globalThis);
