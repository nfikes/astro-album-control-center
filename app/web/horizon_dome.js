// Obstruction Dome: a miniature sky dome of the stitched wide-camera photos, on which the observer clicks an
// elevation line that becomes a NEW obstruction profile.
//
// Owner 2026-12-18: "make an APP with a miniature sky dome with those 8 images and then I can draw an elevation line
// for the obstruction pattern" (eight shots N..NW, "each of those were taken at an elevation angle of 40 degrees").
//
// Owner 12-18: "I expected a 3D dome, I think it is how the images are projected that is wrong." Every view now
// projects EACH photo from the dome's centre on the GPU (a pinhole camera at its bearing and altitude, the Seestar S30
// Pro wide lens 32.13 x 54.22 deg), with the lens numbers (width, altitude, roll, barrel distortion) editable live and
// shared by all photos (the mount aims them robotically). Sessions without photos (stash FITS) fall back to
// tools/horizon_pano.py's stitched strip. The photos and lens come from /data/horizon_pano/index.json ("photos").
// Three views of the same sky:
//   * "inside the dome (3D)": you stand inside the dome (drag to look around; the wheel walks you to the centre, where
//     the photos were taken from, then zooms; back out it widens and steps you back);
//   * "mini dome from above": the album's dial projection (north up, east right, rim 0 deg, centre 90 deg).
// A click (not a drag) adds a point; points join by azimuth, all the way round through north when chosen. The profile
// uses the album's layers (wall = lowest visible altitude, ceiling = highest, ceiling 0 = nothing visible), and is
// saved as "pattern:<name>" through the album's /horizon-profile, which the album reads at its next start. A name
// that exists is refused: profiles are never overwritten.
//
// Pure part (lineAtAz, domeProfile) is tested by experiments/horizon_trace/test_horizon_dome.js.
(function (root) {
  "use strict";
  const D2R = Math.PI / 180;
  const r2 = (v) => Math.round(v * 100) / 100;
  const norm = (a) => ((a % 360) + 360) % 360;

  /** Altitude of a line (points sorted by az) at azimuth az; null where it does not reach. `round` joins the last
   *  point back to the first through north. */
  function lineAtAz(pts, az, round) {
    if (!Array.isArray(pts) || !pts.length) return null;
    const a = norm(az);
    if (pts.length === 1) return Math.min(Math.abs(pts[0].az - a), 360 - Math.abs(pts[0].az - a)) <= 0.5 ? pts[0].alt : null;
    for (let i = 0; i + 1 < pts.length; i++) {
      const p = pts[i], q = pts[i + 1];
      if (a >= p.az - 1e-9 && a <= q.az + 1e-9) {
        const t = q.az > p.az ? (a - p.az) / (q.az - p.az) : 0;
        return p.alt + (q.alt - p.alt) * Math.max(0, Math.min(1, t));
      }
    }
    if (!round) return null;
    const p = pts[pts.length - 1], q = pts[0];
    const span = q.az + 360 - p.az;
    const off = a >= p.az ? a - p.az : a + 360 - p.az;
    const t = span > 0 ? off / span : 0;
    return p.alt + (q.alt - p.alt) * Math.max(0, Math.min(1, t));
  }

  /** Profile layers per 1-degree bucket (b = azimuth [b, b+1)). The wall takes the line's HIGHEST point over the
   *  bucket, the ceiling its LOWEST; a bucket no line reaches is `rest` ("blocked": ceiling 0; "open"). */
  function domeProfile(lines, round, rest) {
    const sorted = (k) => ((lines && lines[k]) || []).slice().sort((a, b) => a.az - b.az);
    const W = sorted("wall"), C = sorted("ceiling");
    const blocked = rest !== "open";
    const wall = new Array(360).fill(0), ceiling = new Array(360).fill(blocked ? 0 : 90);
    let traced = 0;
    for (let b = 0; b < 360; b++) {
      const xs = [b, b + 0.5, b + 1 - 1e-6];
      for (const p of W.concat(C)) if (p.az > b && p.az < b + 1) xs.push(p.az);
      const w = xs.map((x) => lineAtAz(W, x, round)).filter((v) => v !== null);
      const c = xs.map((x) => lineAtAz(C, x, round)).filter((v) => v !== null);
      if (!w.length && !c.length) continue;
      traced++;
      wall[b] = w.length ? r2(Math.max(0, Math.min(90, Math.max(...w)))) : 0;
      ceiling[b] = c.length ? r2(Math.max(0, Math.min(90, Math.min(...c)))) : 90;
    }
    return { wall, ceiling, traced };
  }

  if (typeof module !== "undefined" && module.exports) { module.exports = { lineAtAz, domeProfile }; return; }

  // ================================================================== the page
  const $ = (id) => document.getElementById(id);
  const CARD = { 0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW" };
  const MAX_PH = 24;                     // photos one dome can project (owner 12-18 is adding 8 more frames E to S)
  // inside the dome (owner 12-18: "I'm not inside the dome I'm looking from the outside"): the eye stands `back` (dome
  // radii) behind the centre along the look direction; back 0 is the centre, where the photos were taken from
  const VIEW0 = { yaw: 180, pitch: 30, fov: 100, back: 0.55 };
  const S = {
    panos: [], pano: null, ready: false,
    view: "inside", ...VIEW0, zoom: 1, panX: 0, panY: 0,
    photos: [], rects: [], proj: null, projDef: null, mix: "blend",
    kind: "wall", round: true, rest: "blocked", lines: { wall: [], ceiling: [] }, hist: [],
    patterns: {}, compare: "", drag: null,
  };
  const ov = $("ov"), gl = $("gl"), stage = $("stage");
  const ctx = ov.getContext("2d");
  const say = (t) => { $("msg").textContent = t || ""; };

  // ---------------- vector helpers
  const dirOf = (az, alt) => [Math.cos(alt * D2R) * Math.sin(az * D2R), Math.cos(alt * D2R) * Math.cos(az * D2R), Math.sin(alt * D2R)];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
  const azalt = (d) => ({ az: norm(Math.atan2(d[0], d[1]) / D2R), alt: Math.asin(Math.max(-1, Math.min(1, d[2]))) / D2R });

  /** A photo's camera (same model as tools/horizon_align.py and horizon_pano.frame_map): forward at (az, alt), right =
   *  horizontal toward growing azimuth, up toward the zenith; roll turns right/up about forward. */
  function basisOf(az, alt, roll) {
    const a = az * D2R, e = alt * D2R, r = roll * D2R;
    const f = [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
    const r0 = [Math.cos(a), -Math.sin(a), 0];
    const u0 = [-Math.sin(a) * Math.sin(e), -Math.cos(a) * Math.sin(e), Math.cos(e)];
    return { f, r: r0.map((v, i) => Math.cos(r) * v + Math.sin(r) * u0[i]), u: r0.map((v, i) => -Math.sin(r) * v + Math.cos(r) * u0[i]) };
  }

  // ---------------- the views' cameras
  function camera() {                                   // inside the dome: the eye C, looking along f
    const b = basisOf(S.yaw, S.pitch, 0);
    return { C: b.f.map((v) => -S.back * v), f: b.f, r: b.r, u: b.u, t: Math.tan(S.fov * D2R / 2) };
  }
  function size() { return { w: ov.width, h: ov.height, dpr: window.devicePixelRatio || 1 }; }
  // the dial from above: panned by S.panX/panY (CSS px) and zoomed by S.zoom (owner 12-18: "I need to be able to pan around to see")
  function disc() { const { w, h, dpr } = size(); return { cx: w / 2 + S.panX * dpr, cy: h / 2 + S.panY * dpr, R: (Math.min(w, h) / 2 - 34 * dpr) * S.zoom }; }

  /** Screen (canvas px) of the dome's point in a sky direction, or null (behind the eye / off the dial) */
  function project(az, alt) {
    const { w, h } = size();
    if (S.view === "above") {
      const { cx, cy, R } = disc();
      const r = R * (1 - Math.max(0, Math.min(90, alt)) / 90);
      return [cx + r * Math.sin(az * D2R), cy - r * Math.cos(az * D2R)];
    }
    const c = camera(), v = sub(dirOf(az, alt), c.C), z = dot(v, c.f);
    if (z <= 0.02) return null;
    return [w / 2 + (dot(v, c.r) / z / c.t) * (h / 2), h / 2 - (dot(v, c.u) / z / c.t) * (h / 2)];
  }
  /** Sky direction (az, alt) under a canvas pixel, or null */
  function unproject(x, y) {
    const { w, h } = size();
    if (S.view === "above") {
      const { cx, cy, R } = disc();
      const dx = x - cx, dy = y - cy, r = Math.hypot(dx, dy);
      if (r > R) return null;
      return { az: norm(Math.atan2(dx, -dy) / D2R), alt: 90 * (1 - r / R) };
    }
    // the ray from the eye meets the dome's inside where |C + tD| = 1 (the eye is inside, so one crossing ahead)
    const c = camera(), px = ((x - w / 2) / (h / 2)) * c.t, py = (-(y - h / 2) / (h / 2)) * c.t;
    const D = unit([c.f[0] + px * c.r[0] + py * c.u[0], c.f[1] + px * c.r[1] + py * c.u[1], c.f[2] + px * c.r[2] + py * c.u[2]]);
    const b = dot(c.C, D), t = -b + Math.sqrt(Math.max(0, b * b - (dot(c.C, c.C) - 1)));
    return azalt([c.C[0] + t * D[0], c.C[1] + t * D[1], c.C[2] + t * D[2]]);
  }

  // ---------------- WebGL: every view colours a sky direction the same way (each photo projected from the centre)
  const SKY_FS = `precision highp float;
    uniform sampler2D pano; uniform sampler2D prof; uniform sampler2D atlas;
    uniform vec4 pm; uniform float hasPano; uniform int nPh;
    uniform vec3 PF[${MAX_PH}]; uniform vec3 PR[${MAX_PH}]; uniform vec3 PU[${MAX_PH}]; uniform vec4 PA[${MAX_PH}];
    uniform vec2 ht; uniform float k1; uniform float mixNear;
    vec3 skyColor(vec3 d) {
      float alt = degrees(asin(clamp(d.z, -1.0, 1.0)));
      float az = mod(degrees(atan(d.x, d.y)) + 360.0, 360.0);
      vec3 c = alt < 0.0 ? vec3(0.08, 0.095, 0.08) : vec3(0.047, 0.063, 0.133);
      if (nPh > 0) {
        vec3 acc = vec3(0.0); float ws = 0.0; float best = -1.0; vec3 bc = vec3(0.0);
        for (int i = 0; i < ${MAX_PH}; i++) {
          if (i >= nPh) break;
          float z = dot(d, PF[i]);
          if (z > 0.05) {
            vec2 t = vec2(dot(d, PR[i]), dot(d, PU[i])) / z;      // ideal pinhole (gnomonic) coordinates
            t *= 1.0 + k1 * dot(t, t);                             // lens distortion onto the sensor
            vec2 q = t / ht;                                       // -1..1 across the photo
            if (abs(q.x) < 1.0 && abs(q.y) < 1.0) {
              float edge = min(1.0 - abs(q.x), 1.0 - abs(q.y));
              float w = clamp(edge * 25.0, 0.0, 1.0);
              vec3 s = texture2D(atlas, vec2(PA[i].x + (q.x * 0.5 + 0.5) * PA[i].z, PA[i].y + (0.5 - q.y * 0.5) * PA[i].w)).rgb;
              acc += s * w; ws += w;
              if (edge > best) { best = edge; bc = s; }
            }
          }
        }
        if (ws > 0.0) c = mixNear > 0.5 ? bc : acc / ws;
      } else if (hasPano > 0.5) {
        float x = mod(az - pm.x + 360.0, 360.0) / pm.y;
        float y = (pm.w - alt) / (pm.w - pm.z);
        if (x <= 1.0 && y >= 0.0 && y <= 1.0) c = texture2D(pano, vec2(x, y)).rgb;
      }
      vec4 L = texture2D(prof, vec2((floor(az) + 0.5) / 360.0, 0.5));
      float wa = L.r * 90.0, ca = L.g * 90.0;
      if (alt >= 0.0 && (alt < wa || alt > ca || ca <= wa)) c = mix(c, vec3(1.0, 0.25, 0.25), 0.28);
      return c;
    }`;
  let G = null;
  function glInit() {
    const g = gl.getContext("webgl", { preserveDrawingBuffer: true, antialias: true });
    if (!g) return null;
    const sh = (type, src) => { const s = g.createShader(type); g.shaderSource(s, src); g.compileShader(s);
      if (!g.getShaderParameter(s, g.COMPILE_STATUS)) console.error(g.getShaderInfoLog(s)); return s; };
    const prog = (vs, fs, names) => {
      const pr = g.createProgram();
      g.attachShader(pr, sh(g.VERTEX_SHADER, vs)); g.attachShader(pr, sh(g.FRAGMENT_SHADER, fs)); g.linkProgram(pr);
      if (!g.getProgramParameter(pr, g.LINK_STATUS)) { console.error(g.getProgramInfoLog(pr)); return null; }
      const U = {};
      for (const n of names.concat(["pano", "prof", "atlas", "pm", "hasPano", "nPh", "PF", "PR", "PU", "PA", "ht", "k1", "mixNear"])) U[n] = g.getUniformLocation(pr, n);
      return { pr, U, pos: g.getAttribLocation(pr, "p") };
    };
    // screen pass: "look around" (a ray per pixel) and the dial from above (az/alt per pixel)
    const A = prog("attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }", SKY_FS + `
      uniform vec2 res; uniform int mode; uniform vec3 f; uniform vec3 r; uniform vec3 u; uniform float t; uniform vec3 dial;
      void main(){
        vec3 d;
        if (mode == 0) { vec2 q = (gl_FragCoord.xy - 0.5 * res) / (0.5 * res.y) * t; d = normalize(f + q.x * r + q.y * u); }
        else {
          vec2 p = gl_FragCoord.xy - dial.xy; float rr = length(p);
          if (rr > dial.z) { gl_FragColor = vec4(0.039, 0.051, 0.102, 1.0); return; }
          float al = radians(90.0 * (1.0 - rr / dial.z)), az = atan(p.x, p.y);
          d = vec3(cos(al) * sin(az), cos(al) * cos(az), sin(al));
        }
        gl_FragColor = vec4(skyColor(d), 1.0);
      }`, ["res", "mode", "f", "r", "u", "t", "dial"]);
    // inside the dome: the whole sphere's inside face seen from the eye
    const B = prog(`attribute vec3 p; uniform vec3 C; uniform vec3 Fw; uniform vec3 Rt; uniform vec3 Up; uniform float th; uniform float asp;
      varying vec3 vp;
      void main(){ vec3 v = p - C; float z = dot(v, Fw); vp = p;
        float n = 0.05, fa = 40.0;
        gl_Position = vec4(dot(v, Rt) / (th * asp), dot(v, Up) / th, (fa + n) / (fa - n) * z - 2.0 * fa * n / (fa - n), z); }`,
      SKY_FS + `
      varying vec3 vp; uniform vec3 C;
      void main(){
        if (dot(vp - C, vp) < 0.0) discard;
        vec3 d = normalize(vp);
        gl_FragColor = vec4(skyColor(d), 1.0);
      }`, ["C", "Fw", "Rt", "Up", "th", "asp"]);
    if (!A || !B) return null;
    const quad = g.createBuffer();
    g.bindBuffer(g.ARRAY_BUFFER, quad);
    g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), g.STATIC_DRAW);
    // sphere mesh, azimuth every 3 deg, altitude -20..90 every 2.5 deg
    const V = [], I = [], NA = 120, alts = [];
    for (let a = -90; a <= 90 + 1e-9; a += 2.5) alts.push(a);
    for (const a of alts) for (let k = 0; k <= NA; k++) V.push(...dirOf(k * 360 / NA, a));
    for (let j = 0; j + 1 < alts.length; j++) for (let k = 0; k < NA; k++) {
      const i0 = j * (NA + 1) + k, i1 = i0 + NA + 1;
      I.push(i0, i0 + 1, i1, i0 + 1, i1 + 1, i1);
    }
    const mesh = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, mesh); g.bufferData(g.ARRAY_BUFFER, new Float32Array(V), g.STATIC_DRAW);
    const idx = g.createBuffer(); g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, idx); g.bufferData(g.ELEMENT_ARRAY_BUFFER, new Uint16Array(I), g.STATIC_DRAW);
    const tex = (unit) => { const x = g.createTexture(); g.activeTexture(g.TEXTURE0 + unit); g.bindTexture(g.TEXTURE_2D, x);
      for (const [k, v] of [[g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR], [g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE]]) g.texParameteri(g.TEXTURE_2D, k, v);
      g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 1, 1, 0, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
      return x; };
    return { g, A, B, quad, mesh, idx, nIdx: I.length, panoTex: tex(0), profTex: tex(1), atlasTex: tex(2), maxTex: g.getParameter(g.MAX_TEXTURE_SIZE) };
  }
  function glImage(texture, unitNo, img) {
    if (!G) return;
    const g = G.g;
    g.activeTexture(g.TEXTURE0 + unitNo); g.bindTexture(g.TEXTURE_2D, texture);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, img);
  }
  function glProfile(P) {
    const g = G.g, a = new Uint8Array(360 * 4);
    for (let b = 0; b < 360; b++) { a[b * 4] = Math.round(P.wall[b] / 90 * 255); a[b * 4 + 1] = Math.round(P.ceiling[b] / 90 * 255); a[b * 4 + 3] = 255; }
    g.activeTexture(g.TEXTURE1); g.bindTexture(g.TEXTURE_2D, G.profTex);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 360, 1, 0, g.RGBA, g.UNSIGNED_BYTE, a);
  }
  /** each photo's camera from the shared lens numbers (S.proj) */
  function photoCams() {
    const ph = S.photos.slice(0, MAX_PH), P = S.proj;
    const F = new Float32Array(MAX_PH * 3), R = new Float32Array(MAX_PH * 3), U = new Float32Array(MAX_PH * 3), A = new Float32Array(MAX_PH * 4);
    if (!ph.length || !P) return { n: 0, F, R, U, A, ht: [1, 1] };
    const dAlt = P.alt - ph[0].alt;
    ph.forEach((p, i) => {
      const b = basisOf(p.az, p.alt + dAlt, P.roll + (p.roll || 0));      // each photo's own solved roll
      F.set(b.f, i * 3); R.set(b.r, i * 3); U.set(b.u, i * 3); A.set(S.rects[i] || [0, 0, 0, 0], i * 4);
    });
    const tw = Math.tan(P.lensW / 2 * D2R);
    return { n: ph.length, F, R, U, A, ht: [tw, tw * ph[0].h / ph[0].w] };
  }
  function setCommon(P) {
    const g = G.g, U = P.U, m = S.pano || { az_start: 0, az_span: 360, alt_min: 0, alt_max: 90 }, c = photoCams();
    g.uniform1i(U.pano, 0); g.uniform1i(U.prof, 1); g.uniform1i(U.atlas, 2);
    g.uniform4f(U.pm, m.az_start, m.az_span, m.alt_min, m.alt_max);
    g.uniform1f(U.hasPano, S.pano && !S.photos.length ? 1 : 0);
    g.uniform1i(U.nPh, c.n);
    g.uniform3fv(U.PF, c.F); g.uniform3fv(U.PR, c.R); g.uniform3fv(U.PU, c.U); g.uniform4fv(U.PA, c.A);
    g.uniform2f(U.ht, c.ht[0], c.ht[1]);
    g.uniform1f(U.k1, S.proj ? -S.proj.barrel : 0);      // barrel > 0: the edges are squeezed onto the sensor
    g.uniform1f(U.mixNear, S.mix === "near" ? 1 : 0);
  }
  function renderGL(Prof) {
    const g = G.g;
    glProfile(Prof);
    g.viewport(0, 0, gl.width, gl.height);
    g.clearColor(0.039, 0.051, 0.102, 1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
    if (S.view === "inside") {
      const P = G.B, o = camera();
      g.useProgram(P.pr); setCommon(P);
      g.uniform3fv(P.U.C, o.C); g.uniform3fv(P.U.Fw, o.f); g.uniform3fv(P.U.Rt, o.r); g.uniform3fv(P.U.Up, o.u);
      g.uniform1f(P.U.th, o.t); g.uniform1f(P.U.asp, gl.width / gl.height);
      g.enable(g.DEPTH_TEST);
      g.bindBuffer(g.ARRAY_BUFFER, G.mesh); g.enableVertexAttribArray(P.pos); g.vertexAttribPointer(P.pos, 3, g.FLOAT, false, 0, 0);
      g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, G.idx);
      g.drawElements(g.TRIANGLES, G.nIdx, g.UNSIGNED_SHORT, 0);
      g.disable(g.DEPTH_TEST);
      return;
    }
    const P = G.A;
    g.useProgram(P.pr); setCommon(P);
    g.uniform2f(P.U.res, gl.width, gl.height);
    const d = disc();
    g.uniform1i(P.U.mode, 1);
    g.uniform3f(P.U.dial, d.cx, gl.height - d.cy, d.R);
    g.bindBuffer(g.ARRAY_BUFFER, G.quad); g.enableVertexAttribArray(P.pos); g.vertexAttribPointer(P.pos, 2, g.FLOAT, false, 0, 0);
    g.drawArrays(g.TRIANGLE_STRIP, 0, 4);
  }

  // ---------------- drawing
  function polyline(pts, style, width, dash, side) {
    ctx.save();
    ctx.strokeStyle = style; ctx.lineWidth = width; ctx.setLineDash(dash || []);
    ctx.beginPath();
    let pen = false;
    for (const [az, alt] of pts) {
      const s = project(az, alt, side);
      if (!s) { pen = false; continue; }
      if (pen) ctx.lineTo(s[0], s[1]); else ctx.moveTo(s[0], s[1]);
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
  }
  function lineSamples(pts) {
    if (!pts.length) return [];
    const out = [];
    const a0 = pts[0].az, a1 = S.round && pts.length > 1 ? pts[0].az + 360 : pts[pts.length - 1].az;
    for (let a = a0; a <= a1 + 1e-9; a += 0.5) { const v = lineAtAz(pts, a, S.round); if (v !== null) out.push([norm(a), v]); }
    return out;
  }
  function draw() {
    const { w, h, dpr } = size();
    // no shading until the first point: "blocked" outside the lines would otherwise tint the whole dome red
    const any = S.lines.wall.length + S.lines.ceiling.length > 0;
    const P = any ? domeProfile(S.lines, S.round, S.rest) : { wall: new Array(360).fill(0), ceiling: new Array(360).fill(90), traced: 0 };
    ctx.clearRect(0, 0, w, h);
    if (G) renderGL(P);
    const sides = ["far"];
    // grid: the cut-away near shell faint
    for (const side of sides) {
      const k = side === "near" ? 0.35 : 1;
      for (let a = 0; a <= 80; a += 10) {
        const pts = []; for (let z = 0; z <= 360; z += 2) pts.push([z, a]);
        polyline(pts, a === 0 ? `rgba(255,255,255,${0.55 * k})` : `rgba(255,255,255,${0.18 * k})`, dpr, null, side);
      }
      for (let z = 0; z < 360; z += 15) {
        const pts = []; for (let a = 0; a <= 90; a += 2) pts.push([z, a]);
        polyline(pts, z % 45 ? `rgba(255,255,255,${0.12 * k})` : `rgba(255,255,255,${0.35 * k})`, dpr, null, side);
      }
    }
    ctx.font = `${11 * dpr}px Segoe UI, sans-serif`;
    ctx.strokeStyle = "#000"; ctx.lineWidth = 3 * dpr;
    const label = (txt, az, alt, side) => { const s = project(az, alt, side); if (s) { ctx.strokeText(txt, s[0] + 3 * dpr, s[1] - 3 * dpr); ctx.fillText(txt, s[0] + 3 * dpr, s[1] - 3 * dpr); } };
    for (const side of sides) {
      ctx.fillStyle = side === "near" ? "rgba(255,255,255,0.45)" : "rgba(255,255,255,0.9)";
      for (let z = 0; z < 360; z += 45) label(`${CARD[z]} ${z}°`, z, S.view === "above" ? -6 : 1.5, side);
      if (side === "far") for (let a = 10; a <= 80; a += 10) for (const z of S.view === "above" ? [0] : [0, 90, 180, 270]) label(`${a}°`, z + 1, a, side);
    }
    // the profile to compare with
    const cmp = S.compare && S.patterns[S.compare];
    if (cmp) {
      const wl = [], cl = [];
      for (let b = 0; b < 360; b++) { wl.push([b, Number(cmp.wall?.[b]) || 0], [b + 1, Number(cmp.wall?.[b]) || 0]); const c = cmp.ceiling?.[b]; cl.push([b, typeof c === "number" ? c : 90], [b + 1, typeof c === "number" ? c : 90]); }
      polyline(wl, "rgba(255,255,255,0.8)", 1.2 * dpr, [5 * dpr, 4 * dpr]);
      polyline(cl, "rgba(255,255,255,0.8)", 1.2 * dpr, [5 * dpr, 4 * dpr]);
    }
    // the lines being traced
    for (const [k, col] of [["wall", "#ff6b6b"], ["ceiling", "#ffb347"]]) {
      polyline(lineSamples(S.lines[k]), col, 2.2 * dpr);
      for (const p of S.lines[k]) {
        const s = project(p.az, p.alt);
        if (!s) continue;
        ctx.beginPath(); ctx.arc(s[0], s[1], 4 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 1 * dpr; ctx.strokeStyle = "#000"; ctx.stroke();
      }
    }
    const n = S.lines.wall.length + S.lines.ceiling.length;
    $("save").disabled = !n;
    $("undo").disabled = !S.hist.length;
    $("clear").disabled = !S.lines[S.kind].length;
    $("count").textContent = ` · ${S.lines.wall.length} wall, ${S.lines.ceiling.length} ceiling points · ${P.traced}° traced`;
  }

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    for (const c of [ov, gl]) { c.width = Math.max(50, Math.round(stage.clientWidth * dpr)); c.height = Math.max(50, Math.round(stage.clientHeight * dpr)); }
    clampPan();
    draw();
  }

  // ---------------- the lens numbers (shared by every photo: the mount aims them robotically)
  // placed photos (tools/horizon_place.py) get their own key: lens tweaks saved against the named bearings would shift them
  const projKey = () => `hzdome.proj.${S.pano && S.pano.id}${S.photos.some((p) => "roll" in p) ? ".placed" : ""}`;
  function showProj() {
    const P = S.proj, on = !!(P && S.photos.length);
    $("projbox").hidden = !on;
    if (!on) return;
    $("lensw").value = String(P.lensW); $("palt").value = String(P.alt); $("proll").value = String(P.roll); $("pbarrel").value = String(P.barrel);
    $("lensh").textContent = (2 * Math.atan(Math.tan(P.lensW / 2 * D2R) * S.photos[0].h / S.photos[0].w) / D2R).toFixed(2);
  }
  function setProj(k, v) {
    if (!S.proj || !Number.isFinite(v)) return;
    const lim = { lensW: [5, 150], alt: [-10, 90], roll: [-45, 45], barrel: [-0.6, 0.6] }[k];
    S.proj[k] = Math.max(lim[0], Math.min(lim[1], v));
    try { localStorage.setItem(projKey(), JSON.stringify(S.proj)); } catch (e) { /* private mode */ }
    $("lensh").textContent = (2 * Math.atan(Math.tan(S.proj.lensW / 2 * D2R) * S.photos[0].h / S.photos[0].w) / D2R).toFixed(2);
    draw();
  }

  // ---------------- data
  async function loadPanos() {
    try {
      const r = await fetch(`/data/horizon_pano/index.json?t=${Date.now()}`, { cache: "no-store" });   // a fresh URL: no worker cache can answer it
      S.panos = r.ok ? await r.json() : [];
    } catch (e) { S.panos = []; }
    S.panos.sort((a, b) => String(b.built || "").localeCompare(String(a.built || "")));
    $("pano").innerHTML = S.panos.length ? S.panos.map((p, i) => `<option value="${i}">${esc(p.label || p.id)}</option>`).join("")
      : `<option>none yet</option>`;
    if (!S.panos.length) { say("No stitched photos yet: run tools/horizon_pano.py --photos <folder> (or the album's 📷 Trace from photos → Stitch)."); return; }
    await choosePano(0);
  }
  const loadImg = (src) => new Promise((done) => { const im = new Image(); im.onload = () => done(im); im.onerror = () => done(null); im.src = src; });
  async function choosePano(i) {
    const m = S.panos[i];
    S.ready = false;
    const photos = Array.isArray(m.photos) ? m.photos.slice(0, MAX_PH) : [];
    if (photos.length) {
      say(`Loading ${photos.length} photos…`);
      const imgs = await Promise.all(photos.map((p) => loadImg(`${p.src}?v=${encodeURIComponent(m.built || "")}`)));
      const ok = photos.filter((p, k) => imgs[k]), im = imgs.filter(Boolean);
      // one atlas: 4 columns, each photo in its own cell at its own aspect
      const cols = Math.min(4, im.length), rows = Math.ceil(im.length / cols);
      let cw = 720, ch = Math.round(cw * ok[0].h / ok[0].w);
      const lim = G ? G.maxTex : 4096, k = Math.min(1, lim / (cols * cw), lim / (rows * ch));
      cw = Math.floor(cw * k); ch = Math.floor(ch * k);
      const cv = document.createElement("canvas");
      cv.width = cols * cw; cv.height = rows * ch;
      const g2 = cv.getContext("2d");
      S.rects = im.map((img, n) => {
        const x = (n % cols) * cw, y = Math.floor(n / cols) * ch;
        g2.drawImage(img, x, y, cw, ch);
        return [x / cv.width, y / cv.height, cw / cv.width, ch / cv.height];
      });
      glImage(G && G.atlasTex, 2, cv);
      S.photos = ok;
      S.projDef = { lensW: ok[0].fov_w || 32.13, alt: ok[0].alt, roll: 0, barrel: 0 };
      S.pano = m;
      let saved = null;
      try { saved = JSON.parse(localStorage.getItem(projKey()) || "null"); } catch (e) { saved = null; }
      S.proj = Object.assign({}, S.projDef, saved && typeof saved === "object" ? saved : {});
      say(`${m.label}: ${ok.length} photos projected from the dome's centre${ok.length < photos.length ? ` (${photos.length - ok.length} would not load)` : ""}.`);
    } else {
      const img = await loadImg(`/data/horizon_pano/${encodeURIComponent(m.image)}?v=${encodeURIComponent(m.built || "")}`);
      if (!img) { say("The panorama would not load."); return; }
      glImage(G && G.panoTex, 0, img);
      S.photos = []; S.rects = []; S.proj = null; S.pano = m;
      say(`${m.label}: altitudes ${m.alt_min}°–${m.alt_max}° photographed.`);
    }
    S.round = m.az_span >= 359; $("round").checked = S.round;
    showProj();
    S.ready = true;
    draw();
  }
  async function loadPatterns() {
    try {
      const r = await fetch("/horizon-profile", { cache: "no-store" });
      const all = r.ok ? await r.json() : {};
      S.patterns = {};
      for (const [k, v] of Object.entries(all || {})) if (k.startsWith("pattern:") && v && Array.isArray(v.wall)) S.patterns[k.slice(8)] = v;
    } catch (e) { S.patterns = {}; }
    const cur = S.compare;
    $("compare").innerHTML = `<option value="">none</option>` + Object.keys(S.patterns).sort().map((n) => `<option value="${esc(n)}"${n === cur ? " selected" : ""}>${esc(n)}</option>`).join("");
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  async function save() {
    const name = $("name").value.trim();
    if (!name) { say("Type a name for the new profile."); return; }
    await loadPatterns();
    if (S.patterns[name]) { say(`“${name}” is taken; profiles are never overwritten. Pick another name.`); return; }
    const P = domeProfile(S.lines, S.round, S.rest);
    const now = new Date().toISOString();
    const body = { key: `pattern:${name}`, profile: { wall: P.wall, ceiling: P.ceiling, updatedAt: now,
      label: `traced on the mini dome: ${(S.pano && S.pano.label) || ""}`.slice(0, 120) } };
    try {
      const r = await fetch("/horizon-profile", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.ok === false) throw new Error(j.error || `HTTP ${r.status}`);
      await loadPatterns();
      say(`Saved “${name}” (${P.traced}° traced). Restart the album to find it under Local horizon → profile.`);
    } catch (e) { say(`Not saved: ${e.message}`); }
  }

  // ---------------- input
  function addPoint(az, alt) {
    az = (Math.round(norm(az) * 10) / 10) % 360; alt = Math.round(alt * 10) / 10;
    if (S.pano && (alt < 0 || alt > 90)) return;
    const L = S.lines[S.kind].filter((o) => Math.min(Math.abs(o.az - az), 360 - Math.abs(o.az - az)) >= 0.05);
    const p = { az, alt };
    L.push(p); L.sort((a, b) => a.az - b.az);
    S.lines[S.kind] = L;
    S.hist.push([S.kind, p]);
    draw();
  }
  function canvasXY(e) { const b = ov.getBoundingClientRect(), dpr = window.devicePixelRatio || 1; return [(e.clientX - b.left) * dpr, (e.clientY - b.top) * dpr]; }
  // ---- moving the view: drag (orbit / pan / turn), the wheel zooms (toward the cursor on the dial), arrows and + - too, 0 resets
  function clampPan() {
    const { dpr } = size(), R = disc().R / dpr;
    S.panX = Math.max(-R, Math.min(R, S.panX)); S.panY = Math.max(-R, Math.min(R, S.panY));
  }
  function zoomAbove(f, at) {
    const { w, h, dpr } = size(), c = disc();
    const z = Math.max(1, Math.min(12, S.zoom * f)), k = z / S.zoom;
    const [mx, my] = at || [w / 2, h / 2];
    S.zoom = z;
    S.panX = (mx - (mx - c.cx) * k - w / 2) / dpr; S.panY = (my - (my - c.cy) * k - h / 2) / dpr;
    if (z === 1) { S.panX = 0; S.panY = 0; }
    clampPan();
  }
  function resetView() { S.zoom = 1; S.panX = 0; S.panY = 0; S.fov = VIEW0.fov; S.pitch = VIEW0.pitch; S.back = VIEW0.back; $("fov").value = String(VIEW0.fov); }
  /** inside: the wheel walks you toward the centre first, then zooms; out: widens to 100 deg, then steps back */
  function walk(inward) {
    if (inward) { if (S.back > 0) S.back = Math.max(0, Math.round((S.back - 0.1) * 100) / 100); else S.fov = Math.max(20, S.fov / 1.15); }
    else if (S.fov < 100) S.fov = Math.min(100, S.fov * 1.15);
    else S.back = Math.min(0.9, Math.round((S.back + 0.1) * 100) / 100);
  }
  ov.addEventListener("mousedown", (e) => { if (e.button === 0) S.drag = { x: e.clientX, y: e.clientY, yaw: S.yaw, pitch: S.pitch, panX: S.panX, panY: S.panY, moved: false }; });
  window.addEventListener("mousemove", (e) => {
    const d = S.drag;
    if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 5) return;
    d.moved = true;
    stage.classList.add("grabbing");
    if (S.view === "inside") {
      const k = S.fov / stage.clientHeight;
      S.yaw = norm(d.yaw - dx * k); S.pitch = Math.max(-60, Math.min(89, d.pitch + dy * k));
    } else {
      S.panX = d.panX + dx; S.panY = d.panY + dy; clampPan();
    }
    draw();
  });
  window.addEventListener("mouseup", (e) => {
    const d = S.drag; S.drag = null;
    stage.classList.remove("grabbing");
    if (!d || d.moved || e.target !== ov) return;
    const [x, y] = canvasXY(e), s = unproject(x, y);
    if (s) addPoint(s.az, s.alt);
  });
  ov.addEventListener("wheel", (e) => {
    e.preventDefault();
    const f = e.deltaY > 0 ? 1 / 1.15 : 1.15;
    if (S.view === "inside") walk(e.deltaY < 0);
    else zoomAbove(f, canvasXY(e));
    draw();
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    const t = e.target;
    if (t && (t.tagName === "SELECT" || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && (t.type === "text" || t.type === "number")))) return;
    const n = e.shiftKey ? 3 : 1;
    const turn = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key];
    let used = true;
    if (e.key === "0") resetView();
    else if (e.key === "+" || e.key === "=") { if (S.view === "inside") walk(true); else zoomAbove(1.25); }
    else if (e.key === "-" || e.key === "_") { if (S.view === "inside") walk(false); else zoomAbove(1 / 1.25); }
    else if (turn && S.view === "inside") { S.yaw = norm(S.yaw + turn[0] * n); S.pitch = Math.max(-60, Math.min(89, S.pitch + turn[1] * n)); }
    else if (turn) { S.panX -= turn[0] * 12 * n; S.panY += turn[1] * 12 * n; clampPan(); }
    else used = false;
    if (used) { e.preventDefault(); draw(); }
  });
  $("reset").addEventListener("click", () => { resetView(); draw(); });
  // a chosen dropdown gives the keys back to the view (arrows would otherwise change the selection)
  for (const s of document.querySelectorAll("header select")) s.addEventListener("change", () => s.blur());
  $("pano").addEventListener("change", (e) => choosePano(Number(e.target.value) || 0));
  $("view").addEventListener("change", (e) => {
    S.view = e.target.value === "above" ? "above" : "inside";
    document.body.classList.toggle("inside", S.view === "inside");
    resize();
  });
  $("face").addEventListener("change", (e) => {
    S.yaw = Number(e.target.value) || 0;
    draw();
  });
  $("fov").addEventListener("change", (e) => { S.fov = Number(e.target.value) || VIEW0.fov; draw(); });
  $("kind").addEventListener("change", (e) => { S.kind = e.target.value === "ceiling" ? "ceiling" : "wall"; draw(); });
  $("round").addEventListener("change", (e) => { S.round = e.target.checked; draw(); });
  $("rest").addEventListener("change", (e) => { S.rest = e.target.value === "open" ? "open" : "blocked"; draw(); });
  $("compare").addEventListener("change", (e) => { S.compare = e.target.value; draw(); });
  for (const [id, k] of [["lensw", "lensW"], ["palt", "alt"], ["proll", "roll"], ["pbarrel", "barrel"]]) {
    $(id).addEventListener("input", (e) => setProj(k, parseFloat(e.target.value)));
  }
  $("mix").addEventListener("change", (e) => { S.mix = e.target.value === "near" ? "near" : "blend"; draw(); });
  $("projdef").addEventListener("click", () => {
    if (!S.projDef) return;
    S.proj = Object.assign({}, S.projDef);
    try { localStorage.removeItem(projKey()); } catch (e) { /* private mode */ }
    showProj(); draw();
  });
  $("undo").addEventListener("click", () => {
    const h = S.hist.pop();
    if (h) S.lines[h[0]] = S.lines[h[0]].filter((p) => p !== h[1]);
    draw();
  });
  $("clear").addEventListener("click", () => { S.lines[S.kind] = []; S.hist = S.hist.filter((h) => h[0] !== S.kind); draw(); });
  $("save").addEventListener("click", save);
  window.addEventListener("resize", resize);

  G = glInit();
  if (!G) say("This browser has no WebGL: the dome cannot be drawn.");
  window.HorizonDome = { lineAtAz, domeProfile, _state: S, project, unproject, draw, resetView, basisOf };
  document.body.classList.add("inside");
  resize();
  loadPanos();
  loadPatterns();
})(typeof window !== "undefined" ? window : globalThis);
