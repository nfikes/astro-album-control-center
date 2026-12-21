/* The night plan as a QR code for the Seestar app (owner 2026-12-14: "Seestar has a QR code system to intake plans, can we
 * do something with that?"). The server sends the plan to ZWO (tools/seestar_share.py), this draws the link it gets back.
 *
 * qrMatrix(text): a QR code (ISO 18004), bytes, error level M, versions 1-10. Rows of 0/1. */
const qrMatrix = (() => {
  const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
  for (let i = 0, x = 1; i < 255; i++) { EXP[i] = EXP[i + 255] = x; LOG[x] = i; x <<= 1; if (x & 256) x ^= 0x11d; }
  const mul = (a, b) => (a && b ? EXP[LOG[a] + LOG[b]] : 0);
  // version: check bytes a block, [blocks, data bytes] groups, alignment centres
  const V = [0, [10, [[1, 16]], []], [16, [[1, 28]], [6, 18]], [26, [[1, 44]], [6, 22]], [18, [[2, 32]], [6, 26]], [24, [[2, 43]], [6, 30]],
    [16, [[4, 27]], [6, 34]], [18, [[4, 31]], [6, 22, 38]], [22, [[2, 38], [2, 39]], [6, 24, 42]], [22, [[3, 36], [2, 37]], [6, 26, 46]],
    [26, [[4, 43], [1, 44]], [6, 28, 50]]];
  const checks = (data, n) => {
    let g = [1];
    for (let i = 0; i < n; i++) { const h = new Array(g.length + 1).fill(0); g.forEach((c, j) => { h[j] ^= c; h[j + 1] ^= mul(c, EXP[i]); }); g = h; }
    const r = [...data, ...new Array(n).fill(0)];
    for (let i = 0; i < data.length; i++) { const f = r[i]; if (f) g.forEach((c, j) => { r[i + j] ^= mul(c, f); }); }
    return r.slice(data.length);
  };
  const MASK = [(r, c) => (r + c) % 2, (r) => r % 2, (r, c) => c % 3, (r, c) => (r + c) % 3, (r, c) => ((r >> 1) + Math.floor(c / 3)) % 2,
    (r, c) => (r * c) % 2 + (r * c) % 3, (r, c) => ((r * c) % 2 + (r * c) % 3) % 2, (r, c) => ((r + c) % 2 + (r * c) % 3) % 2];
  const bch = (v, poly, len) => { let d = v << len; for (let i = 31 - Math.clz32(d); i >= len; i = 31 - Math.clz32(d)) { d ^= poly << (i - len); if (!d) break; } return (v << len) | d; };

  return (text) => {
    const bytes = [...new TextEncoder().encode(text)];
    let v = 1;
    const room = (k) => V[k][1].reduce((s, [b, d]) => s + b * d, 0) - (k < 10 ? 2 : 3);
    while (v <= 10 && bytes.length > room(v)) v++;
    if (v > 10) throw new Error("too long for a QR code");
    const [ec, groups, align] = V[v], total = groups.reduce((s, [b, d]) => s + b * d, 0);
    let bits = "0100" + bytes.length.toString(2).padStart(v < 10 ? 8 : 16, "0") + bytes.map((b) => b.toString(2).padStart(8, "0")).join("");
    bits += "0".repeat(Math.min(4, total * 8 - bits.length));
    bits += "0".repeat((8 - bits.length % 8) % 8);
    const data = bits.match(/.{8}/g).map((b) => parseInt(b, 2));
    for (let i = 0; data.length < total; i++) data.push(i % 2 ? 0x11 : 0xec);
    const blocks = [];
    let at = 0;
    for (const [n, len] of groups) for (let i = 0; i < n; i++) { const d = data.slice(at, at += len); blocks.push([d, checks(d, ec)]); }
    const out = [];
    for (const part of [0, 1]) for (let i = 0; i < 50; i++) for (const b of blocks) if (i < b[part].length) out.push(b[part][i]);

    const N = 17 + 4 * v, m = Array.from({ length: N }, () => new Array(N).fill(null));
    const put = (r, c, x) => { if (r >= 0 && c >= 0 && r < N && c < N) m[r][c] = x ? 1 : 0; };
    for (const [R, C] of [[3, 3], [3, N - 4], [N - 4, 3]])
      for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) { const d = Math.max(Math.abs(i), Math.abs(j)); put(R + i, C + j, d !== 2 && d !== 4); }
    for (const R of align) for (const C of align) if (m[R][C] === null)
      for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) put(R + i, C + j, Math.max(Math.abs(i), Math.abs(j)) !== 1);
    for (let i = 8; i < N - 8; i++) { m[6][i] = m[i][6] = (i + 1) % 2; }
    const fmt = [];                                       // the 15 format bits' places, twice
    for (let i = 0; i < 15; i++) {
      fmt.push([i < 6 ? i : i < 8 ? i + 1 : N - 15 + i, 8, i], [8, i < 8 ? N - 1 - i : i < 9 ? 7 : 14 - i, i]);
    }
    for (const [r, c] of fmt) m[r][c] = 0;
    m[N - 8][8] = 1;
    if (v >= 7) {
      const w = bch(v, 0x1f25, 12);
      for (let i = 0; i < 18; i++) { const r = Math.floor(i / 3), c = N - 11 + i % 3; m[r][c] = m[c][r] = (w >> i) & 1; }
    }
    const free = m.map((row) => row.map((x) => x === null));
    let k = 0;
    for (let c = N - 1, up = true; c > 0; c -= 2, up = !up) {
      if (c === 6) c--;
      for (let i = 0; i < N; i++) for (const cc of [c, c - 1]) {
        const r = up ? N - 1 - i : i;
        if (free[r][cc]) { m[r][cc] = k < out.length * 8 ? (out[k >> 3] >> (7 - k % 8)) & 1 : 0; k++; }
      }
    }
    const cost = (q) => {
      let s = 0, dark = 0;
      const lines = [...q, ...q[0].map((_, c) => q.map((row) => row[c]))].map((l) => l.join(""));
      for (const l of lines) {
        for (const run of l.match(/0+|1+/g)) if (run.length >= 5) s += run.length - 2;
        for (let i = l.indexOf("1011101"); i >= 0; i = l.indexOf("1011101", i + 1)) if (l.slice(Math.max(0, i - 4), i) === "0000" || l.slice(i + 7, i + 11) === "0000") s += 40;
      }
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        dark += q[r][c];
        if (r && c && q[r][c] === q[r - 1][c] && q[r][c] === q[r][c - 1] && q[r][c] === q[r - 1][c - 1]) s += 3;
      }
      return s + 10 * Math.floor(Math.abs(dark * 20 - N * N * 10) / (N * N));
    };
    let best = null, low = Infinity;
    MASK.forEach((f, id) => {
      const q = m.map((row, r) => row.map((x, c) => (free[r][c] && !f(r, c) ? 1 - x : x)));
      const w = bch(id, 0x537, 10) ^ 0x5412;              // level M is 00
      for (const [r, c, i] of fmt) q[r][c] = (w >> i) & 1;
      const s = cost(q);
      if (s < low) { low = s; best = q; }
    });
    return best;
  };
})();

/* ---- app ---- */
// The plan's rows as the Seestar takes them: the dome's frames, then the targets. Minutes count from the evening's midnight.
// Rows sit on the Seestar app's own 10-minute grid (starts on :00/:10, whole tens of minutes; the owner's own plan shared
// 2026-12-14 is built that way), a dome frame is one row of its frame length, and a target's slot runs until the next one
// starts (the slew is part of it). Owner 12-14: the button's odd-minute rows (19:53, 12 and 13 minutes) came out of the
// Seestar wrong: "Only 4 targets got into the seestar. Should have been 9."
function seestarPlanRows() {
  const s = _nightPlanState, res = s.result, win = nightPlanWindow();
  if (!res || !(win.end > win.start)) return [];
  const day = new Date(win.start);
  if (day.getHours() < 12) day.setDate(day.getDate() - 1);
  day.setHours(0, 0, 0, 0);
  // 12-21: the Seestar names a night's folder after the plan's target name. Catalogue ids ("M81") made "M81_sub" beside the
  // album's "M 81_sub"; the telescope's own spelling has the space ("M 81", "NGC 1647", "IC 1805").
  const seestarName = (id) => String(id).replace(/^(M|NGC|IC|UGC|PGC|C|B|Cr|Mel|LDN|LBN|vdB)(\d+[A-Za-z]?)$/, "$1 $2");
  const byId = new Map(((s.input && s.input.targets) || []).map((t) => [t.id, t])), list = [];
  const sky = s.dome && typeof skyPlanMake === "function" && _skyPlan.data !== undefined ? skyPlanMake(_skyPlan.data) : null;
  for (const [i, f] of ((sky && sky.made.frames) || []).entries()) list.push({ name: `${f.superName || (sky.made.super && !f.dome ? sky.made.super.t.short || "Super target" : "Sky dome")} ${i + 1}`, ra: f.ra, dec: f.dec, a: f.start, b: f.end, lp: false, frame: true });
  for (const b of res.blocks) {
    if (b.super) continue;                       // owner 12-21: a super target's block is its tiles (the frames above)
    const t = byId.get(b.id);
    if (t && Number.isFinite(Number(t.ra)) && Number.isFinite(Number(t.dec)))
      list.push({ name: seestarName(b.id), ra: Number(t.ra), dec: Number(t.dec), a: b.start.getTime(), b: b.end.getTime(), lp: b.filter === "LP" });
  }
  list.sort((x, y) => x.a - y.a);
  const G = 10, mins = (ms) => (Number(ms) - day.getTime()) / 60e3, grid = (ms) => Math.floor(mins(ms) / G + 1e-6) * G;
  // Each dome frame moves up onto the grid (never before its slot starts); frames a whole number of grid steps apart stay
  // back to back, and the stretches between targets (owner 12-16) land on the grid of their own.
  const frameMin = Math.max(G, Math.ceil((typeof skyPlanMin === "function" ? skyPlanMin() : G) / G) * G);
  // 12-21: a target's row starts on the first grid mark at or after its block and ends on the last at or before its end, so
  // no minute of a row lies outside what the planner checked against the obstruction (the audit found a floored start 7
  // minutes early); the planner now works on this grid, so normally the row is the block exactly
  const at = list.map((r) => Math.ceil(mins(r.a) / G - 1e-6) * G), rows = [];
  for (const [i, r] of list.entries()) {
    const last = rows[rows.length - 1], s = Math.max(at[i], last ? last.start + last.minutes : -Infinity);
    const next = list[i + 1], nextAt = next ? at[i + 1] : Infinity;
    // A dome frame always keeps its full slot; a target after the block starts when it ends (a few minutes shorter).
    const end = r.frame ? s + frameMin : Math.min(nextAt, grid(r.b));
    if (end > s) rows.push({ name: r.name, ra: +r.ra.toFixed(5), dec: +r.dec.toFixed(5), start: s, minutes: end - s, lp: r.lp });
  }
  return rows;
}

const _seestarQr = { open: false, key: "", link: "", busy: false, error: "", held: [], wrong: [] };

function seestarQrSvg(link) {
  const m = qrMatrix(link), n = m.length + 8;
  let d = "";
  m.forEach((row, r) => row.forEach((x, c) => { if (x) d += `M${c + 4} ${r + 4}h1v1h-1z`; }));
  return `<svg viewBox="0 0 ${n} ${n}" role="img" aria-label="QR code of the plan"><rect width="${n}" height="${n}" fill="#fff"/><path d="${d}" fill="#000" shape-rendering="crispEdges"/></svg>`;
}

async function seestarQrMake(host) {
  const q = _seestarQr, rows = seestarPlanRows(), key = JSON.stringify(rows);
  if (q.busy || !rows.length) return;
  q.busy = true; q.error = "";
  renderSeestarQr(host);
  try {
    // The name carries the time it was made, so a new scan is a new plan on the Seestar and never lands in an older import
    // (owner 12-14: stars added to the imported "Night plan 12-14" shared as 30 targets, 13 of them hidden leftovers).
    const w = new Date(nightPlanWindow().start), now = new Date(), two = (x) => String(x).padStart(2, "0");
    const r = await fetch("/seestar-plan", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: `Night plan ${two(w.getMonth() + 1)}-${two(w.getDate())} ${two(now.getHours())}:${two(now.getMinutes())}`, targets: rows }) });
    const out = r.status === 404 || r.status === 501 ? { error: "Restart the app once: its server is older than this button" } : await r.json();
    if (!out.link) throw new Error(out.error || "no link came back");
    Object.assign(q, { key, link: out.link, held: out.held || [], wrong: out.wrong || ["the app's server is older than this check: restart the app"] });
    state.seestarQrKnown = true;                              // the notice was read once
    saveState();
  } catch (e) { q.error = String(e.message || e); }
  q.busy = false;
  renderSeestarQr(document.querySelector(".np-qr") || host);
}

function renderSeestarQr(host) {
  if (!host) return;
  const q = _seestarQr, rows = q.open ? seestarPlanRows() : [], ready = q.link && q.key === JSON.stringify(rows);
  host.hidden = !q.open;
  if (!q.open) { host.innerHTML = ""; return; }
  const h = (rows.reduce((s, r) => s + r.minutes, 0) / 60).toFixed(1), two = (x) => String(x).padStart(2, "0");
  // What the code really holds, read back from ZWO's server after the upload (owner 12-14: "from the QR can you get exactly
  // what the targets should be"), so it can be laid beside the Seestar's own list.
  const held = ready ? `<span class="${q.wrong.length ? "np-qr-err" : "np-qr-ok"}">${q.wrong.length ? `✗ ZWO's copy differs: ${escapeHtml(q.wrong.slice(0, 3).join("; "))}`
      : `✓ Read back from ZWO: the code holds exactly these ${q.held.length}`}</span>
    <ol class="np-qr-list">${q.held.map((t) => `<li><span>${two(Math.floor(t.start / 60) % 24)}:${two(t.start % 60)}</span><span>${t.minutes} min</span><span>${t.lp ? "LP" : "IR"}</span><span>${escapeHtml(t.name)}</span></li>`).join("")}</ol>` : "";
  host.innerHTML = `${ready ? `<div class="np-qr-code">${seestarQrSvg(q.link)}</div>` : ""}<div class="np-qr-side">
      <b>${rows.length} targets · ${h} h</b>
      ${ready ? `<span>Seestar app → Plan → scan</span><a href="${escapeHtml(q.link)}" target="_blank" rel="noopener">${escapeHtml(q.link.replace("https://", ""))}</a>${held}`
      : `<span>Goes to ZWO's server: names, coordinates, times, filter. No location. Anyone with the link can read it; it cannot be deleted.</span>
         <button type="button" class="np-run np-qr-go"${q.busy || !rows.length ? " disabled" : ""}>${q.busy ? "Sending…" : q.link ? "Plan changed: new QR" : "Make QR"}</button>`}
      ${q.error ? `<span class="np-qr-err">${escapeHtml(q.error)}</span>` : ""}</div>`;
  host.querySelector(".np-qr-go")?.addEventListener("click", () => seestarQrMake(host));
}

function seestarQrPress(host) {
  const q = _seestarQr;
  q.open = !q.open; q.error = "";
  renderSeestarQr(host);
  if (q.open && state.seestarQrKnown && q.key !== JSON.stringify(seestarPlanRows())) seestarQrMake(host);
}
