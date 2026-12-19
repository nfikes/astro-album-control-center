// Headless test of the site's ASIP 3 play buttons on the LOCAL preview (127.0.0.1:8777, never the live site).
// Owner 2026-12-12: "Set up the play buttons and animation sequences in the localhost website."
// For each fork: click its play button, then sample the tour: which node glows, the world transform (zoom/pan), the GIF in
// the card and whether it decoded; then click again and check it stopped. Exit 1 unless, for every fork, the first node
// is subs with its GIF decoded, at least 5 nodes glowed in the order of anim/index.json, the view moved, and stop is clean.
//     node tools/site_tour_test.mjs [screenshot folder]       (writes tour_report.json there; default: the OS temp folder)
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const OUT = process.argv[2] || tmpdir();
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const PORT = 9333;
const prof = mkdtempSync(join(tmpdir(), "tourtest-"));
const ch = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${prof}`, "--window-size=1600,1000",
  "--no-first-run", "--disable-extensions", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, seq = 0; const pend = new Map();
async function connect() {
  for (let i = 0; i < 50; i++) {
    try {
      const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const pg = l.find((t) => t.type === "page");
      if (pg) { ws = new WebSocket(pg.webSocketDebuggerUrl); break; }
    } catch (e) { /* not up yet */ }
    await sleep(200);
  }
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } };
}
const send = (method, params = {}) => new Promise((r) => { const id = ++seq; pend.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const ev = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : r; };
const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 60 }); writeFileSync(join(OUT, name), Buffer.from(r.result.data, "base64")); };

const report = {};
try {
  await connect();
  await send("Page.enable"); await send("Runtime.enable");
  await send("Page.navigate", { url: "http://127.0.0.1:8777/index.html#pipeline" });
  await sleep(4000);
  report.view_open = await ev(`!!document.querySelector('.pv-play')`);
  report.buttons = await ev(`[...document.querySelectorAll('.pv-play')].map(b => b.textContent.trim())`);
  for (const fork of ["nebula", "galaxy", "cluster"]) {
    await ev(`document.querySelector('.pv-play[data-play="${fork}"]').click(); true`);
    const samples = [];
    for (let k = 0; k < 8; k++) {
      await sleep(k === 0 ? 2500 : 3200);
      samples.push(await ev(`(() => {
        const g = document.querySelector('.pv-dnode.pv-glow');
        const im = document.querySelector('#pv-detail img.pv-gif');
        const w = document.querySelector('.pv-world');
        return { glow: g ? (g.dataset.id || g.getAttribute('data-id') || g.textContent.trim().slice(0, 30)) : null,
                 gif: im ? im.getAttribute('src') : null, decoded: im ? (im.complete && im.naturalWidth > 0) : false,
                 gifw: im ? im.naturalWidth : 0, transform: w ? w.style.transform : null,
                 drawn: document.querySelectorAll('.pv-dnode.pv-drawn').length, drawing: !!(w && w.classList.contains('pv-drawing')),
                 label: (document.querySelector('.pv-play[data-play="${fork}"]') || {}).textContent };
      })()`));
      if (k === 1 || k === 5) await shot(`tour_${fork}_${k}.jpg`);
    }
    report[fork] = samples;
    await ev(`document.querySelector('.pv-play[data-play="${fork}"]').click(); true`);   // stop
    await sleep(800);
    report[fork + "_stopped"] = await ev(`!document.querySelector('.pv-dnode.pv-glow, .pv-dnode.pv-drawn') && !document.querySelector('.pv-world.pv-drawing')`);
  }
  report.order = await ev(`fetch("pipeline/anim/index.json").then(r => r.json()).then(d => Object.fromEntries(Object.entries(d.forks).map(([k, v]) => [k, v.order || []])))`);
} catch (e) { report.error = String(e); }
const fails = [];
if (!report.view_open || (report.buttons || []).length !== 3) fails.push("pipeline view or its 3 play buttons missing");
for (const fork of ["nebula", "galaxy", "cluster"]) {
  const s = report[fork] || [];
  if (!s.length) { fails.push(`${fork}: no samples`); continue; }
  if (s[0].glow !== "subs" || !s[0].decoded) fails.push(`${fork}: first node ${s[0].glow} decoded ${s[0].decoded}`);
  const glows = [...new Set(s.map((x) => x.glow).filter(Boolean))];
  if (glows.length < 5) fails.push(`${fork}: only ${glows.length} nodes glowed`);
  const ord = (report.order || {})[fork] || [];
  const idx = glows.map((g) => ord.indexOf(g));
  if (idx.some((v, i) => v < 0 || (i && v < idx[i - 1]))) fails.push(`${fork}: glow order ${glows.join(" > ")} is not the pipe order`);
  if (s.some((x) => x.glow && !x.decoded)) fails.push(`${fork}: a GIF did not decode`);
  if (new Set(s.map((x) => x.transform)).size < 3) fails.push(`${fork}: the view did not move`);
  if (!report[fork + "_stopped"]) fails.push(`${fork}: stop left a node glowing or the drawing dimmed`);
  const dr = s.map((x) => x.drawn || 0);
  if (!s.every((x) => x.drawing) || !(dr[dr.length - 1] > dr[0])) fails.push(`${fork}: the movie did not draw the pipeline (lit nodes ${dr.join(",")})`);
}
report.fails = fails;
writeFileSync(join(OUT, "tour_report.json"), JSON.stringify(report, null, 1));
for (const fork of ["nebula", "galaxy", "cluster"]) console.log(fork, [...new Set((report[fork] || []).map((x) => x.glow))].join(" > "));
console.log(fails.length ? "FAIL\n  " + fails.join("\n  ") : "PASS: all three forks tour in pipe order with their GIFs");
try { ws.close(); } catch (e) { /* closing */ }
ch.kill();
process.exit(fails.length ? 1 : 0);
