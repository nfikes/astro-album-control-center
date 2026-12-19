/* Pipeline compare -- a SANDBOX (owner 2026-12-03): nothing here touches the real pipeline.
 * Left: a horizontal split -- pipeline A (top) and pipeline B (bottom), each with its own pipeline dropdown and node map.
 * Click a node: it is the BREAKPOINT -- lit red in both maps, every node after it greyed out.
 * Right: the breakpoint node's settings for side A and side B (only these can differ; what differs is highlighted),
 * then Run comparison: both sides run as app experiments (tools/run_pipeline.py --preview --stop-at, POST /run-pipeline)
 * with IDENTICAL flags except the breakpoint node's -- like a breakpoint in a program, both pictures went through the
 * exact same pipeline up to that node -- and the two pictures show side by side, zoom and pan linked. */
(function () {
  "use strict";
  // node id -> where the chain is cut ("" = the finished render); nodes not listed cannot be a breakpoint yet
  const CUT = { stack: "stack", bgext: "bgext", pcc: "pcc", sky_colour: "pcc", denoise: "pccden", n2n: "pccden", stretch_prep: "pccden",
    stretch: "stretched", starnet: "starless", carpet: "carpet", star_limit: "carpet", star_dr: "star_dr",
    dual_band: "dualband", tone: "tone", blowout: "blowout", handback: "blowout", noise_one: "blowout",
    sat_prep: "chroma_value", saturation: "saturation", starless_sharpen: "starless_sharpen", recombine: "recombine",
    final_denoise: "", sharpen: "", mscale_nr: "", shrink: "", output: "", crop: "", signature: "", ship: "" };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let win = null, REC = null, USER = {}, view = { k: 1, x: 0, y: 0 }, BP = null, mv = null;   // mv: the node maps' view (A and B linked)
  const vals = { A: {}, B: {} };   // per side: node id -> {flag: value}; kept when the breakpoint moves (owner 12-03)
  const nv = (s, id) => (vals[s][id] = vals[s][id] || {});

  async function load() {
    if (!REC) REC = await fetch(`/data/pipeline_recipe.json?t=${Date.now()}`, { cache: "no-store" }).then((r) => r.json());
    try { USER = await fetch(`/user-pipelines?t=${Date.now()}`, { cache: "no-store" }).then((r) => r.json()); } catch (e) { USER = {}; }
  }
  const tid = () => win.querySelector(".c-tid").value;
  function famOf(t) {
    for (const [f, v] of Object.entries(REC.families)) if (Object.values(v.member_ids || {}).includes(t)) return f;
    return Object.keys(REC.families)[0];
  }
  const nodes = () => REC.families[famOf(tid())].nodes;
  const bpNode = () => nodes().find((n) => n.id === BP);

  function build() {
    win = document.createElement("div");
    win.id = "cmp-win";
    // the same window as the editor and the inspector (owner 2026-12-03: "it should use the same window as everything
    // else"): the inspector's own placement under the tab bar, not a layer over the app
    win.className = "rb-win";
    win.style.cssText = "display:grid;grid-template-columns:minmax(320px,34%) 1fr minmax(300px,24%);font:13px system-ui,sans-serif";
    const pane = (s) => `<div class="c-pane" data-s="${s}" style="display:flex;flex-direction:column;min-height:0;border-bottom:1px solid #2a323c">
        <div style="display:flex;gap:8px;align-items:center;padding:4px 8px"><b>${s}</b>
          <select class="c-pipe" data-s="${s}"></select><span class="c-pnote" data-s="${s}" style="opacity:.7"></span></div>
        <div class="c-map" data-s="${s}" style="flex:1;position:relative;overflow:hidden;min-height:0"></div></div>`;
    win.innerHTML = `
      <div style="display:grid;grid-template-rows:1fr 1fr;min-height:0;border-right:1px solid #2a323c">${pane("A")}${pane("B")}</div>
      <div style="display:flex;flex-direction:column;min-height:0;padding:8px">
        <div style="display:flex;justify-content:space-between;opacity:.85;padding-bottom:4px">
          <span><b>A</b> <span class="c-cap" data-s="A"></span></span><span class="c-say"></span><span><span class="c-cap" data-s="B"></span> <b>B</b></span></div>
        <div class="c-view" style="flex:1;overflow:hidden;background:#000;border-radius:6px;position:relative;cursor:grab;min-height:0">
          <canvas class="c-img" data-s="B" width="1" height="1" style="position:absolute;left:0;top:0;transform-origin:0 0"></canvas>
          <canvas class="c-img" data-s="A" width="1" height="1" style="position:absolute;left:0;top:0;transform-origin:0 0"></canvas>
          <div class="c-bar" style="position:absolute;top:0;bottom:0;left:50%;width:3px;margin-left:-1px;background:#ffd166;cursor:ew-resize">
            <div style="position:absolute;top:50%;left:-9px;width:20px;height:20px;margin-top:-10px;border-radius:10px;background:#ffd166"></div></div>
        </div>
        <div style="display:flex;gap:12px;align-items:center;padding-top:4px">
          <label>display stretch <input class="c-str" type="range" min="0" max="100" value="0" style="width:180px"></label>
          <label>black point <input class="c-blk" type="range" min="0" max="60" value="0" style="width:120px"></label>
          <span style="opacity:.6">the same for A and B, for looking only</span></div>
        <div style="opacity:.6;padding-top:4px">drag the yellow bar = wipe A | B · wheel = zoom · drag the picture = pan · double-click = fit · node maps: wheel / drag / double-click too</div>
      </div>
      <div style="display:flex;flex-direction:column;min-height:0;border-left:1px solid #2a323c">
        <div style="padding:8px 10px;border-bottom:1px solid #2a323c"><b>⚖ Pipeline compare</b>
          <div style="opacity:.7">sandbox · nothing here changes the real pipeline</div>
          <label style="display:block;margin-top:6px">Photo <select class="c-tid"></select></label></div>
        <div class="c-set" style="padding:8px 10px;overflow:auto;flex:1"></div>
        <div style="padding:8px 10px;border-top:1px solid #2a323c;display:flex;gap:8px">
          <button class="btn c-run">Run comparison</button><button class="btn c-adv" title="move the breakpoint to the next node and run (earlier changes are kept; saved stacks and splits are reused)">Advance step ▶</button></div>
      </div>`;
    document.body.appendChild(win);
    win.querySelector(".c-run").addEventListener("click", run);
    win.querySelector(".c-adv").addEventListener("click", () => {     // owner 2026-12-03: "Advance Step button"
      const ns = nodes().filter((n) => n.id in CUT && n.status !== "off" && n.status !== "planned");
      const i = ns.findIndex((n) => n.id === BP);
      if (i < 0 || i + 1 >= ns.length) return;
      BP = ns[i + 1].id; drawAll(); run();
    });
    win.querySelectorAll(".c-str, .c-blk").forEach((x) => x.addEventListener("input", () => { paint("A"); paint("B"); }));
    win.querySelector(".c-tid").addEventListener("change", () => { BP = null; drawAll(); });
    win.querySelectorAll(".c-pipe").forEach((x) => x.addEventListener("change", drawAll));
    win.addEventListener("input", (e) => {
      const i = e.target.closest(".c-val"); if (!i) return;
      nv(i.dataset.s, BP)[i.dataset.f] = i.value; markDiff();
    });
    new ResizeObserver(() => { if (!win.hidden && win.style.display !== "none") drawMaps(); }).observe(win);
    mapNav();
    syncView();
  }
  async function fill() {
    await load();
    const tsel = win.querySelector(".c-tid");
    if (!tsel.options.length) {
      const ids = [...new Set(Object.values(REC.families).flatMap((v) => Object.values(v.member_ids || {})))].sort();
      tsel.innerHTML = ids.map((t) => `<option>${esc(t)}</option>`).join("");
      if (ids.includes("ngc7000")) tsel.value = "ngc7000";
    }
    const opts = `<option value="album">ASIP — Adaptive Starloom Image Pipeline (the album's)</option>` +
      ""
      ;
    win.querySelectorAll(".c-pipe").forEach((s) => { if (!s.options.length) s.innerHTML = opts; });
    drawAll();
  }
  function drawAll() { drawMaps(); drawSettings(); }
  function drawMaps() {
    const ns = nodes(), idx = Object.fromEntries(ns.map((n, i) => [n.id, i])), bi = BP ? idx[BP] : -1, DIF = diffIds();
    const CW = 210, RH = 120;                                      // the editor's grid, scaled to fit each pane
    const cols = Math.max(...ns.map((n) => n.col)) + 1, rows = Math.max(...ns.map((n) => n.row)) + 1;
    for (const s of ["A", "B"]) {
      const m = win.querySelector(`.c-map[data-s="${s}"]`);
      if (!mv) {   // room above the top row for the A/B markers
        const k0 = Math.min(m.clientWidth / (cols * CW), (m.clientHeight - 40) / (rows * RH)) || 0.3; mv = { k: k0, x: 0, y: 40 };
      }
      win.querySelector(`.c-pnote[data-s="${s}"]`).textContent = BP ? `breakpoint: ${bpNode()?.title || BP}` : "click a node: the breakpoint";
      m.innerHTML = `<div class="c-graph" style="position:absolute;left:0;top:0;width:${cols * CW}px;height:${rows * RH}px;transform:translate(${mv.x}px,${mv.y}px) scale(${mv.k});transform-origin:0 0">` +
        arrows(ns, idx, bi, CW, RH, cols, rows) +
        ns.map((n) => {
          const can = n.id in CUT, after = bi >= 0 && idx[n.id] > bi, bp = n.id === BP;
          const ps = (n.params || []).filter((p) => p[0]).slice(0, 3);
          const ab = DIF.has(n.id) ? `<div style="position:absolute;left:50%;top:-34px;transform:translateX(-50%);text-align:center;pointer-events:none;
              filter:drop-shadow(0 0 6px #ff3b30) drop-shadow(0 0 12px rgba(255,59,48,.7))"><div style="color:#ff3b30;font:700 12px system-ui">A/B</div>
              <div style="width:0;height:0;margin:0 auto;border-left:11px solid transparent;border-right:11px solid transparent;border-top:14px solid #ff3b30"></div></div>` : "";
          return `<div class="pipe-node cat-${esc(n.cat)} st-${esc(n.status)}${after ? " dim" : ""}" data-id="${esc(n.id)}"
              title="${esc(n.title)}${can ? "" : " -- before the stack's output: not a breakpoint yet"}"
              style="left:${n.col * CW}px;top:${n.row * RH}px;cursor:${can ? "pointer" : "not-allowed"};${bp ? "border:2px solid #ff3b30;box-shadow:0 0 0 3px rgba(255,59,48,.45),0 0 22px rgba(255,59,48,.5);" : ""}">
            <div class="pipe-nh" style="${bp ? "background:#b3261e;" : ""}cursor:inherit"><span class="pipe-nt">${esc(n.title)}</span></div>
            ${ab}<div class="pipe-nb">${ps.map((p) => `<div class="pipe-p"><span>${esc(String(p[0]).replace(/^--/, ""))}</span><b>${esc(p[1] === true ? "on" : p[1] === false ? "off" : p[1] ?? "")}</b></div>`).join("")}</div></div>`;
        }).join("") + `</div>`;
    }
  }
  function arrows(ns, idx, bi, CW, RH, cols, rows) {   // the editor's links (REC families[f].links), behind the nodes
    const at = Object.fromEntries(ns.map((n) => [n.id, n])), NW = 186, HY = 14;
    const links = (REC.families[famOf(tid())].links || []).filter((l) => at[l[0]] && at[l[1]]);
    const path = (l) => {
      const A = at[l[0]], B = at[l[1]], x1 = A.col * CW + NW, y1 = A.row * RH + HY, x2 = B.col * CW, y2 = B.row * RH + HY;
      if (x2 > x1 + 8) { const c = Math.max(30, (x2 - x1) / 2); return [`M${x1},${y1} C${x1 + c},${y1} ${x2 - c},${y2} ${x2},${y2}`, (x1 + x2) / 2, (y1 + y2) / 2]; }
      const xa = A.col * CW + NW / 2, xb = B.col * CW + NW / 2, ya = A.row * RH + (y2 > y1 ? 60 : 0), yb = B.row * RH + (y2 > y1 ? 0 : 60);
      return [`M${xa},${ya} C${xa},${(ya + yb) / 2} ${xb},${(ya + yb) / 2} ${xb},${yb}`, (xa + xb) / 2, (ya + yb) / 2];
    };
    return `<svg width="${cols * CW}" height="${rows * RH}" style="position:absolute;left:0;top:0;overflow:visible;pointer-events:none">
      <defs><marker id="c-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0,0 L10,5 L0,10 z" fill="#8b95a1"></path></marker></defs>` +
      links.map((l) => {
        const [d, mx, my] = path(l), dim = bi >= 0 && (idx[l[1]] > bi);
        return `<path d="${d}" fill="none" stroke="#8b95a1" stroke-width="1.6" marker-end="url(#c-arr)" opacity="${dim ? 0.25 : 0.85}"
            ${l[2] === "planned" ? 'stroke-dasharray="5 4"' : ""}></path>` +
          (l[2] && l[2] !== "planned" ? `<text x="${mx}" y="${my - 4}" fill="#8b95a1" font-size="10" text-anchor="middle" opacity="${dim ? 0.3 : 0.9}">${esc(l[2])}</text>` : "");
      }).join("") + `</svg>`;
  }
  function mapApply() {
    win.querySelectorAll(".c-graph").forEach((g) => { g.style.transform = `translate(${mv.x}px,${mv.y}px) scale(${mv.k})`; });
  }
  function mapNav() {   // owner 2026-12-03: zoom and pan the maps like the editor; nodes cannot be moved here
    win.querySelectorAll(".c-map").forEach((m) => {
      let drag = null;
      m.addEventListener("wheel", (e) => {
        e.preventDefault();
        const r = m.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
        const k2 = Math.min(3, Math.max(0.08, mv.k * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
        mv.x = x - (x - mv.x) * (k2 / mv.k); mv.y = y - (y - mv.y) * (k2 / mv.k); mv.k = k2; mapApply();
      }, { passive: false });
      m.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, ox: mv.x, oy: mv.y, moved: false, id: e.target.closest(".pipe-node")?.dataset.id }; m.setPointerCapture(e.pointerId); });
      m.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (drag.moved) { mv.x = drag.ox + dx; mv.y = drag.oy + dy; mapApply(); }
      });
      m.addEventListener("pointerup", () => {
        if (drag && !drag.moved && drag.id && drag.id in CUT) { BP = drag.id; drawAll(); }
        drag = null;
      });
      m.addEventListener("dblclick", () => { mv = null; drawMaps(); });
    });
  }
  function drawSettings() {
    const box = win.querySelector(".c-set"), n = BP && bpNode();
    if (!n) { box.innerHTML = `<div style="opacity:.75">Click a node on the left: it becomes the breakpoint. Its settings appear here, one column per side; only these can differ, so both pictures go through the exact same pipeline up to that node.</div>`; return; }
    if (BP === "bgext") {                 // DBE: method and fit detail per side (owner 12-03: it removes the nebula)
      const opt = (s, k, list) => `<select class="c-bgx" data-s="${s}" data-k="${k}">${list.map((o) =>
        `<option ${(nv(s, "bgext")[k] || "plan") === o ? "selected" : ""}>${o}</option>`).join("")}</select>`;
      box.innerHTML = `<div style="margin-bottom:6px"><b style="color:#ff8a80">Breakpoint: DBE - background extraction</b>
          <span style="opacity:.7"> · the picture right after it, through the same fixed stretch</span></div>
        <table style="border-collapse:collapse;width:100%"><tr style="opacity:.7"><th style="text-align:left">setting</th><th>A</th><th>B</th></tr>
        <tr class="c-row"><td>Method</td><td>${opt("A", "method", ["plan", "skyfit", "graxpert", "none"])}</td><td>${opt("B", "method", ["plan", "skyfit", "graxpert", "none"])}</td></tr>
        <tr class="c-row"><td>Fit detail (waves across the frame)</td><td>${opt("A", "waves", ["plan", "0.5", "0.75", "1", "1.5", "2", "3"])}</td><td>${opt("B", "waves", ["plan", "0.5", "0.75", "1", "1.5", "2", "3"])}</td></tr></table>
        <div style="opacity:.7;margin-top:6px">plan = skyfit at 1.5 waves. Fewer waves = only broad gradients come off, so a frame-filling glow stays.</div>
        <div class="c-diff" style="margin-top:6px"></div>`;
      box.querySelectorAll(".c-bgx").forEach((x) => x.addEventListener("change", () => { nv(x.dataset.s, "bgext")[x.dataset.k] = x.value; markDiff(); }));
      markDiff();
      return;
    }
    if (BP === "stack") {                 // the stack breakpoint: its controls per side, one shared sub set
      box.innerHTML = `<div style="margin-bottom:6px"><b style="color:#ff8a80">Breakpoint: Stack</b>
          <span style="opacity:.7"> · both sides re-stack the SAME subs in scratch; the masters are shown through one fixed stretch</span></div>
        <table style="border-collapse:collapse;width:100%"><tr style="opacity:.7"><th style="text-align:left">setting</th><th>A</th><th>B</th></tr>
        <tr><td>Subs (both sides)</td><td colspan="2"><input class="c-subs" type="number" min="10" max="400" value="${nv("A", "stack").subs || 40}" style="width:6em"> evenly over the production master's list</td></tr></table>
        <div style="opacity:.7;margin-top:6px">a re-stack takes minutes, not seconds (40 subs: about 5)</div>`;
      box.querySelector(".c-subs").addEventListener("change", (e) => { nv("A", "stack").subs = nv("B", "stack").subs = e.target.value; });
      return;
    }
    const ps = (n.params || []).filter((p) => p[0] && String(p[0]).startsWith("--"));
    box.innerHTML = `<div style="margin-bottom:6px"><b style="color:#ff8a80">Breakpoint: ${esc(n.title)}</b>
        <span style="opacity:.7"> · the picture is taken right after this node</span></div>` +
      (ps.length ? `<table style="border-collapse:collapse;width:100%">
        <tr style="opacity:.7"><th style="text-align:left">setting</th><th style="text-align:left">the plan</th><th>A</th><th>B</th></tr>` +
        ps.map((p) => {
          const f = String(p[0]), d = p[1] === true ? "on" : p[1] === false ? "off" : String(p[1] ?? "");
          return `<tr class="c-row" data-f="${esc(f)}"><td><code>${esc(f)}</code></td><td style="opacity:.7">${esc(d)}</td>` +
            ["A", "B"].map((s) => `<td><input class="c-val" data-s="${s}" data-f="${esc(f)}" value="${esc(nv(s, BP)[f] ?? d)}" style="width:100%;box-sizing:border-box"></td>`).join("") + `</tr>`;
        }).join("") + `</table>` : `<div style="opacity:.75">This node has no settings to change yet -- both sides would be identical.</div>`) +
      `<div class="c-diff" style="margin-top:6px"></div>`;
    markDiff();
  }
  function nodeFlags(s, n) {                 // one node's flags on side s, where it differs from the plan
    const out = [], v0 = vals[s][n.id] || {};
    if (n.id === "bgext") {                  // DBE's controls (run_pipeline steers its own background extraction)
      if (v0.method && v0.method !== "plan") out.push("--bgext-method", v0.method);
      if (v0.waves && v0.waves !== "plan") out.push("--bgext-waves", v0.waves);
      return out;
    }
    for (const p of (n.params || [])) {
      const f = String(p[0]); if (!f.startsWith("--")) continue;
      const d = p[1] === true ? "on" : p[1] === false ? "off" : String(p[1] ?? ""), v = String(v0[f] ?? d).trim();
      if (v === d) continue;
      if (v === "on") out.push(f); else if (v !== "off" && v !== "") out.push(f, v);
    }
    return out;
  }
  const upTo = () => { const ns = nodes(), i = ns.findIndex((n) => n.id === BP); return i < 0 ? [] : ns.slice(0, i + 1); };
  const stackDiff = () => false;            // shared sky removed 12-06 (not official): both sides stack alike
  function diffIds() {                       // nodes whose settings differ between A and B (the red A/B markers)
    const out = new Set(nodes().filter((n) => n.id !== "stack" && nodeFlags("A", n).join(" ") !== nodeFlags("B", n).join(" ")).map((n) => n.id));
    if (stackDiff()) out.add("stack");
    return out;
  }
  function flagsFor(s) { return upTo().flatMap((n) => nodeFlags(s, n)); }   // every change at or before the breakpoint
  function markDiff() {
    win.querySelectorAll(".c-row").forEach((r) => {
      const f = r.dataset.f, a = r.querySelector('[data-s="A"]').value, b = r.querySelector('[data-s="B"]').value;
      r.style.background = a !== b ? "rgba(255,209,102,.12)" : "";
    });
    const a = flagsFor("A"), b = flagsFor("B"), d = win.querySelector(".c-diff");
    if (d) d.innerHTML = `A: <code>${esc(a.join(" ") || "the plan")}</code> · B: <code>${esc(b.join(" ") || "the plan")}</code>` +
      (a.join(" ") === b.join(" ") && !stackDiff() ? ` <span style="color:#ffd166">-- A and B are the same; change a value on one side</span>` : "");
    drawMaps();
  }
  async function runSide(s, args, extra = {}) {
    const cap = win.querySelector(`.c-cap[data-s="${s}"]`), t0 = Date.now();
    cap.textContent = "starting…";
    const r = await fetch("/run-pipeline", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: tid(), args, stop_at: CUT[BP], preview: true, ...extra }) }).then((x) => x.json()).catch(() => ({}));
    if (!r.ok) { cap.textContent = "refused: " + (r.error || "no answer"); return null; }
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 2000));
      const j = await fetch(`/run-pipeline?job=${encodeURIComponent(r.job)}&t=${Date.now()}`, { cache: "no-store" }).then((x) => x.json()).catch(() => ({}));
      cap.textContent = `${j.state || "…"} · ${Math.round((Date.now() - t0) / 1000)} s`;
      if (j.state === "done") {
        await new Promise((ok) => { const im = new Image(); im.onload = () => { SRC[s] = im; paint(s); ok(); }; im.onerror = ok;
          im.src = `/run-pipeline?job=${encodeURIComponent(r.job)}&image=1&t=${Date.now()}`; });
        if (view.k === 1 && !view.x && !view.y) fit();
        cap.textContent = `${args.join(" ") || "the plan"} · ${Math.round((Date.now() - t0) / 1000)} s`;
        return j;
      }
      if (j.state === "failed") { cap.textContent = "failed: " + (j.line || ""); return null; }
    }
  }
  async function run() {
    const say = win.querySelector(".c-say");
    if (!BP) { say.textContent = "click a node on the left first (the breakpoint)"; return; }
    const a = BP === "stack" ? [] : flagsFor("A"), b = BP === "stack" ? [] : flagsFor("B");
    const restack = BP === "stack" || stackDiff();
    const subs = Number(nv("A", "stack").subs || 40);
    const ex = () => (restack ? { restack: true, subs } : {});
    let ja, jb;
    if (restack) {    // one after the other: two Siril stacks at once have collided before (the blanked-config incident)
      say.textContent = `re-stacking ${subs} subs per side, then on to "${bpNode().title}" -- minutes…`;
      ja = await runSide("A", a, ex()); jb = ja ? await runSide("B", b, ex()) : null;
    } else {
      say.textContent = `running both to "${bpNode().title}" (half size, ~30 s)…`;
      [ja, jb] = await Promise.all([runSide("A", a), runSide("B", b)]);
    }
    if (ja && jb) {                           // the guarantee, checked on what actually ran
      const same = JSON.stringify(ja.args.filter((x) => !a.includes(x))) === JSON.stringify(jb.args.filter((x) => !b.includes(x)));
      const what = [...diffIds()].filter((id) => upTo().some((n) => n.id === id)).map((id) => nodes().find((n) => n.id === id)?.title || id);
      say.innerHTML = same ? `✓ identical pipeline up to the breakpoint except: <b>${esc(what.join(", ") || "nothing")}</b>`
        : `<span style="color:#ff8a80">the two runs differ outside the marked nodes -- not a fair A/B</span>`;
    } else say.textContent = "";
  }
  let wipe = 0.5;
  const SRC = {};
  function paint(s) {   // the display stretch (midtone transfer + black point), one lookup table for both sides
    const im = SRC[s], c = win.querySelector(`.c-img[data-s="${s}"]`);
    if (!im) return;
    c.width = im.naturalWidth; c.height = im.naturalHeight;
    const g = c.getContext("2d"); g.drawImage(im, 0, 0);
    const st = Number(win.querySelector(".c-str").value), bk = Number(win.querySelector(".c-blk").value) / 255;
    if (st === 0 && bk === 0) { apply(); return; }
    const m = 0.5 * Math.pow(0.02, st / 100);                        // midtone 0.5 (none) .. 0.01 (strong)
    const lut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) {
      const x = Math.min(1, Math.max(0, (i / 255 - bk) / Math.max(1 - bk, 1e-6)));
      lut[i] = Math.round(255 * ((m - 1) * x) / ((2 * m - 1) * x - m));
    }
    const d = g.getImageData(0, 0, c.width, c.height), p = d.data;
    for (let i = 0; i < p.length; i += 4) { p[i] = lut[p[i]]; p[i + 1] = lut[p[i + 1]]; p[i + 2] = lut[p[i + 2]]; }
    g.putImageData(d, 0, 0); apply();
  }
  function apply() {
    win.querySelectorAll(".c-img").forEach((im) => { im.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.k})`; });
    const v = win.querySelector(".c-view"), w = v.clientWidth;
    const ca = win.querySelector('.c-img[data-s="A"]');
    ca.style.clipPath = `inset(0 ${Math.max(0, ca.width - (wipe * w - view.x) / view.k)}px 0 0)`;
    win.querySelector(".c-bar").style.left = `${wipe * 100}%`;
  }
  function syncView() {
    const v = win.querySelector(".c-view"), bar = win.querySelector(".c-bar");
    let drag = null, wiping = false;
    v.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = v.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const k2 = Math.min(16, Math.max(0.1, view.k * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
      view.x = mx - (mx - view.x) * (k2 / view.k); view.y = my - (my - view.y) * (k2 / view.k); view.k = k2; apply();
    }, { passive: false });
    bar.addEventListener("pointerdown", (e) => { wiping = true; e.stopPropagation(); bar.setPointerCapture(e.pointerId); });
    bar.addEventListener("pointermove", (e) => {
      if (!wiping) return;
      const r = v.getBoundingClientRect(); wipe = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); apply();
    });
    bar.addEventListener("pointerup", () => { wiping = false; });
    v.addEventListener("pointerdown", (e) => { if (wiping) return; drag = { x: e.clientX, y: e.clientY, ox: view.x, oy: view.y }; v.setPointerCapture(e.pointerId); });
    v.addEventListener("pointermove", (e) => { if (!drag) return; view.x = drag.ox + e.clientX - drag.x; view.y = drag.oy + e.clientY - drag.y; apply(); });
    v.addEventListener("pointerup", () => { drag = null; });
    v.addEventListener("dblclick", fit);
  }
  function fit() {
    const v = win.querySelector(".c-view"), im = SRC.A || SRC.B;
    if (!im) return;
    view.k = Math.min(v.clientWidth / im.naturalWidth, v.clientHeight / im.naturalHeight);
    view.x = (v.clientWidth - im.naturalWidth * view.k) / 2; view.y = (v.clientHeight - im.naturalHeight * view.k) / 2; apply();
  }
  window.PipelineCompare = {
    async open() {
      if (!win) build();
      win.hidden = false; win.style.display = "grid";
      await fill();
      const h = window.location.hash || "", t = (/[#&]target=([a-z0-9_]+)/i.exec(h) || [])[1], b = (/[#&]node=([a-z0-9_]+)/i.exec(h) || [])[1];
      const sel = win.querySelector(".c-tid");
      if (t && [...sel.options].some((o) => o.value === t)) sel.value = t;
      if (b && b in CUT) BP = b;
      drawAll();
    },
    // the "hidden" attribute alone does not hide it: the shared .rb-win class sets display (owner 2026-12-03: the X
    // left the compare screen lingering)
    close() { if (win) { win.hidden = true; win.style.display = "none"; } },
  };
  if (/(^|[#&])compare=1\b/i.test(window.location.hash || "")) {       // #pipelines&compare=1[&target=<id>][&node=<id>]
    const go = () => {
      const b = document.querySelector('#dev-tabs [data-tab="compare"]');
      if (document.documentElement.classList.contains("pipe-open") && b) b.click(); else setTimeout(go, 300);
    };
    setTimeout(go, 500);
  }
})();
