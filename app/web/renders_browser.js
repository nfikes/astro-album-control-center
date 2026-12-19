// FINISHED AND QUARANTINED RENDERS (owner 2026-12-02): "a file browser in [the app] ... in the pipelines tab called
// finished and quarantined renders. It allows the user to view and scroll around a full resolution image";
// "users can click images and from a drop down they can choose to add defects ... as many defect classifications
// ... quarantine those defect labeled images and queue for rerender at the decision of the user. Or suggest node
// changes in their setup to reduce that defect." Tags: <id>.defects.json beside each render (tools/defect_scan.py);
// every confirm / deny is recorded with the render's sensor readings and moves that sensor's fencepost.
(() => {
  "use strict";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let G = null, DS = null, LIST = [], CUR = null, SECTION = "review", BIN = "rate", ZOOM = "fit";
  const FOLDER = "review";                             // verdicts are recorded on the review renders
  let box = null;
  let PIPES = null;      // every pipeline, for "Open in pipeline to fine-tune" (owner 2026-12-13: a dropdown of all of them)

  const defName = (k) => (G?.terms || []).find(t => t.key === k)?.name || k;
  // One 16 px line icon per defect class (owner 12-02); class "f" = filled. Unknown keys get a plain ring.
  const ICONS = {
    quilt: '<path d="M2 2h12v12H2zM6 2v12M10 2v12M2 6h12M2 10h12"/>',
    edge_streak: '<rect x="2" y="2" width="12" height="12" rx="1"/><path d="M4.5 3c-1.6 3-1.6 7 0 10M7 3c-1.2 3-1.2 7 0 10"/>',
    cloud_banding: '<path d="M1.5 5q2.5-2 5 0t5 0 3 0M1.5 9q2.5-2 5 0t5 0 3 0M1.5 13q2.5-2 5 0t5 0 3 0"/>',
    popcorn: '<g class="f"><circle cx="4" cy="4" r="1.1"/><circle cx="10" cy="3" r="1.1"/><circle cx="7" cy="8" r="1.1"/><circle cx="12.5" cy="8.5" r="1.1"/><circle cx="3.5" cy="11.5" r="1.1"/><circle cx="9.5" cy="13" r="1.1"/></g>',
    star_imbalance: '<path class="f" d="M5 2.5l.9 1.9 2 .3-1.45 1.4.35 2L5 7.2l-1.8.9.35-2L2.1 4.7l2-.3z"/><path d="M11.5 5v9M9.5 7l2-2 2 2M9.5 12l2 2 2-2"/>',
    corner_glow: '<rect x="2" y="2" width="12" height="12" rx="1"/><g class="f"><rect x="11" y="2" width="3" height="12" opacity=".18"/><rect x="12.5" y="2" width="1.5" height="12" opacity=".3"/><g opacity=".25"><path d="M14 14L14 5A9 9 0 0 0 5 14z"/></g><g opacity=".35"><path d="M14 14L14 8A6 6 0 0 0 8 14z"/></g><g opacity=".6"><path d="M14 14L14 11A3 3 0 0 0 11 14z"/></g></g>',
    colour_mottle: '<g class="f"><ellipse cx="4.6" cy="4.8" rx="2.4" ry="1.7" opacity=".55"/><ellipse cx="11.2" cy="4.2" rx="1.8" ry="1.4" opacity=".3"/><ellipse cx="8.4" cy="9" rx="2.6" ry="1.9" opacity=".4"/><ellipse cx="3.6" cy="12" rx="1.7" ry="1.3" opacity=".3"/><ellipse cx="12.4" cy="11.8" rx="2" ry="1.6" opacity=".55"/></g>',
    colour_error: '<circle cx="6" cy="6" r="3.5"/><circle cx="10" cy="6" r="3.5"/><circle cx="8" cy="10" r="3.5"/>',
    haze: '<circle class="f" cx="8" cy="8" r="1.6"/><circle cx="8" cy="8" r="4" stroke-dasharray="1.5 1.5"/><circle cx="8" cy="8" r="6.5" stroke-dasharray="1 2"/>',
    // geometric shape (owner 12-13): a flat polygon with corners
    geometric_shape: '<path d="M3 12.5 L6 3.5 L13 5.5 L11.5 12.5 Z" stroke-width="1.6"/>',
    // star halo (owner 12-13): a star in a solid ring (light or dark), unlike haze's soft dashed fall-off
    overprocessed: '<path d="M2.2 11.5 A6 6 0 0 1 13.8 11.5"/><path d="M8 11.5 L12.4 6.4" stroke-width="1.8"/><circle class="f" cx="8" cy="11.5" r="1.5"/>',
    star_halo: '<circle class="f" cx="8" cy="8" r="1.7"/><circle cx="8" cy="8" r="4.3" stroke-width="1.8"/><circle cx="8" cy="8" r="6.6" opacity=".4"/>',
    dim: '<circle cx="8" cy="8" r="3.2"/><path class="f" d="M8 4.8a3.2 3.2 0 0 0 0 6.4z"/><path d="M8 1.2v1.6M8 13.2v1.6M1.2 8h1.6M13.2 8h1.6"/>',
    soft_stars: '<circle cx="8" cy="8" r="5.5" stroke-dasharray="2 1.5"/><circle cx="8" cy="8" r="3" stroke-dasharray="1.5 1.5"/><circle class="f" cx="8" cy="8" r="1"/>',
    core_blowout: '<path d="M1.5 13.5h1.6C5 13.5 5.4 4 6.6 4h2.8c1.2 0 1.6 9.5 3.5 9.5h1.6"/><path d="M6.6 4Q8 .2 9.4 4" stroke-dasharray="1 1.2" opacity=".55"/>',
    missing_frames: '<path d="M3 13.5L9 2.5M7 13.5L13 2.5"/>',
    pin_framing: '<rect x="2" y="2" width="12" height="12" rx="1"/><path d="M8 5.5v5M5.5 8h5"/><circle class="f" cx="11.2" cy="4.8" r="1.5"/>',
    obstruction: '<path d="M8 1.8l4 6H9.6l3 4.2H3.4l3-4.2H4z"/><path d="M8 12v2.5"/>',
    trail: '<path d="M2 13.5L14 2.5"/><circle class="f" cx="4.5" cy="4.5" r=".9"/><circle class="f" cx="11.5" cy="11.5" r=".9"/>',
    noise: '<g class="f"><rect x="1.5" y="1.5" width="2" height="2" opacity="0.16"/><rect x="1.5" y="5.5" width="2" height="2" opacity="0.50"/><rect x="1.5" y="9.5" width="2" height="2" opacity="0.37"/><rect x="1.5" y="11.5" width="2" height="2" opacity="0.20"/><rect x="3.5" y="1.5" width="2" height="2" opacity="0.34"/><rect x="3.5" y="5.5" width="2" height="2" opacity="0.26"/><rect x="3.5" y="11.5" width="2" height="2" opacity="0.25"/><rect x="3.5" y="13.5" width="2" height="2" opacity="0.74"/><rect x="5.5" y="3.5" width="2" height="2" opacity="0.09"/><rect x="5.5" y="5.5" width="2" height="2" opacity="0.47"/><rect x="5.5" y="7.5" width="2" height="2" opacity="0.92"/><rect x="5.5" y="9.5" width="2" height="2" opacity="0.41"/><rect x="5.5" y="11.5" width="2" height="2" opacity="0.23"/><rect x="5.5" y="13.5" width="2" height="2" opacity="0.96"/><rect x="7.5" y="3.5" width="2" height="2" opacity="0.78"/><rect x="7.5" y="5.5" width="2" height="2" opacity="0.14"/><rect x="7.5" y="11.5" width="2" height="2" opacity="0.15"/><rect x="7.5" y="13.5" width="2" height="2" opacity="0.72"/><rect x="9.5" y="1.5" width="2" height="2" opacity="0.06"/><rect x="9.5" y="3.5" width="2" height="2" opacity="0.42"/><rect x="9.5" y="5.5" width="2" height="2" opacity="0.49"/><rect x="9.5" y="7.5" width="2" height="2" opacity="0.21"/><rect x="9.5" y="9.5" width="2" height="2" opacity="0.38"/><rect x="11.5" y="1.5" width="2" height="2" opacity="0.08"/><rect x="11.5" y="3.5" width="2" height="2" opacity="0.54"/><rect x="11.5" y="5.5" width="2" height="2" opacity="0.26"/><rect x="11.5" y="7.5" width="2" height="2" opacity="0.16"/><rect x="11.5" y="9.5" width="2" height="2" opacity="0.42"/><rect x="11.5" y="11.5" width="2" height="2" opacity="0.28"/><rect x="11.5" y="13.5" width="2" height="2" opacity="0.15"/><rect x="13.5" y="1.5" width="2" height="2" opacity="0.69"/><rect x="13.5" y="3.5" width="2" height="2" opacity="0.56"/><rect x="13.5" y="5.5" width="2" height="2" opacity="0.10"/><rect x="13.5" y="7.5" width="2" height="2" opacity="0.41"/><rect x="13.5" y="9.5" width="2" height="2" opacity="0.36"/><rect x="13.5" y="11.5" width="2" height="2" opacity="0.81"/><rect x="13.5" y="13.5" width="2" height="2" opacity="0.60"/></g>',
    pastel_detail: '<path d="M2.5 13.5c2-1.2 3-3 5-3s3 1.8 6 .8"/><path d="M9.8 2.5l3.2 3.2-4 4-3.2-3.2z"/>',
    barrel_flare: '<path d="M2.5 2.5a7.5 7.5 0 0 1 0 11M5 4.2a5 5 0 0 1 0 7.6M7.5 5.8a2.6 2.6 0 0 1 0 4.4"/>',
    _: '<circle cx="8" cy="8" r="5"/>',
  };
  const icon = (k) => `<svg class="rb-ic" viewBox="0 0 16 16" aria-hidden="true">${ICONS[k] || ICONS._}</svg>`;


  async function json(u, opt) { const r = await fetch(u, { cache: "no-store", ...opt }); return r.json(); }   // never a stale tag list

  // Suggested node changes: the nodes whose measured datasheet moves this defect's sensor toward the clean side.
  function suggest(tag) {
    const out = [];
    const g = (G?.terms || []).find(t => t.key === tag.defect);
    if (tag.sensor && DS?.nodes) {
      const want = tag.direction === "higher" ? -1 : 1;              // a "higher = defect" sensor must go down
      for (const [k, n] of Object.entries(DS.nodes)) {
        const s = n.sensors?.[tag.sensor];
        if (s && Math.sign(s.median_rel) === want && Math.abs(s.median_rel) >= 0.05)
          out.push({ txt: `${n.label}: raise ${n.knob} (${tag.sensor} ${s.median_rel > 0 ? "+" : ""}${Math.round(s.median_rel * 100)}% over its range)`, m: Math.abs(s.median_rel) });
      }
      out.sort((a, b) => b.m - a.m);
    }
    const lines = out.slice(0, 2).map(x => x.txt);
    if (g?.node) lines.push(`Fixed in: ${g.node}`);
    return lines;
  }

  // Hover a defect label (panel, dropdown, list chip): a small card with the Glossary's example picture
  let tip = null;
  function showTip(key, e) {
    const t = (G?.terms || []).find(x => x.key === key);
    if (!t) return;
    if (!tip) { tip = document.createElement("div"); tip.className = "rb-tip"; document.body.appendChild(tip); }
    const d = String(t.def || "");
    tip.innerHTML = `${t.example ? `<img src="/${encodeURI(t.example)}" alt="">` : ""}<div class="rb-tip-t"><b>${icon(t.key)} ${esc(t.name)}</b>
      <span>${esc(d.length > 150 ? d.slice(0, 147) + "…" : d)}</span></div>`;
    tip.hidden = false;
    moveTip(e);
  }
  function moveTip(e) {
    if (!tip || tip.hidden) return;
    const w = tip.offsetWidth || 260, h = tip.offsetHeight || 220;
    let x = e.clientX + 18, y = e.clientY + 14;
    if (x + w > innerWidth - 8) x = e.clientX - w - 18;           // near the right edge: open to the left, over the picture
    if (y + h > innerHeight - 8) y = innerHeight - h - 8;
    tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
  }
  const hideTip = () => { if (tip) tip.hidden = true; };
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (el && box && box.contains(el)) showTip(el.dataset.tip, e);
  });
  document.addEventListener("mousemove", (e) => { if (tip && !tip.hidden) e.target.closest?.("[data-tip]") ? moveTip(e) : hideTip(); });
  document.addEventListener("pointerdown", hideTip, true);

  function build() {
    box = document.createElement("div");
    box.id = "rb-win";
    box.className = "rb-win";
    box.hidden = true;
    box.innerHTML = `
      <div class="rb-bar">
        <b>Renders</b>
        <select id="rb-section" title="Section: Review renders = freshly pipelined renders to rate; Album renders = the published photos"><option value="review">Review renders</option><option value="album">Album renders</option></select>
        <select id="rb-bin" title="Precheck bin"><option value="rate">To rate</option><option value="confirm">Confirm: staged for the album</option><option value="deny">Deny: re-render queue</option></select>
        <span id="rb-shipbox" class="rb-shipbox">
          <button type="button" class="btn rb-ship" id="rb-ship" title="Ship the Confirm bin to the album: the same run as the System drawer's Ship to album. The bin empties itself as each photo ships.">🚀 Ship to album</button>
          <button type="button" class="btn rb-ship-sure" id="rb-ship-sure">Are you sure?</button>
          <button type="button" class="btn" id="rb-ship-no">Cancel</button>
          <span id="rb-ship-msg" class="rb-mute rb-shipmsg" role="status"></span>
        </span>
        <span id="rb-count" class="rb-mute"></span>
        <span class="rb-spacer"></span>
        <select id="rb-zoom" title="Zoom"><option value="fit">Fit</option><option value="0.25">25%</option><option value="0.5">50%</option><option value="1">100%</option><option value="2">200%</option></select>
        <button class="settings-close" id="rb-close" aria-label="Close renders">✕</button>
      </div>
      <div class="rb-main">
        <ul id="rb-list" class="rb-list"></ul>
        <div id="rb-view" class="rb-view"><div class="rb-empty">Pick a render.</div></div>
        <aside id="rb-tags" class="rb-tags"></aside>
      </div>`;
    document.body.appendChild(box);
    box.querySelector("#rb-close").onclick = () => { if (devOn) showTab("editor"); else box.hidden = true; };
    box.querySelector("#rb-section").onchange = (e) => { SECTION = e.target.value; box.querySelector("#rb-bin").hidden = SECTION === "album"; box.querySelector("#rb-shipbox").style.visibility = SECTION === "album" ? "hidden" : ""; CUR = null; load(); };
    box.querySelector("#rb-bin").onchange = (e) => { BIN = e.target.value; CUR = null; load(); };
    box.querySelector("#rb-zoom").onchange = (e) => { ZOOM = e.target.value; applyZoom(); };
    box.querySelector("#rb-list").onclick = (e) => { const li = e.target.closest("li[data-id]"); if (li) pick(li.dataset.id); };
    // drag (mouse, pen or finger) to pan; the wheel zooms about the cursor; double-click toggles Fit / 100%
    const v = box.querySelector("#rb-view");
    let drag = null;
    v.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, l: v.scrollLeft, t: v.scrollTop };
      v.setPointerCapture(e.pointerId); v.classList.add("rb-drag"); e.preventDefault();
    });
    v.addEventListener("pointermove", (e) => {
      if (drag && e.pointerId === drag.id) { v.scrollLeft = drag.l - (e.clientX - drag.x); v.scrollTop = drag.t - (e.clientY - drag.y); }
    });
    const end = () => { drag = null; v.classList.remove("rb-drag"); };
    v.addEventListener("pointerup", end); v.addEventListener("pointercancel", end);
    v.addEventListener("wheel", (e) => {
      if (!box.querySelector("#rb-img")?.naturalWidth) return;
      e.preventDefault();
      setScale(K * (e.deltaY < 0 ? 1.21 : 1 / 1.21), e.clientX, e.clientY);
    }, { passive: false });
    v.addEventListener("dblclick", (e) => { setScale(Math.abs(K - 1) < 0.01 ? fitK() : 1, e.clientX, e.clientY); });

    // SHIP TO ALBUM (owner 2026-12-13): "There should be a ship to Album button next to the confirm: staged for the
    // album dropdown that has a 'Are You Sure' secondary button to add new images to the album. This way the flow is
    // streamlined." The same run as the System drawer's Ship to album (its stages, POST /system-run); Ship ships the
    // Confirm bin and the bin empties itself. The second press is in the page, never a browser dialog.
    const SHIP_STAGES = ["ship", "showcase", "version", "band", "check"];   // app.js SYS_WORKFLOW "ship"
    const shipBtn = box.querySelector("#rb-ship"), sureBtn = box.querySelector("#rb-ship-sure"),
      noBtn = box.querySelector("#rb-ship-no"), shipMsg = box.querySelector("#rb-ship-msg");
    const showEl = (el, on) => { el.style.display = on ? "" : "none"; };
    let sureTimer = null;
    const shipReset = () => { clearTimeout(sureTimer); showEl(sureBtn, false); showEl(noBtn, false); showEl(shipBtn, true); };
    shipReset();
    shipBtn.onclick = async () => {
      let n = 0;
      try { n = ((await json("/renders?bin=confirm")).renders || []).length; } catch (e) { n = 0; }
      if (!n) { shipMsg.textContent = "The Confirm bin is empty: nothing to ship."; return; }
      sureBtn.textContent = `Are you sure? Ship ${n} photo${n === 1 ? "" : "s"} to the album`;
      showEl(shipBtn, false); showEl(sureBtn, true); showEl(noBtn, true); shipMsg.textContent = "";
      sureTimer = setTimeout(shipReset, 10000);           // an unanswered "Are you sure?" goes away by itself
    };
    noBtn.onclick = shipReset;
    sureBtn.onclick = async () => {
      shipReset(); shipBtn.disabled = true; shipMsg.textContent = "Shipping…";
      try {
        const r = await fetch("/system-run", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stages: SHIP_STAGES }) });
        const j = await r.json();
        if (!j.ok) throw new Error(j.error || `HTTP ${r.status}`);
        setTimeout(shipWatch, 1500);
      } catch (e) { shipBtn.disabled = false; shipMsg.textContent = "Ship did not start: " + (e && e.message || e); }
    };
    async function shipWatch() {
      let j = null;
      try { j = await (await fetch(`/system-status?cb=${Date.now()}`)).json(); } catch (e) { j = null; }
      if (!j || !j.ok || j.running) {
        const st = (j && j.status) || {};
        const cur = SHIP_STAGES.find(k => st[k] && st[k].started && !st[k].finished);
        shipMsg.textContent = "Shipping…" + (cur ? ` (${cur})` : "");
        setTimeout(shipWatch, 3000);
        return;
      }
      shipBtn.disabled = false;
      const bad = SHIP_STAGES.find(k => j.status && j.status[k] && j.status[k].ok === false);
      let left = 0;
      try { left = ((await json("/renders?bin=confirm")).renders || []).length; } catch (e) { left = 0; }
      shipMsg.textContent = bad ? `Ship stopped at "${bad}": its log is in the System drawer.`
        : left ? `Shipped. ${left} stayed in Confirm (not shipped: see the ship log).` : "Shipped. The Confirm bin is empty.";
      load();
    }

    // CROSSHAIRS (owner 2026-12-13): "Add a little button in image inspector which allows you to in addition to adding
    // defects, add crosshairs just like the anomaly pinpointer, this type of targeted defect ships with the defect
    // JSON that goes with the deny image." ⌖ arms clicks on the picture; each crosshair is numbered and carries a note
    // (the pinpointer's look: yellow, blue when picked); a click on one picks it, right-click removes it.
    // EDGES (owner 2026-12-13): "Set up a system that allows me to draw edges over the images where I see the shape
    // then you use a color probe to map the shape as a 3 d topology and you'll see the shape." ✎ arms drawing: a drag
    // on the picture draws a stroke (instead of panning); each stroke is numbered, carries a note and rides in the
    // photo's defects JSON (To rate and Deny); tools/shape_probe.py reads it.
    const toImg = (e) => {
      const img = box.querySelector("#rb-img"), r = img.getBoundingClientRect();
      return [(e.clientX - r.left) / r.width * img.naturalWidth - 0.5, (e.clientY - r.top) / r.height * img.naturalHeight - 0.5];
    };
    v.addEventListener("pointerdown", (e) => {
      if (!DRAWING || !edgeEditable() || e.button !== 0) return;
      const img = box.querySelector("#rb-img"); if (!img?.naturalWidth) return;
      const r = img.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
      STROKE = { id: e.pointerId, pts: [toImg(e)] };
      v.setPointerCapture(e.pointerId); e.stopPropagation(); e.preventDefault();
      drawEdges();
    }, true);
    v.addEventListener("pointermove", (e) => {
      if (!STROKE || e.pointerId !== STROKE.id) return;
      const q = toImg(e), l = STROKE.pts[STROKE.pts.length - 1];
      if (Math.hypot(q[0] - l[0], q[1] - l[1]) * K >= 3) { STROKE.pts.push(q); drawEdges(); }
      e.stopPropagation();
    }, true);
    const endStroke = (e) => {
      if (!STROKE || e.pointerId !== STROKE.id) return;
      const s = STROKE; STROKE = null; e.stopPropagation();
      let len = 0;
      for (let i = 1; i < s.pts.length; i++) len += Math.hypot(s.pts[i][0] - s.pts[i - 1][0], s.pts[i][1] - s.pts[i - 1][1]);
      if (s.pts.length >= 2 && len >= 6) addEdge(s.pts); else drawEdges();
    };
    v.addEventListener("pointerup", endStroke, true);
    v.addEventListener("pointercancel", endStroke, true);
    let down = null;
    v.addEventListener("pointerdown", (e) => {
      down = e.button === 0 ? { x: e.clientX, y: e.clientY, pin: e.target.closest?.(".rb-pin")?.dataset.n } : null;
    }, true);
    v.addEventListener("pointerup", (e) => {
      const d0 = down; down = null;
      if (!d0 || Math.hypot(e.clientX - d0.x, e.clientY - d0.y) > 4) return;      // a drag pans, it never pins
      if (d0.pin) { PICKED = Number(d0.pin); drawPins(); drawTags(); box.querySelector(`.rb-pinnote[data-n="${PICKED}"]`)?.focus(); return; }
      if (!PINNING || !pinEditable()) return;
      const img = box.querySelector("#rb-img"); if (!img?.naturalWidth) return;
      const r = img.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
      addPin((e.clientX - r.left) / r.width * img.naturalWidth - 0.5, (e.clientY - r.top) / r.height * img.naturalHeight - 0.5);
    });
    v.addEventListener("contextmenu", (e) => {
      const p = e.target.closest?.(".rb-pin");
      if (!p) return;
      e.preventDefault();
      if (pinEditable()) removePin(Number(p.dataset.n));
    });
  }

  let PINNING = false, PICKED = 0;
  const pinEditable = () => SECTION === "review" && BIN === "rate" && CUR && !CUR.decision;
  let DRAWING = false, EPICK = 0, STROKE = null;
  const edgeEditable = () => SECTION === "review" && (BIN === "rate" || BIN === "deny") && CUR;
  function drawEdges() {
    const v = box?.querySelector("#rb-view"), img = box?.querySelector("#rb-img");
    if (!v) return;
    v.classList.toggle("rb-drawing", DRAWING && edgeEditable());
    v.querySelector(".rb-edges")?.remove();
    if (!CUR || !img || !img.naturalWidth || SECTION === "album") return;
    const host = box.querySelector("#rb-cmp") || img, W = img.naturalWidth, H = img.naturalHeight;
    const all = [...(CUR.edges || []), ...(STROKE ? [{ n: 0, pts: STROKE.pts }] : [])];
    if (!all.length) return;
    const line = (q) => q.pts.map(([x, y]) => `${(x + 0.5).toFixed(1)},${(y + 0.5).toFixed(1)}`).join(" ");
    const svg = `<svg class="rb-edges" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"
        style="left:${host.offsetLeft}px;top:${host.offsetTop}px;width:${Math.round(W * K)}px;height:${Math.round(H * K)}px">
      ${all.map(q => `<g class="${q.n === EPICK ? "on" : ""}${q.n === 0 ? " live" : ""}"><polyline class="bg" points="${line(q)}"/>
        <polyline class="fg" points="${line(q)}"/>${q.n ? `<text x="${q.pts[0][0] + 0.5}" y="${q.pts[0][1] + 0.5}"
        font-size="${Math.round(14 / K)}" dx="${Math.round(6 / K)}" dy="${Math.round(-6 / K)}">✎${q.n}</text>` : ""}</g>`).join("")}</svg>`;
    v.insertAdjacentHTML("beforeend", svg);
  }
  async function saveEdge(q, op) {
    let r;
    try {
      r = await json("/defect-verdict", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder: FOLDER, id: CUR.id, defect: "edge", verdict: op, side: { ...q, bin: BIN } }) });
    } catch (e) { r = { ok: false, why: String(e && e.message || e) }; }
    if (!r.ok) box.querySelector("#rb-tags .rb-h")?.insertAdjacentHTML("beforeend", ` <span class="rb-err">edge not saved: ${esc(r.why)}</span>`);
    return !!r.ok;
  }
  function addEdge(pts) {
    const img = box.querySelector("#rb-img");
    const n = Math.max(0, ...(CUR.edges || []).map(q => q.n)) + 1;
    const step = Math.max(1, Math.ceil(pts.length / 400));
    const keep = pts.filter((_, i) => i % step === 0 || i === pts.length - 1);
    const q = { n, pts: keep.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]), note: "",
                w: img.naturalWidth, h: img.naturalHeight };
    CUR.edges = [...(CUR.edges || []), q];
    EPICK = n;
    saveEdge(q, "edge");
    drawEdges(); drawTags();
    box.querySelector(`.rb-edgenote[data-n="${n}"]`)?.focus();
  }
  function removeEdge(n) {
    const q = (CUR.edges || []).find(x => x.n === n);
    if (!q) return;
    CUR.edges = CUR.edges.filter(x => x.n !== n);
    if (EPICK === n) EPICK = 0;
    saveEdge(q, "unedge");
    drawEdges(); drawTags();
  }
  function drawPins() {
    drawEdges();
    const v = box?.querySelector("#rb-view"), img = box?.querySelector("#rb-img");
    if (!v) return;
    v.classList.toggle("rb-pinning", PINNING && pinEditable());
    v.querySelectorAll(".rb-pin").forEach(p => p.remove());
    if (!CUR || !img || !img.naturalWidth || SECTION === "album") return;
    const host = box.querySelector("#rb-cmp") || img;
    for (const p of CUR.pins || []) {
      const el = document.createElement("div");
      el.className = "rb-pin" + (p.n === PICKED ? " on" : "");
      el.dataset.n = p.n;
      el.style.left = (host.offsetLeft + (p.x + 0.5) * K) + "px";
      el.style.top = (host.offsetTop + (p.y + 0.5) * K) + "px";
      el.title = `Crosshair ${p.n}${p.note ? ": " + p.note : ""} (click: pick · right-click: remove)`;
      el.innerHTML = `<svg width="46" height="46" viewBox="-23 -23 46 46" aria-hidden="true">
          <path class="bg" d="M-22 0H-6M6 0H22M0 -22V-6M0 6V22"/><path class="fg" d="M-22 0H-6M6 0H22M0 -22V-6M0 6V22"/></svg>
        <i class="rb-pin-hit"></i><b>${p.n}</b>${p.note ? `<span>${esc(p.note)}</span>` : ""}`;
      v.appendChild(el);
    }
  }
  async function savePin(p, op) {
    let r;
    try {
      r = await json("/defect-verdict", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder: FOLDER, id: CUR.id, defect: "crosshair", verdict: op, side: p }) });
    } catch (e) { r = { ok: false, why: String(e && e.message || e) }; }
    if (!r.ok) box.querySelector("#rb-tags .rb-h")?.insertAdjacentHTML("beforeend", ` <span class="rb-err">crosshair not saved: ${esc(r.why)}</span>`);
    return !!r.ok;
  }
  function addPin(x, y) {
    const img = box.querySelector("#rb-img");
    const n = Math.max(0, ...(CUR.pins || []).map(p => p.n)) + 1;
    const p = { n, x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, note: "", w: img.naturalWidth, h: img.naturalHeight };
    CUR.pins = [...(CUR.pins || []), p];
    PICKED = n;
    savePin(p, "pin");
    drawPins(); drawTags();
    box.querySelector(`.rb-pinnote[data-n="${n}"]`)?.focus();
  }
  function removePin(n) {
    const p = (CUR.pins || []).find(q => q.n === n);
    if (!p) return;
    CUR.pins = CUR.pins.filter(q => q.n !== n);
    if (PICKED === n) PICKED = 0;
    savePin(p, "unpin");
    drawPins(); drawTags();
  }

  let K = 1;                                           // the shown scale (1 = 100%)
  let SPLIT = 50;                                      // before / after line, % from the left (kept between photos)
  function setSplit(x) {
    SPLIT = Math.round(Math.min(100, Math.max(0, x)) * 10) / 10;
    box.querySelector("#rb-cmp")?.style.setProperty("--x", SPLIT + "%");
    const r = box.querySelector("#rb-x"); if (r && Number(r.value) !== SPLIT) r.value = SPLIT;
  }
  // owner 2026-12-13: "To rate folder should also have a slider for before and after but the slider operates with
  // arrow keys" / "Same with the confirm batch". Right / Left move the line (Shift: 1% steps, else 5%); + / - too.
  // Esc ends crosshair placing.
  window.addEventListener("keydown", (e) => {
    if (!box || box.hidden) return;
    if (e.key === "Escape" && (PINNING || DRAWING)) { PINNING = false; DRAWING = false; drawPins(); drawTags(); return; }
    if (!box.querySelector("#rb-cmp")) return;
    if (e.target.closest?.("input:not(#rb-x), select, textarea")) return;
    if (e.target.id === "rb-x" && e.key.startsWith("Arrow")) return;   // the focused slider moves itself
    const up = e.key === "ArrowRight" || e.key === "+" || e.key === "=" || e.code === "NumpadAdd";
    const dn = e.key === "ArrowLeft" || e.key === "-" || e.key === "_" || e.code === "NumpadSubtract";
    if (!up && !dn) return;
    e.preventDefault();
    setSplit(SPLIT + (up ? 1 : -1) * (e.shiftKey ? 1 : 5));
  });
  function fitK() {
    const img = box.querySelector("#rb-img"), v = box.querySelector("#rb-view");
    return Math.min(v.clientWidth / img.naturalWidth, v.clientHeight / img.naturalHeight);
  }
  // Zoom to k, keeping the picture point under (cx, cy) where it is (no anchor: the view's centre).
  function setScale(k, cx, cy) {
    const img = box.querySelector("#rb-img"), v = box.querySelector("#rb-view");
    if (!img || !img.naturalWidth) return;
    const f = fitK();
    k = Math.min(4, Math.max(Math.min(f, 1), k));
    const r = v.getBoundingClientRect();
    const px = (cx ?? r.left + v.clientWidth / 2) - r.left, py = (cy ?? r.top + v.clientHeight / 2) - r.top;
    const host = box.querySelector("#rb-cmp") || img;   // the slider's box carries both pictures
    const ix = (v.scrollLeft + px - host.offsetLeft) / K, iy = (v.scrollTop + py - host.offsetTop) / K;
    K = k;
    host.style.width = Math.round(img.naturalWidth * K) + "px";
    host.style.height = Math.round(img.naturalHeight * K) + "px";
    v.scrollLeft = ix * K + host.offsetLeft - px;
    v.scrollTop = iy * K + host.offsetTop - py;
    const sel = box.querySelector("#rb-zoom"), near = [...sel.options].find(o => o.value !== "custom" && Math.abs((o.value === "fit" ? f : Number(o.value)) - K) < 0.005);
    let c = sel.querySelector('option[value="custom"]');
    if (near) { sel.value = near.value; c?.remove(); }
    else { if (!c) { c = document.createElement("option"); c.value = "custom"; sel.appendChild(c); } c.textContent = Math.round(K * 100) + "%"; sel.value = "custom"; }
    ZOOM = sel.value;
    drawPins();
  }

  async function open() {
    if (!box) build();
    box.hidden = false;
    if (!G) try { G = await json("/data/glossary.json"); } catch (e) { G = { terms: [] }; }
    if (!DS) try { DS = await json("/data/node_datasheets.json"); } catch (e) { DS = null; }
    load();
  }

  async function load() {
    try { LIST = (await json(`/renders?bin=${SECTION === "album" ? "album" : BIN}`)).renders || []; } catch (e) { LIST = []; }
    drawList();
    if (CUR && !LIST.find(r => r.id === CUR.id)) CUR = null;
    if (CUR) pick(CUR.id);
  }

  // Confirm bin: would this photo be added to the album, or replace the one there now?
  const badge = (r) => SECTION === "review" && BIN === "confirm"
    ? ((r.kind ? r.kind === "override" : !!r.before) ? ` <span class="rb-badge rb-ovr" title="Replaces the photo in the album now">[OVERRIDE]</span>`
                : ` <span class="rb-badge rb-new" title="Not in the album yet: a new photo">[NEW!]</span>`) : "";

  // Confirm bin: integration time gained over the album photo it would replace (owner 12-02)
  const hrs = (h) => h == null ? "?" : h >= 1 ? `${h.toFixed(1)} h` : `${Math.round(h * 60)} min`;
  const gain = (r) => {
    if (!(SECTION === "review" && BIN === "confirm") || r.hours == null) return "";
    if (r.kind !== "override") return ` <span class="rb-gain">${hrs(r.hours)}</span>`;
    if (r.album_hours == null) return "";
    const d = r.hours - r.album_hours;
    return ` <span class="rb-gain${d > 0.005 ? "" : " rb-mute"}">${d > 0.005 ? "+" + hrs(d) : "±0"}</span>`;
  };

  function drawList() {
    const rows = LIST;
    const nq = LIST.filter(r => r.status === "quarantined").length;
    box.querySelector("#rb-count").textContent = `${LIST.length} photos` + (SECTION === "review" && BIN === "rate" ? ` · ${nq} with open labels` : "");
    box.querySelector("#rb-list").innerHTML = rows.map(r => {
      const open = r.tags.filter(t => ["suspected", "recheck", "confirmed"].includes(t.status));
      return `<li data-id="${esc(r.id)}" class="${CUR && CUR.id === r.id ? "on" : ""}">
        <span class="rb-id">${esc(r.name || r.id)}</span>${badge(r)}${gain(r)}${r.queued ? `<span class="rb-q" title="Queued for re-render">⟳</span>` : ""}
        <span class="rb-chips">${open.map(t => `<i class="rb-chip rb-${t.status}" data-tip="${esc(t.defect)}">${esc(defName(t.defect))}</i>`).join("")}</span></li>`;
    }).join("") || `<li class="rb-mute">None.</li>`;
  }

  function pick(id) {
    CUR = LIST.find(r => r.id === id);
    if (!CUR) return;
    PICKED = 0; PINNING = false;
    const v = box.querySelector("#rb-view");
    K = 1;                                             // a fresh picture shows at its own size until it is fitted
    // owner 2026-12-13: "when you zoom into an image and then flip to the next image the viewing screen is black until
    // you zoom out or in ... the system should actually reset the zoom". A wheel/pinch zoom left ZOOM "custom", which
    // applyZoom skips, so the new picture got no size and kept the old picture's scroll. Every new photo starts fitted.
    ZOOM = "fit";
    const zs = box.querySelector("#rb-zoom");
    if (zs) { zs.querySelector('option[value="custom"]')?.remove(); zs.value = "fit"; }
    v.scrollLeft = 0; v.scrollTop = 0;
    const cmpBin = BIN === "confirm" || BIN === "rate";          // owner 2026-12-13: To rate compares with the album too
    // owner 2026-12-13: an album photo against its own before (the raw member of its pair)
    const alb = SECTION === "album";
    const rightCap = alb ? "processed" : BIN === "rate" ? "new render" : "staged";
    const leftCap = alb ? "before" : "album now";
    v.innerHTML = CUR.before && (alb || (SECTION === "review" && cmpBin))
      ? `<div id="rb-cmp" class="rb-cmp" style="--x:${SPLIT}%">
           <img id="rb-img" src="${esc(CUR.url)}" alt="${esc(CUR.id)} ${rightCap}" draggable="false">
           <img id="rb-before" src="${esc(CUR.before)}" alt="${esc(CUR.id)} ${leftCap}" draggable="false">
           <div class="rb-split"></div>
           <span class="rb-cap rb-cap-l">${leftCap}</span><span class="rb-cap rb-cap-r">${rightCap}</span>
         </div>`
      : `<img id="rb-img" src="${esc(CUR.url)}" alt="${esc(CUR.id)}" draggable="false">`;

    const im = box.querySelector("#rb-img");
    im.onload = () => { applyZoom(); drawPins(); };
    if (im.complete && im.naturalWidth) im.onload();   // already in the cache: size it now
    drawTags();
    drawList();
  }

  function applyZoom() {
    const img = box?.querySelector("#rb-img");
    if (!img || !img.naturalWidth || ZOOM === "custom") return;
    setScale(ZOOM === "fit" ? fitK() : Number(ZOOM));
  }

  // Owner 12-02: one red / green pair for the PHOTO (top right): Confirm puts it in the staging pile, Deny sends it
  // back for a re-render. Each defect is a LABEL: "+ Add defect label" and one "Remove label" button per label.
  const SRC = { "sensor": "the sensors", "owner 12-01": "your 12-01 review", "owner": "you" };
  function drawTags() {
    const el = box.querySelector("#rb-tags");
    if (SECTION === "album") {                         // the published photo: view only
      el.innerHTML = `<div class="rb-h"><span>${esc(CUR.name)}</span></div><div class="rb-mute">In the album (photos/).</div>
        ${CUR.before ? `<div class="rb-slide"><span>before</span><input type="range" id="rb-x" min="0" max="100" step="1" value="${SPLIT}" aria-label="Before / after split"><span>processed</span></div>
          <div class="rb-mute">Left of the line: the raw stack before processing · right: the album photo. Keys <b>←</b> / <b>→</b> move the line.</div>` : ""}`;
      el.querySelector("#rb-x")?.addEventListener("input", (e) => setSplit(Number(e.target.value)));
      return;
    }
    const labels = CUR.tags.filter(t => ["suspected", "recheck", "confirmed"].includes(t.status));
    const have = new Set(labels.map(t => t.defect));
    const opts = (G?.terms || []).filter(t => t.kind === "defect" && !have.has(t.key))
      .map(t => `<li role="option" tabindex="-1" data-key="${esc(t.key)}" data-tip="${esc(t.key)}">${icon(t.key)}<span>${esc(t.name)}</span></li>`).join("");
    const rate = BIN === "rate" && !CUR.decision;
    const head = BIN === "confirm" ? `<span class="rb-st rb-confirmed">staged for the album</span>`
      : BIN === "deny" ? `<span class="rb-st rb-denied">queued for re-render</span>` : `<span class="rb-st rb-${esc(CUR.status)}">to rate</span>`;
    el.innerHTML = `
      <div class="rb-h">
        <span>${esc(CUR.name || CUR.id)} · ${head}</span>
        ${rate ? `<span class="rb-decide">
          <button class="btn rb-deny" data-photo="denied" title="Deny: its labels are recorded as real and it goes to the re-render queue (the Deny bin)">✕ Deny</button>
          <button class="btn rb-ok" data-photo="confirmed" title="Confirm: staged for the album (the Confirm bin); labels left on it are recorded as not there">✓ Confirm</button>
        </span>` : ""}
      </div>
      ${BIN === "confirm" && CUR.hours != null ? `<div class="rb-hours">Integration: <b>${hrs(CUR.hours)}</b> (${CUR.subs} subs)${CUR.kind === "override" && CUR.album_hours != null
          ? ` · album photo ≈ ${hrs(CUR.album_hours)} (${CUR.album_subs} subs) · <b>${CUR.hours - CUR.album_hours > 0.005 ? "+" + hrs(CUR.hours - CUR.album_hours) : "no"} added</b>` : ""}</div>` : ""}
      ${BIN === "confirm" || BIN === "rate" ? (CUR.before ? `<div class="rb-slide">
          <span>album now</span><input type="range" id="rb-x" min="0" max="100" step="1" value="${SPLIT}" aria-label="Before / after split"><span>${BIN === "rate" ? "new render" : "staged"}</span>
        </div><div class="rb-mute">Left of the line: the album's photo now · right: this ${BIN === "rate" ? "new" : "staged"} render. Keys <b>←</b> / <b>→</b> move the line (Shift: finer).</div>`
        : `<div class="rb-mute">Not in the album yet: it would be a new photo.</div>`) : ""}
      ${BIN === "deny" ? `<div class="rb-mute">${esc(CUR.queued || "")}</div>
        <select class="rb-tune" id="rb-tune" title="Open this photo in a pipeline: the nodes its labels point to are yellow, each with the value other photos were fixed with">
          <option value="">🧩 Open in pipeline to fine-tune…</option>${(PIPES || []).map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("")}</select>` : ""}
      ${labels.map(t => `
        <div class="rb-tag">
          <div class="rb-lab"><b data-tip="${esc(t.defect)}">${icon(t.defect)} ${esc(defName(t.defect))}</b>${t.side ? ` <span class="rb-mute">(${esc(t.side)})</span>` : ""}
            ${rate && t.defect === "star_imbalance" ? `<button class="btn rb-side" data-side="${t.side === "too little" ? "too much" : "too little"}"
              title="Owner 12-04: too much (push the stars back) or too little (bring them forward); click to flip">⇄ ${t.side === "too little" ? "too little" : "too much"}</button>` : ""}
            ${rate ? `<button class="btn rb-rm" data-rm="${esc(t.defect)}" title="This photo does not have it">✕ Remove label</button>` : ""}</div>
          <div class="rb-mute">from ${esc(SRC[t.by] || t.by)}${t.sensor ? ` · ${esc(t.sensor)} ${t.value} (${t.direction === "higher" ? ">" : "<"} ${t.fencepost})` : ""}</div>
          ${BIN !== "confirm" ? suggest(t).map(s => `<div class="rb-sug">→ ${esc(s)}</div>`).join("") : ""}
        </div>`).join("") || `<div class="rb-mute">No defect labels.</div>`}
      ${rate ? `<div class="rb-add rb-dd">
          <button type="button" class="btn rb-dd-btn" aria-haspopup="listbox" aria-expanded="false">+ Add defect label… ▾</button>
          <ul class="rb-dd-list" role="listbox" aria-label="Defect labels" hidden>${opts}</ul></div>` : ""}
      ${rate || (CUR.pins || []).length ? `<div class="rb-pins-h"><b>⌖ Crosshairs</b>
          ${rate ? `<button type="button" class="btn rb-pinbtn${PINNING ? " on" : ""}" id="rb-pinbtn"
            title="Click the picture to put a numbered crosshair on a defect, with a note (like the Anomaly Pinpointer). It rides in this photo's defects JSON, so a Deny takes it along. Esc or this button: done.">${PINNING ? "⌖ Placing… (done)" : "⌖ Add crosshair"}</button>` : ""}</div>
        ${(CUR.pins || []).map(p => `<div class="rb-pinrow${p.n === PICKED ? " on" : ""}"><b>${p.n}</b>${rate
          ? `<input class="rb-pinnote" data-n="${p.n}" value="${esc(p.note || "")}" placeholder="note (Enter saves)" maxlength="500" aria-label="Crosshair ${p.n} note">
             <button type="button" class="btn rb-pinrm" data-n="${p.n}" title="Remove crosshair ${p.n}">✕</button>`
          : `<span>${esc(p.note || "")}</span>`}</div>`).join("")}` : ""}
      ${edgeEditable() || (CUR.edges || []).length ? `<div class="rb-pins-h"><b>✎ Edges</b>
          ${edgeEditable() ? `<button type="button" class="btn rb-pinbtn${DRAWING ? " on" : ""}" id="rb-edgebtn"
            title="Drag on the picture to draw along a shape you see (each stroke is numbered, with a note). It rides in this photo's defects JSON; the colour probe maps the area round it in 3-D. Esc or this button: done.">${DRAWING ? "✎ Drawing… (done)" : "✎ Draw edge"}</button>` : ""}</div>
        ${(CUR.edges || []).map(q => `<div class="rb-pinrow${q.n === EPICK ? " on" : ""}"><b>✎${q.n}</b>${edgeEditable()
          ? `<input class="rb-edgenote" data-n="${q.n}" value="${esc(q.note || "")}" placeholder="note (Enter saves)" maxlength="500" aria-label="Edge ${q.n} note">
             <button type="button" class="btn rb-edgerm" data-n="${q.n}" title="Remove edge ${q.n}">✕</button>`
          : `<span>${esc(q.note || "")}</span>`}</div>`).join("")}` : ""}`;
    el.querySelectorAll("button[data-rm]").forEach(b => b.onclick = () => send(b.dataset.rm, "denied"));
    el.querySelectorAll("button[data-side]").forEach(b => b.onclick = () => post("/defect-verdict", { defect: "star_imbalance", verdict: "confirmed", side: b.dataset.side }));
    el.querySelectorAll("button[data-photo]").forEach(b => b.onclick = () => decide(b.dataset.photo));
    const dd = el.querySelector(".rb-dd");
    if (dd) {                                          // the icon dropdown: click, arrows + Enter, Escape / outside closes
      const btn = dd.querySelector(".rb-dd-btn"), list = dd.querySelector(".rb-dd-list");
      const items = () => [...list.querySelectorAll("li")];
      // opens on whichever side of the button has more room, sized to the window (owner 12-02: it opened upward
      // and the top options were cut off); fixed, so the panel's own scroll box cannot clip it
      const place = () => {
        const z = parseFloat(getComputedStyle(box).zoom) || 1;
        const r = btn.getBoundingClientRect(), below = innerHeight - r.bottom - 10, above = r.top - 10;
        const down = below >= Math.min(list.scrollHeight, 420) || below >= above;
        Object.assign(list.style, { left: r.left / z + "px", width: r.width / z + "px",
          top: down ? (r.bottom + 4) / z + "px" : "auto", bottom: down ? "auto" : (innerHeight - r.top + 4) / z + "px",
          maxHeight: (down ? below : above) / z + "px" });
      };
      const show = (on) => { list.hidden = !on; btn.setAttribute("aria-expanded", on); if (on) { place(); items()[0]?.focus(); } };
      btn.addEventListener("click", () => show(list.hidden));
      list.addEventListener("click", (e) => { const li = e.target.closest("li[data-key]"); if (li) { show(false); send(li.dataset.key, "confirmed"); } });
      list.addEventListener("keydown", (e) => {
        const it = items(), i = it.indexOf(document.activeElement);
        if (e.key === "ArrowDown") { e.preventDefault(); it[Math.min(i + 1, it.length - 1)]?.focus(); }
        else if (e.key === "ArrowUp") { e.preventDefault(); it[Math.max(i - 1, 0)]?.focus(); }
        else if (e.key === "Enter") { e.preventDefault(); document.activeElement?.click(); }
        else if (e.key === "Escape") { e.preventDefault(); show(false); btn.focus(); }
      });
      document.addEventListener("pointerdown", (e) => { if (!dd.contains(e.target)) show(false); }, { capture: true });
    }
    el.querySelector("#rb-tune")?.addEventListener("change", (e) => { if (e.target.value) openInPipelines(CUR.id, e.target.value); });
    if (BIN === "deny" && !PIPES) loadPipes().then(() => { if (PIPES && PIPES.length) drawTags(); });
    el.querySelector("#rb-x")?.addEventListener("input", (e) => setSplit(Number(e.target.value)));
    el.querySelector("#rb-pinbtn")?.addEventListener("click", () => { PINNING = !PINNING; DRAWING = false; drawPins(); drawTags(); });
    el.querySelector("#rb-edgebtn")?.addEventListener("click", () => { DRAWING = !DRAWING; PINNING = false; drawPins(); drawTags(); });
    el.querySelectorAll(".rb-edgerm").forEach(b => b.onclick = () => removeEdge(Number(b.dataset.n)));
    el.querySelectorAll(".rb-edgenote").forEach(inp => {
      inp.addEventListener("focus", () => { if (EPICK !== Number(inp.dataset.n)) { EPICK = Number(inp.dataset.n); drawEdges(); } });
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); inp.blur(); } });
      inp.addEventListener("change", () => {
        const q = (CUR.edges || []).find(x => x.n === Number(inp.dataset.n));
        if (!q || q.note === inp.value) return;
        q.note = inp.value; saveEdge(q, "edge"); drawEdges();
      });
    });
    el.querySelectorAll(".rb-pinrm").forEach(b => b.onclick = () => removePin(Number(b.dataset.n)));
    el.querySelectorAll(".rb-pinnote").forEach(inp => {
      inp.addEventListener("focus", () => { if (PICKED !== Number(inp.dataset.n)) { PICKED = Number(inp.dataset.n); drawPins(); } });
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); inp.blur(); } });
      inp.addEventListener("change", () => {
        const p = (CUR.pins || []).find(q => q.n === Number(inp.dataset.n));
        if (!p || p.note === inp.value) return;
        p.note = inp.value; savePin(p, "pin"); drawPins();
      });
    });
  }

  // The Pipelines window on this photo: its family tab, then the Target box (every stage image is made for it).
  async function loadPipes() {
    try {
      const u = await json("/user-pipelines");
      const ks = Object.keys(u || {});
      const lock = ks.filter(k => u[k] && (u[k].system || u[k].locked)).sort().reverse();   // newest lock first
      PIPES = [...lock.map(k => [k, "🔒 " + k]), ["builtin", "Adaptive Starloom Image Pipeline (ASIP)"],
        ...ks.filter(k => !lock.includes(k) && k !== "builtin").sort().map(k => [k, k + (u[k].author ? " — " + u[k].author : "")])];
    } catch (e) { PIPES = [["builtin", "Adaptive Starloom Image Pipeline (ASIP)"]]; }
  }

  function openInPipelines(tid, pipe) {
    box.hidden = true;
    if (pipe && window.asipOpenTune) { window.asipOpenTune(tid, pipe); return; }
    const win = document.getElementById("pipe-win");
    const sel = win?.querySelector("#pipe-target");
    if (!sel) return;
    for (const t of [null, ...win.querySelectorAll(".pipe-tabs button")]) {
      if (t) t.click();
      if ([...sel.options].some(o => o.value === tid)) {
        sel.value = tid; sel.dispatchEvent(new Event("change"));
        return;
      }
    }
  }

  async function post(url, body) {
    const r = await json(url, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder: FOLDER, id: CUR.id, ...body }) });
    if (!r.ok) { box.querySelector("#rb-tags .rb-h").insertAdjacentHTML("beforeend", ` <span class="rb-err">not saved: ${esc(r.why)}</span>`); return; }
    CUR.status = r.status; CUR.tags = r.tags; CUR.decision = r.decision;
    if (url.includes("render-verdict")) loadAdvice();    // a Deny changes what the nodes are told
    drawTags(); drawList();
  }
  const send = (defect, verdict) => post("/defect-verdict", { defect, verdict });
  async function decide(verdict) {                     // the photo leaves To rate: move on to the next one
    const at = LIST.findIndex(r => r.id === CUR.id);
    await post("/render-verdict", { verdict });
    if (!CUR.decision) return;                          // not saved: the error is shown
    await load();
    if (LIST.length) pick(LIST[Math.min(at, LIST.length - 1)].id);
    else { box.querySelector("#rb-view").innerHTML = `<div class="rb-empty">All rated.</div>`; box.querySelector("#rb-tags").innerHTML = ""; }
  }

  // NODE ADVICE (owner 12-03: "their photo defects can fuel the system to recommend adding and changing some node
  // numbers which can have a (!) to the upper right on them"). The confirmed defect labels on the Deny bin's photos,
  // counted per defect; each defect names its nodes and the change to try (data/glossary.json "nodes" / "advice").
  // A node collects the defects that point at it; a (!) shows from ADVICE_MIN photos up, its tooltip the reasons.
  const ADVICE_MIN = 3;
  let ADVICE = {};
  async function loadAdvice() {
    try {
      if (!G) G = await json("/data/glossary.json");
      const deny = (await json("/renders?bin=deny")).renders || [];
      const per = {};
      for (const r of deny)
        for (const t of r.tags || [])
          if (t.status === "confirmed") per[t.defect] = (per[t.defect] || 0) + 1;
      const adv = {};
      for (const [k, n] of Object.entries(per)) {
        const g = (G.terms || []).find(x => x.key === k);
        if (!g || !g.nodes || n < ADVICE_MIN) continue;
        for (const id of g.nodes) (adv[id] = adv[id] || []).push({ key: k, name: g.name, n, advice: g.advice || "" });
      }
      for (const v of Object.values(adv)) v.sort((a, b) => b.n - a.n);
      ADVICE = adv;
    } catch (e) { ADVICE = {}; }
    paintAdvice();
  }
  function paintAdvice() {
    const win = document.getElementById("pipe-win");
    if (!win) return;
    win.querySelectorAll(".pipe-node[data-id]").forEach((node) => {
      const a = ADVICE[node.dataset.id];
      let b = node.querySelector(":scope > .pipe-advice");
      if (!a) { b?.remove(); return; }
      if (!b) { b = document.createElement("span"); b.className = "pipe-advice"; b.textContent = "!"; node.appendChild(b); }
      b.title = "Your denied photos point here:\n" + a.map(x => `• ${x.name} on ${x.n} photo${x.n === 1 ? "" : "s"}: ${x.advice}`).join("\n");
      b.classList.toggle("strong", a.reduce((s, x) => s + x.n, 0) >= 15);
    });
  }
  new MutationObserver(() => { if (document.getElementById("pipe-win")?.querySelector(".pipe-node:not(:has(> .pipe-advice))")) paintAdvice(); })
    .observe(document.body, { childList: true, subtree: true });

  // PIPELINE DEVELOPMENT TABS (owner 12-02): "a static bar should be at the top with two tabs so I can have the
  // left tab be the pipeline editor and the right be the image inspector". The bar shows while the Pipelines
  // window is open (html.pipe-open); the inspector fills the same area as the editor, below the bar.
  function tabBar() {
    let t = document.getElementById("dev-tabs");
    if (!t) {
      t = document.createElement("div");
      t.id = "dev-tabs"; t.className = "dev-tabs"; t.hidden = true; t.setAttribute("role", "tablist");
      t.innerHTML = `<button type="button" role="tab" class="dev-tab on" data-tab="editor">🧩 Pipeline editor</button>
        <button type="button" role="tab" class="dev-tab" data-tab="inspector">🗂 Image inspector</button>
        <button type="button" role="tab" class="dev-tab" data-tab="compare">⚖ Pipeline compare</button>
        <button type="button" class="dev-x" aria-label="Close Pipeline Development" title="Close">✕</button>`;
      t.addEventListener("click", (e) => {
        if (e.target.closest(".dev-x")) {               // the window's one close: the editor's own close does the rest
          document.querySelector('#pipe-win [data-act="close"]')?.click();
          return;
        }
        const b = e.target.closest("[data-tab]"); if (b) showTab(b.dataset.tab);
      });
      document.body.appendChild(t);
    }
    return t;
  }
  function showTab(tab) {
    tabBar().querySelectorAll("[data-tab]").forEach(b => { b.classList.toggle("on", b.dataset.tab === tab); b.setAttribute("aria-selected", b.dataset.tab === tab); });
    if (tab === "compare") window.PipelineCompare?.open(); else window.PipelineCompare?.close();
    if (tab === "inspector") open();
    else if (box) box.hidden = true;
  }
  let devOn = false;
  new MutationObserver(() => {
    const on = document.documentElement.classList.contains("pipe-open");
    if (on === devOn) return;
    devOn = on;
    tabBar().hidden = !on;
    if (on) { showTab("editor"); loadAdvice(); }      // the Pipeline Development button opens on the editor
    else { if (box) box.hidden = true; window.PipelineCompare?.close(); }   // closing Pipelines closes both tabs
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  window.addEventListener("resize", () => { if (box && !box.hidden) applyZoom(); });
})();
