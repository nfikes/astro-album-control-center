/* Pipeline recipes: every pipeline family as Blender-compositor-style nodes.
 *
 * Opened from Dev -> "🧩 Pipelines". Reads data/pipeline_recipe.json, which
 * tools/pipeline_recipe.py writes FROM THE CODE (family knobs, chain defaults,
 * stack rules), so what is drawn here is what ships. Read-only: nodes can be
 * moved for layout (positions kept per family in localStorage), nothing here
 * changes a setting.
 *
 *   drag empty canvas = pan     wheel = zoom at the cursor
 *   drag a node header = move   click a node = its recipe on the right
 *   "Problem" dropdown = light up the stages that already handle it
 *   "Target" dropdown  = that photo's image at each node (tools/stage_previews.py,
 *                        data/stage_previews/<id>/), to track an anomaly to its stage
 */
(function () {
  "use strict";
  const COL_W = 230, COL_W_IMG = 300, ROW_H = 200, X0 = 40, Y0 = 60;
  // recipe node -> stage previews (tools/stage_previews.py). `after`: what the step
  // produced (the first is on the node; the rest are shown under it). `before`: what
  // went in, first one present wins. A step with no image of its own (off for this
  // photo, or folded into another) shows its input passing through.
  const CHAIN = ["starcolour", "recombine", "saturation", "midband", "balance"];
  // layout: "ba" before/after slider (default), "pair" the step's two outputs side by side
  // (no slider), "single" its own image alone, "blend" stars over the starless with an
  // opacity slider, "full" the full-resolution render. Owner 2026-11-26: every step shows
  // only what is its own, so a defect can be traced to its step.
  const NODE_IMG = {
    subs: { after: ["subs", "bayer"], before: [], layout: "single" },
    discard: { after: ["discard"], before: ["sub_frame", "subs"] },
    frame_sky: { after: ["sub_noglow", "skyglow", "fs_mask"], before: ["sub_frame", "subs"] },
    register: { after: ["pin_cross", "coverage"], before: [], layout: "single" },
    stack: { after: ["master1x"], before: ["sub_frame", "subs"] },
    supersample: { after: ["master2x"], before: ["master1x"], zoom: true },
    bgext: { after: ["bgext", "bg_model"], before: ["master2x", "master1x"], layout: "pair" },
    pcc: { after: ["pcc"], before: ["bgext"] },
    sky_colour: { after: ["sky_swatch"], before: ["pcc"], layout: "single" },
    denoise: { after: ["pccden", "took_pccden"], before: ["pcc"] },
    n2n: { after: [], before: ["pccden"] },
    stretch: { after: ["stretched"], before: ["pccden", "pcc"] },
    starnet: { after: ["starless", "stars"], before: ["stretched"], layout: "pair" },
    handback: { after: ["handback", "handback_moved", "stars_handback"], before: ["starless_done", "starless"] },
    tone: { after: ["tone"], before: ["handback", "starless_done", "starless"] },
    blowout: { after: ["blowout"], before: ["tone"] },
    balance: { after: ["balance"], before: ["blowout", "tone"] },
    midband: { after: ["midband", "took_midband"], before: ["balance"] },
    saturation: { after: ["saturation"], before: ["midband", "balance"] },
    carpet: { after: ["carpet", "took_carpet"], before: ["stars_handback", "stars"] },
    recombine: { after: ["recombine"], before: ["saturation", "midband", "balance"], layout: "blend",
                 base: ["saturation", "midband", "balance", "tone"], top: ["carpet", "stars_handback", "stars"] },
    starcolour: { after: ["starcolour", "took_starcolour"], before: ["recombine"] },
    star_dr: { after: ["star_dr"], before: ["starcolour", "carpet"] },
    star_limit: { after: ["starcolour"], before: ["carpet"] },
    // ASIP 3's own nodes (tools/run_pipeline.py ASIP3_STAGES; owner 12-12: "I can't figure out where those leopard
    // spots come from"): the Dual-band node's layer before Tone solve composes it
    dual_band: { after: ["dualband_A", "dualband_change"], before: [], layout: "pair" },
    // the plan's own steps (their snapshots: uniform_noise --chroma-value / --starless-sharpen)
    sat_prep: { after: ["chroma_value"], before: ["blowout", "tone"] },
    starless_sharpen: { after: ["starless_sharpen"], before: ["saturation"] },
    // clusters: the minimal finisher's steps, in order, shown under its one node
    minimal: { after: ["recombine", "tone", "min_smooth", "took_min_smooth", "midband", "saturation"], before: ["stretched"] },
    final_denoise: { after: ["final_denoise", "took_final_denoise"], before: CHAIN },
    disk_lift: { after: ["disk_lift"], before: ["final_denoise", ...CHAIN] },
    sharpen: { after: ["sharpen_detail", "sharpen", "took_sharpen"], before: [], layout: "single" },
    mscale_nr: { after: ["mscale_nr", "took_mscale_nr"], before: ["sharpen", "disk_lift", "final_denoise", ...CHAIN] },
    shrink: { after: ["shrink_px", "final"], before: [], layout: "single" },
    output: { after: ["final"], before: [], layout: "single" },
    crop: { after: ["crop"], before: [], layout: "single" },
    signature: { after: ["signature_corner", "signature"], before: [], layout: "single" },
    ship: { after: ["signature", "final"], before: [], layout: "full" },
    // owner 2026-12-14: "Every node in the ASIP 3 pipeline shown on the website should get an example image at that
    // node." These steps write no picture of their own (a solve, a choice of branch, a split or merge of the filters'
    // stacks, a colour pass with no snapshot), so each shows the picture entering it, like n2n above.
    platesolve: { after: [], before: ["subs", "bayer"], layout: "single" },
    category: { after: [], before: ["subs", "bayer"], layout: "single" },
    stretch_prep: { after: [], before: ["pccden", "took_pccden", "pcc"] },
    haze_relief: { after: [], before: ["blowout", "tone"] },
    filter_split: { after: [], before: ["discard", "sub_frame", "subs"] },
    filter_conditioner: { after: [], before: ["master1x"] },
    filter_combine: { after: [], before: ["master1x"] },
    continuum_subtraction: { after: [], before: ["master1x"] },
    galaxy_light_correction: { after: [], before: ["master1x"] },
    star_gaia: { after: [], before: ["final_denoise", "took_final_denoise", ...CHAIN] },
    // the Raw system pipeline (owner 2026-12-04): its last node shows the album's raw itself
    raw_spcc: { after: [], before: ["master1x"] },
    raw_stretch: { after: ["raw"], before: ["master1x"], layout: "single" },
  };
  // noise steps open on the 1:1 close-up (owner 2026-11-26)
  const NOISE = new Set(["denoise", "n2n", "stretch", "balance", "midband", "minimal", "saturation", "final_denoise", "mscale_nr"]);
  let TIDX = null, TGT = "", STG = null;      // preview index, chosen target id, its stages
  let READ = null, SUBROWS = null;             // every photo's step readings; this photo's subs
  let FILTER_INV = null;                       // data/filter_inventory.json (IRCUT / LP per target)
  let CMP = "", STG2 = null;                   // a second photo to compare at the same step
  // the plan (owner 2026-11-27: "stage up the pipeline how our plan is"); "today" = production
  // owner 2026-11-29: "Make sure all the plan pipelines are replacing the today ones": production
  // runs the plan (pipelines.USE_PLAN), so there is one view -- today's pipeline IS the plan; the
  // recipe book (tools/pipeline_recipe.py) folds the plan graph into each family
  let VIEW = "today";
  // owner 2026-11-29: "add a pipeline dropdown with one called Adaptive Sky Pipeline - Nathan Fikes where if
  // someone wants to make a new pipeline they can make a new one and drag out nodes for each and set
  // parameters". BUILTIN is the album's own recipe (read-only); the user's pipelines live in
  // data/user_pipelines.json (/user-pipelines), each a full copy of the families it was made from.
  const BUILTIN = "builtin", BUILTIN_NAME = "Adaptive Starloom Image Pipeline (ASIP) — Nathan Fikes";   // renamed 12-04 (was Adaptive Sky)
  let PIPE = BUILTIN, USER = {};
  // owner 2026-12-04: "Adaptive Sky should not live in an entirely separate editor ... it gets the same exact environment
  // as them. All updated on the exact same code." It IS a graph pipeline (USER[BUILTIN]), made from the code's map; your
  // arrangement and the wires you delete ride along when the map is rebuilt after a code change
  const custom = () => (PIPE === BUILTIN ? ensureBuiltin() : USER[PIPE]);
  const byIdOK = (g, L) => g.nodes.some((n) => n.id === L[0]) && g.nodes.some((n) => n.id === L[1]);
  let USER_LOADED = false;                     // 12-04: never build (and save) Adaptive Sky before the saved copy is read --
  function ensureBuiltin() {                   // a fresh build saved first wiped the owner's removed stages
    if (!REC || !USER_LOADED) return null;
    const stamp = REC.generated + "|" + VIEW;
    let B = USER[BUILTIN];
    if (B && B.graph && B.stamp === stamp) return B;
    const g = JSON.parse(JSON.stringify(builtGraph()));
    if (B && B.graph) {
      for (const [id, v] of Object.entries(B.graph.layout || {})) if (g.layout[id]) g.layout[id] = v;
      const gone = new Set(B.removed || []);
      g.links = g.links.filter((L) => !gone.has(L.join("|")));
      const goneN = new Set(B.removedNodes || []);
      g.nodes = g.nodes.filter((n) => !goneN.has(n.id));
      g.links = g.links.filter(([a, b]) => !goneN.has(a) && !goneN.has(b));
      if (B.graph.boxes) g.boxes = B.graph.boxes;
      for (const L of B.added || []) {
        if (!byIdOK(g, L) || g.links.some(([a, b]) => a === L[0] && b === L[1])) continue;
        if (!COMBINER(L[1]) && g.links.some(([, b]) => b === L[1])) continue;   // would be a second input
        g.links.push(L);
      }
      const mid = new Map((B.graph.links || []).filter((L) => L[3]).map((L) => [L[0] + "|" + L[1], L[3]]));
      for (const L of g.links) if (mid.has(L[0] + "|" + L[1])) L[3] = mid.get(L[0] + "|" + L[1]);
    }
    if (!g.boxes || !g.boxes.length) {                       // owner 12-04: the finished shape, in the editor's own boxes
      g.boxes = Object.keys(REC.families).map((k, i) => {
        const ps = Object.entries(g.layout).filter(([id]) => id.endsWith("@" + k)).map(([, v]) => v);
        if (!ps.length) return null;
        const x0 = Math.min(...ps.map((v) => v.x)) - 40, y0 = Math.min(...ps.map((v) => v.y)) - 60;
        const x1 = Math.max(...ps.map((v) => v.x)) + 262 + 40, y1 = Math.max(...ps.map((v) => v.y)) + 150 + 40;
        return { id: "fork-" + k, title: k[0].toUpperCase() + k.slice(1) + " fork", x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
      }).filter(Boolean);
    }
    USER[BUILTIN] = B = { ...(B || {}), name: BUILTIN_NAME, builtin: true, stamp, graph: g };
    saveUser(BUILTIN);
    return B;
  }
  // owner 2026-12-04: "Adaptive sky is a pipeline under the same node setup as the test pipeline": the album's
  // own pipeline is drawn as ONE graph -- Subs -> Plate solve -> Category -> a branch per class -- not three tabs
  const ONE_GRAPH = true;
  // a picture of the pipeline for the public site (owner 12-04): #pipelines&clean=1 hides the placeholders' words
  if (/(^|&|#)clean=1/.test(location.hash)) document.body.classList.add("pipe-clean");
  // the public site's Image Pipeline (owner 2026-12-04: the site's own redraw "is like it was hand crafted instead of drawn
  // exactly how the editor has to connect lines"): #pipelines&export=1[&target=<id>] draws THIS editor full-window at
  // 100%, without its toolbars, panel, settings or values, and writes every node's box into #pipe-export so the site can
  // put click areas over a picture of it (tools/site_pipeline.py)
  const EXPORT = /(^|&|#)export=1/.test(location.hash);
  if (EXPORT) document.body.classList.add("pipe-export", "pipe-clean");
  // owner 2026-12-04: "the starnet node should have two outputs and then you can put a blue box background for the
  // star side and a red box background for the dust side" (his names: the Star layer and the Dust layer)
  // owner 2026-12-10: "Just like the star/dust split that has colored lines, filter split and filter combine needs colored
  // lines of their own": a SPLIT node sends its rows down coloured lanes until its MERGE node
  const SPLITS = {
    starnet: { merge: "recombine", rows: [{ key: "stars", label: "★ Star layer" }, { key: "dust", label: "☁ Dust layer" }] },
    filter_split: { merge: "filter_combine", rows: [{ key: "IRCUT", label: "◐ IRCUT subs" }, { key: "LP", label: "◆ LP subs" }] },
  };
  const SPLIT_ROWS = SPLITS.starnet.rows;
  // Owner 2026-12-10: Dual-band bias has THREE outputs -- A (auto, the lightly conditioned straight result),
  // HC (hydrogen) and OC (oxygen).  A stays LINEAR and may only enter the Tone solve's declared linear socket;
  // HC / OC are linear channels for Filter conditioner's Ha / OIII modes and Filter combine's ratio mixer.
  const TAPS = {
    dual_band: { rows: [{ key: "A", label: "A · auto" }, { key: "HC", label: "HC · hydrogen" }, { key: "OC", label: "OC · oxygen" }] },
  };
  const LINEAR_IN = { tone: [{ key: "main", label: "Main · starless (nonlinear)" }, { key: "linear", label: "Linear · converted" }] };
  const SPLIT_ID = (id) => Object.prototype.hasOwnProperty.call(SPLITS, baseOf(id));
  const splitOf = (id) => SPLITS[baseOf(id)];
  const TAP_ID = (id) => Object.prototype.hasOwnProperty.call(TAPS, baseOf(id));
  const tapOf = (id) => TAPS[baseOf(id)];
  const tapKey = (label) => (label === "HC" || label === "OC" ? label : "A");
  const mergeOf = (id) => Object.values(SPLITS).find((x) => x.merge === baseOf(id));
  // owner 2026-12-12 "I can't get the node pipe to dual connect to the filter combine node for the galaxy fork": Filter
  // combine had only its two lane rows (IRCUT, LP), so the third pipe -- Galaxy light correction's HC layer, or a
  // Dual-band HC / OC tap -- had no socket and every drop was refused. Its ratio mixer reads HC and OC layers too.
  const MERGE_EXTRA = { filter_combine: [{ key: "HC", label: "HC · hydrogen layer" }, { key: "OC", label: "OC · oxygen layer" }] };
  const LANE_KEYS = new Set(Object.values(SPLITS).flatMap((x) => x.rows.map((r) => r.key)));
  const inRows = (n) => (mergeOf(n.id) ? [...mergeOf(n.id).rows, ...(MERGE_EXTRA[baseOf(n.id)] || [])]
    : LINEAR_IN[baseOf(n.id)] || null);
  // owner 2026-12-04: "Generally two inputs into one node should be rejected other than some nodes like the image
  // combiner": Screen stars back (Star + Dust layers) and the editor's Combine stage
  // owner 2026-12-04: "screen stars back should have two inputs one star and one dust"
  const MERGE_IN = (n) => !!inRows(n);
  const inKey = (label, b) => (b && LINEAR_IN[baseOf(b)] ? (label === "linear" || label === "A" ? "linear" : "main")
    : b && mergeOf(b) === SPLITS.filter_split ? (label === "LP" || label === "HC" || label === "OC" ? label : "IRCUT")
    : label === "stars" ? "stars" : "dust");
  const COMBINER = (id) => ["recombine", "combine"].includes(baseOf(id)) || /^combine/.test(baseOf(id));
  const SPLIT_OUT = (n) => SPLIT_ID(n.id) && (n.status !== "off" || baseOf(n.id) !== "starnet");   // an off filter split keeps its lanes
  const splitKey = (label) => (label === "stars" ? "stars" : label === "dust" || label === "per-target" || label === "LP only" ? "dust"
    : label === "IRCUT" || label === "LP" ? label : null);
  function laneOf(G, from, key) {                  // every stage between StarNet's output and where the layers meet
    const out = new Set(), q = G.links.filter(([a, , l]) => a === from && splitKey(l) === key).map(([, b]) => b);
    while (q.length) {
      const id = q.shift();
      if (out.has(id) || mergeOf(id) || baseOf(id) === "minimal") continue;
      out.add(id);
      for (const [a, b] of G.links) if (a === id) q.push(b);
    }
    return out;
  }
  // owner 2026-12-10: "the colored sections should be adaptive, you choose which nodes participate in it, and the colored
  // section attaches to them" -- by default a section holds what its wires reach; a node's own choice (Section, in its
  // panel) puts it in another section or in none, and the colour is drawn round exactly those nodes
  // owner 2026-12-10: "I should be able to click colored sections and add nodes to it or get rid by holding shift"
  let laneEdit = null;                             // the section being edited: click a stage = add, Shift+click = take out
  function laneToggle(id, key, remove) {
    const F = famData();
    const n = isGraph(F) && F.nodes.find((x) => x.id === id);
    if (!n || n.type === "category" || !pos[id]) return;
    const now = laneMap(F)[id], auto = laneMap(F, true)[id];
    if (remove ? now !== key : now === key) return;
    checkpoint();
    F.layout = F.layout || {};
    const cur = { ...(F.layout[id] || { x: Math.round(pos[id].x), y: Math.round(pos[id].y) }) };
    if (remove) { if (auto === key) cur.lane = "none"; else delete cur.lane; }
    else if (auto === key) delete cur.lane;
    else cur.lane = key;
    F.layout[id] = cur;
    saveUser(PIPE); drawLinks(); laneInfo();
  }
  function laneInfo() {
    const G = famData(), R = laneRows(G).find((r) => r.key === laneEdit), LM = laneMap(G);
    const mem = G.nodes.filter((n) => LM[n.id] === laneEdit);
    win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">${esc(R ? R.label : laneEdit)} · section</div>
      <div class="pipe-does">Click: add · Shift+click: take out · Esc: done</div>
      <div class="pipe-sh">In it (${mem.length})</div>${mem.length ? `<ul class="pipe-facts">${mem.map((n) => `<li>${esc(n.title)}</li>`).join("")}</ul>` : `<div class="pipe-none">none</div>`}`;
  }
  // owner 2026-12-10: "Split lines into linear and nonlinear designs" -- a wire carries NONLINEAR data once a stretch has run
  // upstream of it (the stretch's own output and everything after); every other wire carries linear, still-safe data
  const STRETCH_KINDS = ["stretch"];
  function nonlinearFrom(G) {
    const out = new Set(), q = G.nodes.filter((n) => STRETCH_KINDS.includes(baseOf(n.id))).map((n) => n.id);
    while (q.length) {
      const id = q.shift();
      if (out.has(id)) continue;
      out.add(id);
      for (const [a, b] of G.links) if (a === id) q.push(b);
    }
    return out;
  }
  const WIRE_SAMPLE = (nl) => `<svg class="pipe-wire-sample" width="38" height="12" viewBox="0 0 38 12"><path class="pipe-link-edge${nl ? " nl" : ""}" d="M2,6 H36"/><path class="pipe-link-gap" d="M2,6 H36"/><path class="pipe-link user" d="M2,6 H36"/></svg>`;
  function laneMap(G, auto) {
    const out = {};
    for (const s of G.nodes.filter((n) => SPLIT_OUT(n))) for (const L of splitOf(s.id).rows) for (const id of laneOf(G, s.id, L.key)) out[id] = L.key;
    if (auto) return out;
    const ok = new Set(laneRows(G).map((r) => r.key));
    for (const [id, v] of Object.entries(G.layout || {})) {
      if (!v || !v.lane || !G.nodes.some((n) => n.id === id)) continue;
      if (v.lane === "none") delete out[id];
      else if (ok.has(v.lane)) out[id] = v.lane;
    }
    return out;
  }
  const laneRows = (G) => G.nodes.filter((n) => SPLIT_OUT(n)).flatMap((n) => splitOf(n.id).rows);
  // the section's shape: each member node's own padded box, joined to a wired member beside it where the gap between them
  // is clear of every other node -- so it hugs the members however they are arranged, and never covers another stage
  function laneSvg(G) {
    if (!isGraph(G)) return "";
    const LANE = laneMap(G), CELL = 8, P = { t: 14, s: 14, b: 14 };   // owner 12-10: top standoff = bottom
    let out = "";
    for (const R of laneRows(G)) {
      const ids = Object.keys(LANE).filter((id) => LANE[id] === R.key && el[id] && pos[id]);
      if (!ids.length) continue;
      const box = (id) => ({ x: pos[id].x - P.s, y: pos[id].y - P.t, w: el[id].offsetWidth + 2 * P.s, h: el[id].offsetHeight + P.t + P.b });
      const rects = ids.map(box), others = Object.keys(el).filter((id) => pos[id] && !ids.includes(id)).map((id) =>
        ({ x: pos[id].x, y: pos[id].y, w: el[id].offsetWidth, h: el[id].offsetHeight }));
      const hits = (r) => others.some((o) => r.x < o.x + o.w && o.x < r.x + r.w && r.y < o.y + o.h && o.y < r.y + r.h);
      for (const [a, b] of G.links) {
        if (!ids.includes(a) || !ids.includes(b)) continue;
        const A = box(a), B = box(b);
        const y0 = Math.max(A.y, B.y), y1 = Math.min(A.y + A.h, B.y + B.h), x0 = Math.max(A.x, B.x), x1 = Math.min(A.x + A.w, B.x + B.w);
        let br = null;
        if (y1 - y0 > 24) {                                   // side by side
          const l = A.x < B.x ? A : B, r = A.x < B.x ? B : A;
          if (r.x - (l.x + l.w) < 220) br = { x: l.x + l.w - 1, y: y0, w: Math.max(2, r.x - (l.x + l.w) + 2), h: y1 - y0 };
        } else if (x1 - x0 > 24) {                            // one above the other
          const u = A.y < B.y ? A : B, d = A.y < B.y ? B : A;
          if (d.y - (u.y + u.h) < 220) br = { x: x0, y: u.y + u.h - 1, w: x1 - x0, h: Math.max(2, d.y - (u.y + u.h) + 2) };
        }
        if (br && !hits(br)) rects.push(br);
      }
      const X0 = Math.min(...rects.map((r) => r.x)), Y0 = Math.min(...rects.map((r) => r.y));
      const nx = Math.ceil((Math.max(...rects.map((r) => r.x + r.w)) - X0) / CELL) + 1;
      const ny = Math.ceil((Math.max(...rects.map((r) => r.y + r.h)) - Y0) / CELL) + 1;
      const on = new Uint8Array(nx * ny);
      for (const r of rects) {
        const c0 = Math.round((r.x - X0) / CELL), c1 = Math.round((r.x + r.w - X0) / CELL);
        const r0 = Math.round((r.y - Y0) / CELL), r1 = Math.round((r.y + r.h - Y0) / CELL);
        for (let y = r0; y < r1; y++) on.fill(1, y * nx + c0, y * nx + c1);
      }
      const at = (c, r) => (c >= 0 && r >= 0 && c < nx && r < ny ? on[r * nx + c] : 0);
      let fill = "", edge = "";
      for (let r = 0; r < ny; r++) for (let c = 0; c < nx;) {            // fill: one run per row
        if (!at(c, r)) { c++; continue; }
        const c0 = c; while (at(c, r)) c++;
        fill += `M${X0 + c0 * CELL} ${Y0 + r * CELL}h${(c - c0) * CELL}v${CELL}h${-(c - c0) * CELL}z`;
      }
      for (let r = 0; r <= ny; r++) for (let c = 0; c < nx;) {           // outline: horizontal edges
        if (at(c, r) === at(c, r - 1)) { c++; continue; }
        const c0 = c; while (c < nx && at(c, r) !== at(c, r - 1)) c++;
        edge += `M${X0 + c0 * CELL} ${Y0 + r * CELL}h${(c - c0) * CELL}`;
      }
      for (let c = 0; c <= nx; c++) for (let r = 0; r < ny;) {           // and vertical ones
        if (at(c, r) === at(c - 1, r)) { r++; continue; }
        const r0 = r; while (r < ny && at(c, r) !== at(c - 1, r)) r++;
        edge += `M${X0 + c * CELL} ${Y0 + r0 * CELL}v${(r - r0) * CELL}`;
      }
      const first = ids.slice().sort((a, b) => pos[a].x - pos[b].x || pos[a].y - pos[b].y)[0];
      out += `<path class="lane-fill lane-${R.key}" data-lane="${R.key}" d="${fill}"/><path class="lane-edge lane-${R.key}${laneEdit === R.key ? " active" : ""}" d="${edge}"/>` +
        `<text class="lane-label lane-${R.key}" x="${pos[first].x - P.s + 6}" y="${pos[first].y - 4}">${esc(R.label)}</text>`;
    }
    return out;
  }
  function wireLane(a, b, label, LANE) {           // a wire out of StarNet carries its row's layer; else its stages' layer
    if (SPLIT_ID(a)) return splitKey(label);
    if (TAP_ID(a)) return null;                     // the taps have type circles, not section colours
    if (el[b] && el[b].querySelector(".in-row")) return LINEAR_IN[baseOf(b)] ? null : LANE[a] || inKey(label, b);
    return LANE[a] && LANE[a] === LANE[b] ? LANE[a] : LANE[a] || null;
  }
  function drawLanes() {                           // the sections are drawn by drawLinks (laneSvg); clear the old boxes
    win.querySelectorAll(".pipe-world .pipe-lane").forEach((n) => n.remove());
  }
  // a branch copy "tone@nebula" -> its node "tone"; a second one of a kind "stack_2@galaxy" -> "stack" (owner 12-10: generalized
  // nodes as building blocks, a second Stack with its own settings rather than a new kind of node)
  const baseOf = (id) => String(id).split("@")[0].replace(/_\d+$/, "");
  // owner 2026-12-12: "the gifs are great glossary resource for the APP" -- each node's animation (the same GIFs as the
  // public site's pipeline tour; tools/site_pipeline_anims.py copies them to web/anim/). Owner 2026-12-13: "in the app
  // you don't need the gifs playing in the right side, those can be saved for the glossary, they don't need to be in the
  // node when you click them either, it is more important to get technical information" -- so they live ONLY in
  // Settings -> Reference manual (window.asipNodeGifs below), never in the editor's panels.
  let ANIM = null, ANIM_P = null;
  const loadAnim = () => ANIM_P || (ANIM_P = fetch("anim/index.json").then((r) => r.ok ? r.json() : null)
    .then((d) => (ANIM = d || { forks: {} })).catch(() => (ANIM = { forks: {} })));
  // owner 2026-12-12: "gifs in the app reference manual for each node" -- Settings -> Reference manual reads them here:
  // { node id: { nebula: "anim/N/x.gif", galaxy: ..., cluster: ... } }
  window.asipNodeGifs = async () => {
    await loadAnim();
    const out = {};
    for (const [br, F] of Object.entries((ANIM && ANIM.forks) || {}))
      for (const [k, g] of Object.entries((F && F.nodes) || {})) (out[k] = out[k] || {})[br] = g.file;
    return out;
  };
  const tgtFam = () => Object.keys(REC.families).find((k) => Object.values(REC.families[k].member_ids || {}).includes(TGT));
  const onBranch = (id) => { const b = String(id).split("@")[1]; return !b || !TGT || b === tgtFam(); };
  // owner 2026-12-04: "arrange the nodes so they go out straight instead of being stacked into rows": a stage's column
  // is its longest path from the subs; the Star layer runs one row above the Dust layer; a stage that would land on
  // an occupied cell drops to the next free row
  // owner 2026-12-04 (his "double tall" galaxy branch, then "lay them all out"): every fork is a two-row snake. Before
  // the split the chain goes down a column, along the bottom, up the next column, along the top; after StarNet the Star
  // layer runs along the top row and the Dust layer along the bottom, side by side; after they meet it snakes again
  function straightLayout(F) {
    const CW = 300, RH = 240;                                  // multiples of the 20 px grid; 3 squares clear for the pipe types (owner 12-10)
    const ids = F.nodes.map((n) => n.id), depth = Object.fromEntries(ids.map((i) => [i, 0]));
    for (let it = 0; it < ids.length; it++) {
      let ch = false;
      for (const [a, b] of F.links) if (a in depth && b in depth && depth[b] < depth[a] + 1 && depth[a] + 1 < ids.length) { depth[b] = depth[a] + 1; ch = true; }
      if (!ch) break;
    }
    const order = [...F.nodes].sort((a, b) => depth[a.id] - depth[b.id]).map((n) => n.id).filter((i) => i !== "subs");   // Subs sits before the Category node
    const sp = F.nodes.find((n) => SPLIT_OUT(n));
    const star = sp ? laneOf(F, sp.id, "stars") : new Set(), dust = sp ? laneOf(F, sp.id, "dust") : new Set();
    const lay = {}, at = (id, c, r) => { lay[id] = { x: X0 + c * CW, y: Y0 + r * RH }; };
    let c = 0, k = 0;                                          // k: place in the current snake
    const snake = (id) => {                                    // column c, down on even columns, up on odd ones
      const down = c % 2 === 0;
      at(id, c, k === 0 ? (down ? 0 : 1) : (down ? 1 : 0));
      if (k === 1) { c++; k = 0; } else k = 1;
    };
    const pre = sp ? order.slice(0, order.indexOf(sp.id) + 1) : order;
    pre.forEach(snake);
    if (!sp) return lay;
    if (k === 1) { c++; k = 0; }                               // the split ends its column
    const c0 = c;
    const sl = order.filter((i) => star.has(i)), dl = order.filter((i) => dust.has(i));
    sl.forEach((id, j) => at(id, c0 + j, 0));
    dl.forEach((id, j) => at(id, c0 + j, 1));
    c = c0 + Math.max(sl.length, dl.length); k = 0;
    order.filter((i) => !(i in lay)).forEach(snake);           // where the layers meet, and the rest
    return lay;
  }
  const BG = {};
  function builtGraph() {
    const key = VIEW + (STG ? "-img" : "");
    if (!BG[key]) {
      const fams = {};
      for (const k of Object.keys(REC.families)) {
        const F0 = REC.families[k].plan && VIEW === "plan" ? REC.families[k].plan : REC.families[k];
        const gone = new Set(((USER[BUILTIN] || {}).removedNodes || []).filter((i) => i.endsWith("@" + k)).map(baseOf));
        let links = F0.links.map((L) => [...L]);
        for (const id of gone) {                              // a removed stage: its parent feeds its child directly
          const ins = links.filter((L) => L[1] === id), outs = links.filter((L) => L[0] === id);
          links = links.filter((L) => L[0] !== id && L[1] !== id);
          for (const a of ins) for (const o of outs) links.push([a[0], o[1], o[2] || a[2]]);
        }
        const F = { ...F0, nodes: F0.nodes.filter((n) => !gone.has(n.id)), links };
        const layout = straightLayout(F);
        fams[k] = JSON.parse(JSON.stringify({ nodes: F.nodes, links: F.links, layout }));
      }
      BG[key] = toGraph({ families: fams }).graph;
      for (const v of Object.values(BG[key].layout)) { v.x = toGrid(v.x); v.y = toGrid(v.y); }   // on the snap grid
    }
    return BG[key];
  }
  const famData = (f) => {
    if (custom()) {
      if (!USER[PIPE].graph) {
        USER[PIPE] = toGraph(USER[PIPE]);
        saveUser(PIPE);                     // the server's test runner reads the graph from disk
      }
      return USER[PIPE].graph;
    }
    if (REC && ONE_GRAPH) return builtGraph();
    const F = REC.families[f || fam]; return VIEW === "plan" && F.plan ? F.plan : F;
  };
  // each view has its own stage images (owner 2026-11-28: "the today pipeline shows exactly what
  // runs"): Today = production's renders (data/stage_previews/), Plan = the chain re-run with the
  // plan (tools/stage_previews.py --plan -> data/stage_previews_plan/)
  const OLD_SPD = () => (VIEW === "plan" ? "stage_previews_plan" : "stage_previews");
  // owner 2026-12-12 ("load M8 into the pipeline on the APP so I can see every intermediate photo"): a user pipeline
  // (ASIP experimental) shows ITS OWN render's stage images when one was rendered with --stage-images
  // (tools/run_pipeline.py -> data/stage_previews_pipe/<pipeline>/<id>/); else the album's, read as they are
  const pipeSlug = (n) => String(n || "builtin").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "builtin";
  const PIPE_IMG = () => PIPE !== BUILTIN && !!USER[PIPE];
  let PIPE_HIT = false;
  const SPD = () => (PIPE_HIT ? "stage_previews_pipe/" + pipeSlug(PIPE) : OLD_SPD());
  const PQ = () => (VIEW === "plan" ? "&plan=1" : "");
  const colW = () => (STG ? COL_W_IMG : COL_W);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem(k) || "null"); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
  };

  let REC = null, fam = null, win = null, view = { x: 0, y: 0, k: 0.8 }, sel = null, problem = "";
  // owner 2026-12-13: "Open in Pipeline to fine tune ... highlights the nodes in yellow and suggests the value to tune
  // based on other images that got the same fix for those errors" -- data/tune_advice.json (tools/tune_advice.py), no AI
  let TUNE = null;                                   // {tid, nodes: {base node: [suggestions]}} for the photo opened
  const tuneOf = (id) => (TUNE && TUNE.tid === TGT && TUNE.nodes) ? (TUNE.nodes[baseOf(id)] || TUNE.nodes[id] || null) : null;
  const pos = {};            // node id -> {x, y} in world coords, for the current family
  const el = {};             // node id -> element

  function build() {
    win = document.createElement("div");
    win.id = "pipe-win";
    win.className = "pipe-win hidden";
    win.setAttribute("role", "dialog");
    win.setAttribute("aria-modal", "true");
    win.setAttribute("aria-label", "Pipeline recipes");
    win.innerHTML = `
      <div class="pipe-bar">
        <span class="pipe-title">🧩</span>
        <select id="pipe-pick" class="pipe-pick" title="Which pipeline: the album's own, or one you made"></select>
        <span class="pipe-new" hidden><input id="pipe-new-name" type="text" maxlength="50" placeholder="Name your pipeline" />
          <button class="btn" data-act="new-ok">Create</button><button class="btn" data-act="new-x" aria-label="Cancel">✕</button></span>
        <button class="btn pipe-palette-btn" data-act="palette" hidden title="Nodes you can drag onto the canvas">+ Node</button>
        <span class="pipe-edtools" hidden>
          <button class="btn" data-ed="undo" title="Undo (Ctrl+Z)">↶</button>
          <button class="btn" data-ed="redo" title="Redo (Ctrl+Y)">↷</button>
          <button class="btn" data-ed="box" title="Backdrop box around the selection (B)">▭ Box</button>
          <button class="btn" data-ed="del" title="Delete the selection (Delete)">🗑</button>
          <button class="btn" data-ed="test" title="Run this pipeline on a test collection of FITS and see the result">▶ Test</button>
          <button class="btn" data-ed="help" title="Editor controls">⌨</button>
        </span>
        <div class="pipe-tabs" role="tablist"></div>
        <label class="pipe-problem pipe-target" title="Show this photo's image at each stage (made when you pick it)">Target
          <select id="pipe-target"><option value="">— pick a photo —</option></select>
        </label>
        <label class="pipe-problem pipe-target" title="Show another photo at the same step beside this one">vs
          <select id="pipe-cmp"><option value="">— none —</option></select>
        </label>
        <span class="pipe-load" aria-live="polite"></span>
        <label class="pipe-problem">Problem
          <select id="pipe-problem"><option value="">— any —</option></select>
        </label>
        <span class="pipe-spacer"></span>
        <span class="pipe-gen"></span>
        <span class="pipe-wire-legend" title="What the data in a pipe is">${WIRE_SAMPLE(false)}Linear data ${WIRE_SAMPLE(true)}Nonlinear stretched data
          ${PIPE_TYPE_WORDS.map(([t, w]) => `<svg class="pipe-type-sample" width="${t.length > 1 ? 24 : 20}" height="22" viewBox="${t.length > 1 ? -12 : -10} -11 ${t.length > 1 ? 24 : 20} 22"><g class="pipe-dt">${TYPE_DOT(t, "#8c96c8")}</g></svg>${w}`).join(" ")}</span>
        <button class="btn" data-act="out" title="Zoom out">−</button>
        <span class="pipe-zoom">80%</span>
        <button class="btn" data-act="in" title="Zoom in">+</button>
        <button class="btn" data-act="fit" title="Fit the whole graph">Fit</button>
        <button class="btn" data-act="reset" title="Put the nodes back where the recipe puts them">Reset layout</button>
        <button class="settings-close" data-act="close" aria-label="Close pipeline recipes">✕</button>
      </div>
      <div class="pipe-main">
        <aside class="pipe-palette" hidden></aside>
        <div class="pipe-canvas" tabindex="0">
          <div class="pipe-world">
            <svg class="pipe-links" width="1" height="1"></svg>
          </div>
          <div class="pipe-legend"></div>
        </div>
        <aside class="pipe-info"><div class="pipe-info-empty">Click a node.</div></aside>
      </div>`;
    document.body.appendChild(win);
    win.querySelector(".pipe-bar").addEventListener("click", (e) => {
      const v = e.target.closest("[data-view]");
      if (v) {
        VIEW = v.dataset.view;
        win.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x === v));
        // the other view's own images: reload the list's green dots and the picked photo
        loadMade().then(() => { fillTargets(); if (TGT) setTarget(TGT); else { drawFamily(fam, true); fit(); } });
        return;
      }
      const b = e.target.closest("[data-act]");
      if (!b) return;
      const a = b.dataset.act;
      if (a === "close") close();
      else if (a === "in") zoomAt(1.2);
      else if (a === "out") zoomAt(1 / 1.2);
      else if (a === "fit") fit();
      else if (a === "reset") { store.set(posKey(), null); drawFamily(fam, true); fit(); }
      else if (a === "new-ok") createPipeline();
      else if (a === "new-x") { win.querySelector(".pipe-new").hidden = true; fillPick(); }
      else if (a === "palette") { const p = win.querySelector(".pipe-palette"); p.hidden = !p.hidden; if (!p.hidden) fillPalette(); }
    });
    win.querySelector("#pipe-problem").addEventListener("change", (e) => {
      problem = e.target.value; applyProblem();
    });
    win.querySelector("#pipe-target").addEventListener("change", (e) => setTarget(e.target.value));
    win.querySelector("#pipe-cmp").addEventListener("change", (e) => setCompare(e.target.value));
    wireCanvas();
    document.addEventListener("keydown", (e) => {
      if (document.querySelector(".stage-lightbox")) return;   // the lightbox handles its own keys
      if (document.querySelector("#rb-win:not([hidden])")) return;   // so does the Image inspector tab (its dropdown, + / -)
      if (e.key === "Escape" && win && !win.classList.contains("hidden")) {
        e.stopImmediatePropagation(); e.stopPropagation();
        if (custom() && laneEdit) { laneEdit = null; drawLinks(); select(null); return; }
        if (custom() && (selSet.size || selBox)) { selSet.clear(); selBox = null; showSel(); select(null); return; }
        close();   // not the Dev drawer too
      }
    }, true);
  }

  async function open() {
    if (!win) build();
    win.classList.remove("hidden");
    cover(true);
    if (!REC) {
      try {
        const r = await fetch(`data/pipeline_recipe.json?t=${Date.now()}`, { cache: "no-store" });
        if (!r.ok) throw new Error("HTTP " + r.status);
        REC = await r.json();
      } catch (e) {
        win.querySelector(".pipe-info").innerHTML =
          `<div class="pipe-info-empty">No recipe: ${esc(e.message)}.<br>Run <code>python tools/pipeline_recipe.py</code>.</div>`;
        return;
      }
      const tabs = win.querySelector(".pipe-tabs");
      tabs.innerHTML = Object.entries(REC.families).map(([k, f]) =>
        `<button class="btn pipe-tab" role="tab" data-fam="${esc(k)}">${esc(k[0].toUpperCase() + k.slice(1))} <span class="pipe-n">${f.count}</span></button>`).join("");
      if (ONE_GRAPH) tabs.style.display = "none";               // one graph: no family tabs
      tabs.addEventListener("click", (e) => {
        const b = e.target.closest("[data-fam]");
        if (b) { drawFamily(b.dataset.fam); fit(); if (!TGT) autoTarget(); }
      });
      const sp = win.querySelector("#pipe-problem");
      sp.innerHTML = `<option value="">— any —</option>` + Object.keys(REC.symptoms).map((s) =>
        `<option value="${esc(s)}">${esc(s)}</option>`).join("");
      win.querySelector(".pipe-gen").textContent = "recipe " + REC.generated;
      win.querySelector(".pipe-legend").innerHTML = CAT_ORDER.map((c) =>
        `<span class="pipe-chip cat-${c}">${esc(CAT_LABEL[c] || c)}</span>`).join("") +
        `<span class="pipe-chip st-off">off</span><span class="pipe-chip st-per-target">per-target</span>`
        ;
      await loadUser();
      PIPE = USER[store.get("pipe-sel")] ? store.get("pipe-sel") : BUILTIN;
      if (EXPORT) {                                   // #pipelines&export=1&pipe=<name>: the site draws THAT pipeline (12-12)
        const want = (/[#&]pipe=([^&]+)/.exec(location.hash) || [])[1];
        const nm = want ? decodeURIComponent(want) : "";
        if (nm && (USER[nm] || nm === BUILTIN)) PIPE = nm;
      }
      wirePick();
      wireEditor();
      drawFamily(store.get("pipe-fam") || Object.keys(REC.families)[0]);
      fit();
    }
    await loadMade();
    fillTargets();
    if (!custom() && !TGT) await autoTarget();
    win.querySelector(".pipe-canvas").focus();
  }

  // which photos already have stage images (green in the list): the index the
  // image maker keeps, data/stage_previews/index.json, re-read on every open
  async function loadMade() {
    try {
      const r = await fetch(`/data/${OLD_SPD()}/index.json?t=${Date.now()}`, { cache: "no-store" });
      TIDX = r.ok ? await r.json() : null;
    } catch (e) { TIDX = null; }
  }
  const made = (tid) => Object.values((TIDX && TIDX.byName) || {}).includes(tid);

  /* ── Target: that photo's image at each stage, made ON DEMAND ──────────────
   * Picking a target asks the server to make its stage images (/stage-previews,
   * tools/stage_previews.py: about a minute when the finisher has to be re-run for
   * its step images). Nothing is made ahead of time. */
  function memberIds() {
    if (REC && ONE_GRAPH) return Object.values(REC.families).flatMap((F) => Object.values(F.member_ids || {}));
    return REC ? Object.values(REC.families[fam].member_ids || {}) : [];
  }

  function fillTargets() {
    const s = win.querySelector("#pipe-target");
    const ids = ONE_GRAPH ? Object.assign({}, ...Object.values(REC.families).map((F) => F.member_ids || {})) : (REC.families[fam].member_ids || {});
    const members = ONE_GRAPH ? Object.values(REC.families).flatMap((F) => F.members).sort((a, b) => a.localeCompare(b)) : REC.families[fam].members;
    // green with a dot = stage images already made (opens at once); the rest are made
    // when picked (about a minute)
    s.innerHTML = `<option value="">— pick a photo —</option>` +
      members.filter((m) => ids[m]).map((m) => made(ids[m])
        ? `<option value="${esc(ids[m])}" class="made" title="stage images made: opens at once">● ${esc(m)}</option>`
        : `<option value="${esc(ids[m])}" title="no stage images yet: made when picked (about a minute)">${esc(m)}</option>`).join("");
    s.value = memberIds().includes(TGT) ? TGT : "";
    s.classList.toggle("made", !!TGT && made(TGT));
    // the second photo can be any photo of any family
    const c = win.querySelector("#pipe-cmp");
    const all = [];
    for (const f of Object.values(REC.families)) for (const [m, id] of Object.entries(f.member_ids || {})) all.push([m, id]);
    all.sort((a, b) => a[0].localeCompare(b[0]));
    c.innerHTML = `<option value="">— none —</option>` + all.map(([m, id]) => `<option value="${esc(id)}">${esc(m)}</option>`).join("");
    c.value = CMP;
  }

  // make (queue) a photo's stage images and wait for them; returns its index or null
  async function makeStages(tid, say, alive) {
    const q = `/stage-previews?target=${encodeURIComponent(tid)}${PQ()}`;
    const fresh = () => `&t=${Date.now()}`;
    let j = await (await fetch(q + "&go=1" + fresh(), { cache: "no-store" })).json();
    const t0 = Date.now();
    while ((j.state === "running" || j.state === "queued") && alive()) {
      say(j.state === "queued"
        ? `queued · ${j.ahead || 0} photo${j.ahead === 1 ? "" : "s"} ahead · ${Math.round((Date.now() - t0) / 1000)} s`
        : `making stage images… ${Math.round((Date.now() - t0) / 1000)} s · ${j.line || ""}`);
      await new Promise((r) => setTimeout(r, 1000));
      j = await (await fetch(q + fresh(), { cache: "no-store" })).json();
    }
    if (!alive()) return null;
    const r = await fetch(`/data/${OLD_SPD()}/${encodeURIComponent(tid)}/index.json?t=${Date.now()}`, { cache: "no-store" });
    const idx = r.ok ? await r.json() : null;
    if (idx) idx._job = j;
    return idx;
  }

  let cmpSeq = 0;
  async function setCompare(tid) {
    const seq = ++cmpSeq;
    CMP = tid || ""; STG2 = null;
    const msg = win.querySelector(".pipe-load");
    if (CMP) {
      try {
        STG2 = await makeStages(CMP, (t) => { if (seq === cmpSeq) msg.textContent = "vs " + CMP + ": " + t; }, () => seq === cmpSeq);
        if (seq === cmpSeq) msg.textContent = STG2 ? `vs ${CMP}: ${STG2.stages.length} stage images` : `vs ${CMP}: could not make them`;
      } catch (e) { STG2 = null; msg.textContent = `vs ${CMP}: ${e.message}`; }
    }
    if (seq === cmpSeq && sel) select(sel);
  }

  async function loadReadings() {
    try {
      const r = await fetch(`/data/step_readings.json?t=${Date.now()}`, { cache: "no-store" });
      READ = r.ok ? await r.json() : null;
    } catch (e) { READ = null; }
    SUBROWS = null;
    if (TGT) {
      try {
        const r = await fetch(`/data/step_readings/${encodeURIComponent(TGT)}.json?t=${Date.now()}`, { cache: "no-store" });
        SUBROWS = r.ok ? ((await r.json()).subs || null) : null;
      } catch (e) { SUBROWS = null; }
    }
  }

  async function loadFilterInv() {
    try {
      const r = await fetch(`data/filter_inventory.json?t=${Date.now()}`, { cache: "no-store" });
      FILTER_INV = r.ok ? await r.json() : {};
    } catch (e) { FILTER_INV = {}; }
  }

  let loadSeq = 0;
  // owner 2026-11-29: "I should see it in every pipeline" -- the album's own pipeline shows its stage images
  // at once: the last photo picked, else this family's first photo whose images are already made. Read from
  // disk only (never re-made here: that is what picking a photo does).
  async function autoTarget() {
    const ids = memberIds();
    const pick = [store.get("pipe-target"), ...ids].find((t) => t && ids.includes(t) && made(t));
    if (!pick) return;
    try {
      const r = await fetch(`/data/${SPD()}/${encodeURIComponent(pick)}/index.json?t=${Date.now()}`, { cache: "no-store" });
      if (!r.ok) return;
      TGT = pick; STG = await r.json();
      win.querySelector("#pipe-target").value = TGT;
      win.querySelector(".pipe-load").textContent = `${STG.stages.length} stage images · ${pick} (pick another photo above)`;
      drawFamily(fam, true); fit();
    } catch (e) { /* no images on disk: the nodes stay as they are */ }
  }
  async function setTarget(tid) {
    const seq = ++loadSeq;
    TGT = tid || ""; STG = null;
    if (TGT) store.set("pipe-target", TGT);
    const msg = win.querySelector(".pipe-load");
    const say = (t) => { if (seq === loadSeq) msg.textContent = t; };
    PIPE_HIT = false;
    if (TGT && PIPE_IMG()) {
      const get = async (u) => { try { const r = await fetch(u + `?t=${Date.now()}`, { cache: "no-store" }); return r.ok ? await r.json() : null; } catch (e) { return null; } };
      const own = await get(`/data/stage_previews_pipe/${pipeSlug(PIPE)}/${encodeURIComponent(TGT)}/index.json`);
      if (seq !== loadSeq) return;
      if (own) {
        PIPE_HIT = true; STG = own;
        say(`${STG.stages.length} stage images · ${PIPE}` + (STG.remade ? ` · ${STG.remade}` : ""));
      } else {
        // none from this pipeline yet: the album's own (Today) images as they are -- never a render started from here
        STG = await get(`/data/${OLD_SPD()}/${encodeURIComponent(TGT)}/index.json`);
        if (seq !== loadSeq) return;
        say(`no ${PIPE} stage images for this photo yet` + (STG ? ` · showing the album's ${STG.stages.length}` : ""));
      }
      win.querySelector("#pipe-target").value = TGT;
      const keep0 = sel;
      drawFamily(fam, true); fit();
      if (keep0) select(keep0);
      return;
    }
    if (TGT) {
      win.querySelector("#pipe-target").value = TGT;
      say("making stage images…");
      try {
        const q = `/stage-previews?target=${encodeURIComponent(TGT)}${PQ()}`;
        // a unique URL per call: no cache (an older service worker included) can answer it
        const fresh = () => `&t=${Date.now()}`;
        let j = await (await fetch(q + "&go=1" + fresh(), { cache: "no-store" })).json();
        const t0 = Date.now();
        // queued behind other photos (the app makes them one at a time, in the order asked),
        // then running; picking another photo meanwhile never drops this one
        while ((j.state === "running" || j.state === "queued") && seq === loadSeq) {
          say(j.state === "queued"
            ? `queued · ${j.ahead || 0} photo${j.ahead === 1 ? "" : "s"} ahead · ${Math.round((Date.now() - t0) / 1000)} s`
            : `making stage images… ${Math.round((Date.now() - t0) / 1000)} s · ${j.line || ""}`);
          await new Promise((r) => setTimeout(r, 1000));
          j = await (await fetch(q + fresh(), { cache: "no-store" })).json();
        }
        if (seq !== loadSeq) return;                 // another target was picked meanwhile
        if (j.state !== "done") { say(`could not make them: ${j.line || j.error || j.state}`); }
        const r = await fetch(`/data/${SPD()}/${encodeURIComponent(TGT)}/index.json?t=${Date.now()}`, { cache: "no-store" });
        if (r.ok) STG = await r.json();
        if (STG) say(`${STG.stages.length} stage images` + (j.took ? ` · made in ${j.took} s` : "")
          + (STG.remade ? ` · ${STG.remade}` : ""));
        if (STG && !made(TGT)) { await loadMade(); fillTargets(); }   // it turns green now
        await loadReadings(); await loadTimes(); await loadFilterInv();
      } catch (e) { STG = null; say(`could not make them: ${e.message}`); }
    } else {
      say("");
    }
    if (seq !== loadSeq) return;
    win.querySelector("#pipe-target").value = TGT;
    const keep = sel;
    drawFamily(fam, true);
    fit();
    if (keep) select(keep);
  }

  const stageUrl = (s) => `/data/${SPD()}/${encodeURIComponent(TGT)}/${encodeURIComponent(s.file)}?v=${Math.round(s.made || 0)}`;

  const stage = (k) => (STG ? STG.stages.find((s) => s.key === k) : null);
  const zoomUrl = (s) => `/data/${SPD()}/${encodeURIComponent(TGT)}/${encodeURIComponent(s.zoom)}?v=${Math.round(s.made || 0)}`;

  function stagesFor(id) {
    if (!STG || !onBranch(id)) return [];
    return ((NODE_IMG[baseOf(id)] || {}).after || []).map(stage).filter(Boolean);
  }

  function beforeOf(id) {
    if (!onBranch(id)) return null;
    for (const k of (NODE_IMG[baseOf(id)] || {}).before || []) { const s = stage(k); if (s) return s; }
    return null;
  }

  /* Before/after for the selected node: a slider over the two images, and a switch
   * between the whole frame and the 1:1 noise crop (same patch at every stage). */
  // the node's state for the chosen photo (its own overrides included), else the family's
  const stOf = (n) => (STG && STG.status && onBranch(n.id) && STG.status[baseOf(n.id)]) || n.status;

  function compareBlock(id, n) {
    if (stOf(n) === "blocked") {
      return `<div class="pipe-none">Blocked: needs an offline star catalogue (row 6 of docs/pipeline_suggestions.md): Siril's local Gaia catalogue, or a reader for ASTAP's star database.</div>`;
    }
    if (stOf(n) === "new" && !stagesFor(id).length) {
      return `<div class="pipe-none">New in the plan (${esc(n.where.replace("planned · ", ""))}). ${VIEW === "plan" ? "This photo's plan run did not make an image for it." : "Production does not run it yet: switch to the Plan view for its images."}</div>`;
    }
    if (stOf(n) === "planned") {
      return `<div class="pipe-none">Planned (${esc(n.where.replace("planned · ", ""))} of docs/pipeline_suggestions.md): being built as a review folder. The pipeline does not run it yet; it gets its images once you approve it and it is switched on.</div>`;
    }
    const lay = (NODE_IMG[baseOf(id)] || {}).layout || "ba";
    const after = stagesFor(id), A = after[0] || null;
    const B = lay === "ba" ? beforeOf(id) : null;
    const fig = (s, cls) => `<figure class="${cls || "pipe-extra"}" data-k="${esc(s.key)}"><img src="${stageUrl(s)}" alt=""><figcaption>${esc(s.title)}${s.note ? ` · ${esc(s.note)}` : ""}</figcaption></figure>`;
    if (A && lay === "pair") {
      const two = after.slice(0, 2);
      return `<div class="pipe-pair">${two.map((s) => fig(s, "pipe-extra")).join("")}</div>` + after.slice(2).map((s) => fig(s)).join("");
    }
    if (lay === "blend") {
      const pick = (ks) => { for (const k of ks || []) { const s = stage(k); if (s) return s; } return null; };
      const base = pick(NODE_IMG[baseOf(id)].base), top = pick(NODE_IMG[baseOf(id)].top);
      if (base && top) {
        return `<div class="pipe-blend" data-base="${esc(stageUrl(base))}" data-top="${esc(stageUrl(top))}"><canvas></canvas></div>
          <input class="blend-r" type="range" min="0" max="100" value="100" aria-label="star opacity">
          <div class="ba-legend"><span>stars 0%: ${esc(base.title)}</span><span class="blend-v">stars 100%</span></div>
          <div class="pipe-foot">The star layer (${esc(top.title)}) screened over the starless layer: 1 - (1 - starless) x (1 - stars x opacity). At 100% it is the render's own combine; its final level shift and highlights come after (the "Stars screened back" image below).</div>
          ${A ? fig(A) : ""}`;
      }
    }
    if (lay === "full") {
      const url = `/siril/${encodeURIComponent(TGT)}/output/${encodeURIComponent(TGT)}full_protected.jpg`;
      return `<figure class="pipe-full" data-url="${esc(url)}"><img src="${esc(url)}" alt="" loading="lazy"><figcaption>The render as it ships, full resolution · click to inspect it pixel by pixel (wheel zooms, drag pans)</figcaption></figure>`;
    }
    if (A && lay === "single") return after.map((s) => fig(s)).join("");
    // why the step's own image is missing, as the image maker recorded it (index "absent")
    const gone = ((NODE_IMG[baseOf(id)] || {}).after || []).map((k) => STG && STG.absent && STG.absent[k]).find(Boolean);
    if (!A && !B) return `<div class="pipe-none">${esc(gone ? "No image: " + gone + "." : "No image for this step.")}</div>`;
    if (!A) {
      const why = stOf(n) !== "on" ? `This step is ${stOf(n)} for this photo: the image passes through unchanged.`
        : gone ? `No image of its own: ${gone}. This is what goes in.`
        : "No image of its own: it is folded into the step after it, so this is what goes in.";
      return `<div class="pipe-none">${esc(why)}</div>
        <figure class="pipe-pass" data-k="${esc(B.key)}"><img src="${stageUrl(B)}" alt=""><figcaption>${esc(B.title)}</figcaption></figure>`;
    }
    const zoomBoth = A.zoom && (!B || B.zoom);
    const extra = after.slice(1).map((s) =>
      `<figure class="pipe-extra" data-k="${esc(s.key)}"><img src="${stageUrl(s)}" alt=""><figcaption>${esc(s.title)}${s.note ? ` · ${esc(s.note)}` : ""}</figcaption></figure>`).join("");
    if (!B) {
      return `<figure class="pipe-extra" data-k="${esc(A.key)}"><img src="${stageUrl(A)}" alt=""><figcaption>${esc(A.title)}${A.note ? ` · ${esc(A.note)}` : ""}</figcaption></figure>${extra}`;
    }
    return `
      <div class="ba" style="--p:50%" data-a="${esc(A.key)}" data-b="${esc(B.key)}">
        <img class="ba-b" src="${stageUrl(B)}" alt="">
        <img class="ba-a" src="${stageUrl(A)}" alt="">
        <div class="ba-line"></div>
      </div>
      <input class="ba-r" type="range" min="0" max="100" value="50" aria-label="before / after">
      <div class="ba-legend"><span>◀ before: ${esc(B.title)}</span><span>after: ${esc(A.title)} ▶</span></div>
      ${zoomBoth ? `<div class="ba-modes"><button class="btn on" data-m="full">Whole frame</button><button class="btn" data-m="zoom">Noise 1:1</button></div>` : ""}
      ${A.note ? `<div class="pipe-foot">${esc(A.note)}</div>` : ""}${extra}`;
  }

  function wireCompare(info) {
    const ba = info.querySelector(".ba");
    info.querySelectorAll("figure[data-k]").forEach((f) => f.addEventListener("click", () =>
      lightbox(STG.stages.findIndex((s) => s.key === f.dataset.k))));
    if (!ba) return;
    const set = (p) => { ba.style.setProperty("--p", p + "%"); info.querySelector(".ba-r").value = p; };
    info.querySelector(".ba-r").addEventListener("input", (e) => set(+e.target.value));
    let down = false;
    const at = (e) => { const r = ba.getBoundingClientRect(); set(Math.round(Math.min(100, Math.max(0, 100 * (e.clientX - r.left) / r.width)))); };
    ba.addEventListener("pointerdown", (e) => { down = true; ba.setPointerCapture(e.pointerId); at(e); });
    ba.addEventListener("pointermove", (e) => { if (down) at(e); });
    ba.addEventListener("pointerup", () => { down = false; });
    ba.addEventListener("dblclick", () => lightbox(STG.stages.findIndex((s) => s.key === ba.dataset.a)));
    info.querySelectorAll(".ba-modes button").forEach((b) => b.addEventListener("click", () => {
      const z = b.dataset.m === "zoom", A = stage(ba.dataset.a), B = stage(ba.dataset.b);
      ba.querySelector(".ba-a").src = z ? zoomUrl(A) : stageUrl(A);
      ba.querySelector(".ba-b").src = z ? zoomUrl(B) : stageUrl(B);
      ba.classList.toggle("zoom", z);
      info.querySelectorAll(".ba-modes button").forEach((x) => x.classList.toggle("on", x === b));
    }));
  }

  function lightbox(i) {
    const all = STG.stages, s = all[i];
    document.querySelector(".stage-lightbox")?.remove();
    const box = document.createElement("div");
    box.className = "stage-lightbox";
    box.innerHTML = `<figure><img src="${stageUrl(s)}" alt="">
      <figcaption><b>${esc(TGT)} · ${i + 1}/${all.length} · ${esc(s.title)}</b> — ${esc(s.does || "")}
        ${s.note ? `<div class="stage-note">${esc(s.note)}</div>` : ""}
        <div class="stage-note">${esc(s.source || "")} · ${s.kb} KB · ← → step through the stages, Esc closes</div>
      </figcaption></figure>`;
    const close = () => { box.remove(); document.removeEventListener("keydown", key, true); };
    const key = (e) => {
      if (e.key === "Escape") { e.stopImmediatePropagation(); close(); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.stopImmediatePropagation(); e.preventDefault(); close();
        lightbox((i + (e.key === "ArrowRight" ? 1 : all.length - 1)) % all.length);
      }
    };
    box.addEventListener("click", close);
    document.addEventListener("keydown", key, true);
    document.body.appendChild(box);
  }

  // owner 2026-11-29: "Interactions inside the pipeline editor interact with the behind stuff" -- a
  // backdrop takes every pointer event outside the window, and the page under it does not scroll
  function cover(on) {
    let s = document.getElementById("pipe-scrim");
    if (on && !s) {
      s = document.createElement("div");
      s.id = "pipe-scrim";
      s.className = "pipe-scrim";
      s.addEventListener("wheel", (e) => e.preventDefault(), { passive: false });
      document.body.appendChild(s);
    }
    if (s) s.hidden = !on;
    document.documentElement.classList.toggle("pipe-open", on);
  }
  function close() { if (win) win.classList.add("hidden"); cover(false); }

  // v2: the 2026-11-26 re-layout; positions dragged on the old grid would scramble it
  // v4: 2026-11-27, the planned star steps fill the star lane
  const posKey = () => "pipe-pos9-" + (custom() ? "u:" + PIPE + "-graph" : VIEW + (ONE_GRAPH ? "-graph" : "-" + fam)) + (STG ? "-img" : "");   // v8: the owner's split-stage layout

  function drawFamily(f, keepTarget) {
    if (!REC.families[f]) f = Object.keys(REC.families)[0];
    fam = f; sel = null;
    store.set("pipe-fam", f);
    if (!keepTarget && TGT && !memberIds().includes(TGT)) { TGT = ""; STG = null; }
    if (win.querySelector("#pipe-target")) fillTargets();
    win.querySelectorAll(".pipe-tab").forEach((b) => b.classList.toggle("active", b.dataset.fam === f));
    const world = win.querySelector(".pipe-world");
    world.querySelectorAll(".pipe-node").forEach((n) => n.remove());
    for (const k of Object.keys(pos)) delete pos[k];
    for (const k of Object.keys(el)) delete el[k];
    const saved = custom() ? (famData(f).layout || store.get(posKey()) || {})
      : ONE_GRAPH ? Object.assign({}, famData(f).layout || {}, store.get(posKey()) || {}) : (store.get(posKey()) || {});
    for (const n of famData(f).nodes) {
      pos[n.id] = saved[n.id] || { x: X0 + n.col * colW(), y: Y0 + n.row * ROW_H };
      const d = document.createElement("div");
      const st = stOf(n);
      d.className = `pipe-node cat-${n.cat} st-${st}` + (STG && STG.status ? " for-target" : "");
      d.dataset.id = n.id;
      const shown = n.params.slice(0, 3).map(([k, v]) =>
        `<div class="pipe-p"><span>${esc(k.replace(/^--/, ""))}</span><b>${esc(fmt(v))}</b></div>`).join("");
      const more = n.params.length > 3 ? `<div class="pipe-more">+${n.params.length - 3} more</div>` : "";
      const catRows = n.type === "category" ? `<div class="pipe-cat-rows">${(n.categories || []).map((c) =>
        `<div class="pipe-cat-row" data-key="${esc(c.key)}"><span>${esc(c.label)}</span><span class="pipe-cat-base">${esc(c.base)}</span>
          <span class="pipe-sock out cat-out" data-key="${esc(c.key)}" title="Drag to the first stage of the ${esc(c.label)} branch"></span></div>`).join("")}</div>`
        : MERGE_IN(n) ? `<div class="pipe-cat-rows pipe-in-rows">${inRows(n).map((c) =>
        `<div class="pipe-cat-row in-row split-${c.key}${c.key === "HC" || c.key === "OC" ? " tap-" + c.key : ""}" data-key="${esc(c.key)}">
          <span class="pipe-sock in cat-in" data-key="${esc(c.key)}" title="The ${esc(c.label)} comes in here"></span><span>${esc(c.label)}</span></div>`).join("")}</div>`
        : TAP_ID(n.id) ? `<div class="pipe-cat-rows">${tapOf(n.id).rows.map((c) =>
        `<div class="pipe-cat-row tap-${c.key}" data-key="${esc(c.key)}"><span>${esc(c.label)}</span>
          <span class="pipe-sock out cat-out" data-key="${esc(c.key)}" title="Drag the ${esc(c.label)} output to a stage"></span></div>`).join("")}</div>`
        : SPLIT_OUT(n) ? `<div class="pipe-cat-rows">${splitOf(n.id).rows.map((c) =>
        `<div class="pipe-cat-row split-${c.key}" data-key="${esc(c.key)}"><span>${esc(c.label)}</span>
          <span class="pipe-sock out cat-out" data-key="${esc(c.key)}" title="Drag to the first stage of the ${esc(c.label)}"></span></div>`).join("")}</div>` : "";
      d.innerHTML = `
        <div class="pipe-nh"><span class="pipe-nt">${esc(n.title)}</span>${st !== "on" ? `<span class="pipe-badge">${esc(st)}</span>` : ""}</div>${catRows}
        <div class="pipe-nb"><div class="pipe-where">${esc(n.where)}</div>${shown}${more}
          ${n.overrides.length ? `<div class="pipe-ov">${n.overrides.length} per-target</div>` : ""}</div>
        ${MERGE_IN(n) ? "" : `<span class="pipe-sock in"></span>`}${n.type === "category" || SPLIT_OUT(n) || TAP_ID(n.id) ? "" : `<span class="pipe-sock out" title="${custom() ? "Drag to the next stage" : ""}"></span>`}<span class="pipe-sock top"></span><span class="pipe-sock bottom"></span>${custom() ? `<span class="pipe-rs" title="Drag to resize"></span>` : ""}`;
      if (custom() && saved[n.id] && saved[n.id].w) d.style.width = saved[n.id].w + "px";
      const lt = !EXPORT && custom() && USER[PIPE].lastTest;     // the site export shows stage images, never a test
      const snap = lt && lt.snaps && lt.snaps[n.id] && lt.node !== n.id ? lt.snaps[n.id] : null;
      if (snap) {
        d.classList.add("has-test");               // not has-img: that widens the node for a side column
        testPicture(d, n.id, snap, (lt.views || {})[n.id], lt.at,
                    `Exactly what this stage left (test of ${lt.set || ""}, ${lt.at || ""})`, "pipe-snap");
      }
      if (lt && lt.node === n.id && lt.image) {
        d.classList.add("has-test");
        testPicture(d, n.id, lt.image, lt.image_view || (lt.views || {})[n.id], lt.at,
                    `Last test: ${lt.set || ""} · ${lt.at || ""} — click the stage to see it bigger`, "");
      }

      if (custom() && selSet.has(n.id)) d.classList.add("multi");
      if (n.type !== "category" && !d.classList.contains("has-test")) d.classList.add("has-img");   // owner 12-04: one static size
      // the step's own result; a step with none shows its input passing through, dimmed
      const own = stagesFor(n.id)[0], pass = own ? null : beforeOf(n.id);
      if (n.type !== "category" && !own && !pass && !d.querySelector(".pipe-pic")) {
        const ph = document.createElement("div");
        ph.className = "pipe-img none";
        ph.textContent = STG ? "no image" : "pick a photo or ▶ Test";
        d.appendChild(ph);
      }
      if (own || pass) {
        d.classList.add("has-img");
        const im = document.createElement("img");
        im.className = "pipe-img" + (pass ? " pass" : "");
        // 2x processing shows its drizzle close-up: the whole frame looks the same at 1x and 2x
        im.src = own && own.zoom && (NODE_IMG[baseOf(n.id)] || {}).zoom ? zoomUrl(own) : stageUrl(own || pass);
        im.alt = "";
        im.title = own ? own.title + " — click the node for before / after"
          : "No image of its own here: what passes through";
        d.appendChild(im);
        if (own && own.exact) {                    // owner 2026-12-04: the same stretch switch as user pipelines
          const key = `${PIPE}|${n.id}`, exactUrl = stageUrl({ ...own, file: own.exact }), viewUrl = im.src;
          // the site export has no switch, so it carries the stretched view (owner 12-12: the screenshot's switch was fake)
          const show = () => { im.src = (EXPORT || viewOn.has(key)) ? viewUrl : exactUrl; };
          const tog = document.createElement("label");
          tog.className = "pipe-view-tog";
          tog.title = "The exact output is linear (near black). Switch on to see it stretched for viewing.";
          tog.innerHTML = `<input type="checkbox" ${viewOn.has(key) ? "checked" : ""}/><span class="pipe-tog-track"><i></i></span><b>stretch</b>`;
          tog.addEventListener("pointerdown", (e) => e.stopPropagation());
          tog.addEventListener("click", (e) => e.stopPropagation());
          tog.querySelector("input").addEventListener("change", (e) => { if (e.target.checked) viewOn.add(key); else viewOn.delete(key); show(); });
          d.appendChild(tog);
          show();
        }
      }
      world.appendChild(d);
      el[n.id] = d;
      place(n.id);
    }
    // owner 2026-12-12 "all node bottom edges should be aligned to the grid": positions snap the top edge, so every
    // height is a whole number of grid steps too (a node that sizes to its content is rounded UP to the next line)
    for (const d of Object.values(el)) {
      const h = d.offsetHeight;
      if (h && h % SNAP_PX) d.style.height = Math.ceil(h / SNAP_PX) * SNAP_PX + "px";
    }
    drawFrames();
    drawLinks();
    applyProblem();
    win.querySelector(".pipe-info").innerHTML = familyInfo();
  }

  /* Blender-style frames: a labelled box round each band of the recipe, sized
   * to the nodes that sit in it on the recipe's own grid. */
  function drawFrames() {
    if (custom() || ONE_GRAPH) { drawBoxes(); drawLanes(); return; }
    const world = win.querySelector(".pipe-world");
    world.querySelectorAll(".pipe-box").forEach((n) => n.remove());
    world.querySelectorAll(".pipe-frame").forEach((n) => n.remove());
    const nodes = famData().nodes;
    const svg = world.querySelector(".pipe-links");
    for (const [title, c0, r0, c1, r1] of famData().frames || []) {
      const inside = nodes.filter((n) => n.col >= c0 && n.col <= c1 && n.row >= r0 && n.row <= r1);
      if (!inside.length) continue;
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (const n of inside) {
        const x = X0 + n.col * colW(), y = Y0 + n.row * ROW_H;
        x0 = Math.min(x0, x); y0 = Math.min(y0, y);
        x1 = Math.max(x1, x + el[n.id].offsetWidth);
        y1 = Math.max(y1, y + el[n.id].offsetHeight);
      }
      const f = document.createElement("div");
      f.className = "pipe-frame";
      f.style.transform = `translate(${x0 - 20}px, ${y0 - 36}px)`;
      f.style.width = (x1 - x0 + 40) + "px";
      f.style.height = (y1 - y0 + 56) + "px";
      f.innerHTML = `<span>${esc(title)}</span>`;
      world.insertBefore(f, svg);
    }
  }

  function fmt(v) {
    if (v === true) return "on";
    if (v === false) return "off";
    if (v === null || v === undefined || v === "") return "—";
    const s = String(v);
    return s.length > 18 ? s.slice(0, 16) + "…" : s;
  }

  // owner 2026-12-04: "node lines ... follow a grid, are beveled square instead of bezier lines" + "a snap grid"
  const SNAP_PX = 20;
  const toGrid = (v) => Math.round(v / SNAP_PX) * SNAP_PX;
  function bevel(pts, r) {
    let d = `M${pts[0][0]},${pts[0][1]}`;
    for (let i = 1; i < pts.length - 1; i++) {
      const [ax, ay] = pts[i - 1], [bx, by] = pts[i], [cx, cy] = pts[i + 1];
      const l1 = Math.hypot(bx - ax, by - ay), l2 = Math.hypot(cx - bx, cy - by);
      if (l1 < 0.5 || l2 < 0.5) continue;
      const k1 = Math.min(r, l1 / 2), k2 = Math.min(r, l2 / 2);
      d += ` L${bx - (bx - ax) / l1 * k1},${by - (by - ay) / l1 * k1} Q${bx},${by} ${bx + (cx - bx) / l2 * k2},${by + (cy - by) / l2 * k2}`;
    }
    const z = pts[pts.length - 1];
    return d + ` L${z[0]},${z[1]}`;
  }
  function ortho(p, q, mx0) {                       // right angles, the bends on the grid, 8 px bevels
    if (Math.abs(q.y - p.y) < 1) return `M${p.x},${p.y} L${q.x},${q.y}`;
    if (q.x - p.x >= 2 * SNAP_PX) {
      const mx = mx0 !== undefined ? mx0 : Math.min(Math.max(toGrid((p.x + q.x) / 2), p.x + SNAP_PX), q.x - SNAP_PX);
      return bevel([[p.x, p.y], [mx, p.y], [mx, q.y], [q.x, q.y]], 12);
    }
    const ox = toGrid(p.x + SNAP_PX) + SNAP_PX, ix = toGrid(q.x - SNAP_PX) - SNAP_PX, my = toGrid((p.y + q.y) / 2);
    return bevel([[p.x, p.y], [ox, p.y], [ox, my], [ix, my], [ix, q.y], [q.x, q.y]], 12);
  }
  function sidesFor(a, b) {                     // the sides of a parent and child that face each other
    const A = pos[a], B = pos[b], aw = el[a].offsetWidth, ah = el[a].offsetHeight, bw = el[b].offsetWidth, bh = el[b].offsetHeight;
    const dx = (B.x + bw / 2) - (A.x + aw / 2), dy = (B.y + bh / 2) - (A.y + ah / 2);
    if (Math.abs(dx) - (aw + bw) / 2 >= Math.abs(dy) - (ah + bh) / 2) return dx >= 0 ? ["right", "left"] : ["left", "right"];
    return dy >= 0 ? ["bottom", "top"] : ["top", "bottom"];
  }
  const sideAt = (id, side) => side === "right" ? { x: pos[id].x + el[id].offsetWidth, y: pos[id].y + 22 }
    : side === "left" ? { x: pos[id].x, y: pos[id].y + 22 } : vsock(id, side);
  function orthoH(p, q, mx0) {                      // across, then up / down on the grid, then across (either direction)
    if (Math.abs(q.y - p.y) < 1) return `M${p.x},${p.y} L${q.x},${q.y}`;
    const mx = mx0 !== undefined ? mx0 : toGrid((p.x + q.x) / 2);
    return bevel([[p.x, p.y], [mx, p.y], [mx, q.y], [q.x, q.y]], 12);
  }
  function hitsAny(segs, a, b) {                // does any axis-aligned run pass through a node other than its own two?
    return segs.some(([x0, y0, x1, y1]) => {
      const lx = Math.min(x0, x1), hx = Math.max(x0, x1), ly = Math.min(y0, y1), hy = Math.max(y0, y1);
      return Object.keys(el).some((id) => id !== a && id !== b && pos[id] && el[id].offsetWidth
        && pos[id].x < hx - 1 && pos[id].x + el[id].offsetWidth > lx + 1
        && pos[id].y < hy - 1 && pos[id].y + el[id].offsetHeight > ly + 1);
    });
  }
  function crosses(p, q, a, b) {                // does a straight run along p.y..q.y pass under another node?
    if (Math.abs(q.y - p.y) > 1) return false;
    const x0 = Math.min(p.x, q.x), x1 = Math.max(p.x, q.x);
    return Object.keys(el).some((id) => id !== a && id !== b && pos[id] && pos[id].y < p.y && p.y < pos[id].y + el[id].offsetHeight
      && pos[id].x < x1 && pos[id].x + el[id].offsetWidth > x0);
  }
  function channel(p, q, a, b, yc0) {                // out, down into the gap under the row, along it, back up, in
    const yc = yc0 !== undefined ? yc0 : toGrid(Math.max(pos[a].y + el[a].offsetHeight, pos[b].y + el[b].offsetHeight) + 24);
    const dir = q.x >= p.x ? 1 : -1;
    return bevel([[p.x, p.y], [p.x + dir * 20, p.y], [p.x + dir * 20, yc], [q.x - dir * 20, yc], [q.x - dir * 20, q.y], [q.x, q.y]], 10);
  }
  const vsock = (id, side) => ({ x: pos[id].x + el[id].offsetWidth / 2, y: pos[id].y + (side === "top" ? 0 : el[id].offsetHeight) });
  function orthoV(p, q, my0) {                      // vertical first: down (or up), across on the grid, down (or up)
    if (Math.abs(q.x - p.x) < 1) return `M${p.x},${p.y} L${q.x},${q.y}`;
    const my = my0 !== undefined ? my0 : toGrid((p.y + q.y) / 2);
    return bevel([[p.x, p.y], [p.x, my], [q.x, my], [q.x, q.y]], 12);
  }
  // owner 2026-12-13 "allow me to add a bend in a node pipe line by double click and I will fix the pipe": a wire with
  // bends (meta.pts, world points on the grid) passes THROUGH each one; every leg is a right angle -- an L, or a Z where
  // the wire must still arrive at its socket side-on -- beveled like every other wire. Bends are drawing only: the
  // topology lock (tools/pipeline_lock.py) reads nodes and pipes, not where a pipe runs.
  function bendPath(p, q, sa, sb, pts) {
    const hz = (s) => s === "left" || s === "right";
    const P = [[p.x, p.y]], seq = [...pts.map(([x, y]) => ({ x, y })), q];
    let dir = hz(sa) ? "h" : "v";
    seq.forEach((B, i) => {
      const [ax, ay] = P[P.length - 1], last = i === seq.length - 1, need = sb ? (hz(sb) ? "h" : "v") : null;
      if (Math.abs(ax - B.x) < 1 || Math.abs(ay - B.y) < 1) {          // in line: straight on
        if (Math.abs(ax - B.x) >= 1 || Math.abs(ay - B.y) >= 1) dir = Math.abs(ay - B.y) < 1 ? "h" : "v";
      } else if (last && need === dir) {                                 // a Z, to arrive side-on
        if (dir === "h") { const mx = toGrid((ax + B.x) / 2); P.push([mx, ay], [mx, B.y]); }
        else { const my = toGrid((ay + B.y) / 2); P.push([ax, my], [B.x, my]); }
      } else if (dir === "h") { P.push([B.x, ay]); dir = "v"; }          // an L: across, then up / down
      else { P.push([ax, B.y]); dir = "h"; }                             // an L: up / down, then across
      P.push([B.x, B.y]);
    });
    return bevel(P, 12);
  }
  function place(id) {
    el[id].style.transform = `translate(${pos[id].x}px, ${pos[id].y}px)`;
  }

  function sock(id, side, key) {
    const d = el[id];
    if (side === "in" && key) {
      const row = d.querySelector(`.pipe-cat-row.in-row[data-key="${CSS.escape(key)}"]`);
      if (row) return { x: pos[id].x, y: pos[id].y + row.offsetTop + row.offsetHeight / 2 };
    }
    if (side === "out" && key) {
      const row = d.querySelector(`.pipe-cat-row[data-key="${CSS.escape(key)}"]`);
      if (row) return { x: pos[id].x + d.offsetWidth, y: pos[id].y + row.offsetTop + row.offsetHeight / 2 };
    }
    return { x: pos[id].x + (side === "out" ? d.offsetWidth : 0), y: pos[id].y + 22 };
  }

  function drawLinks() {
    const svg = win.querySelector(".pipe-links");
    let maxX = 0, maxY = 0;
    for (const id of Object.keys(pos)) {
      maxX = Math.max(maxX, pos[id].x + el[id].offsetWidth + 80);
      maxY = Math.max(maxY, pos[id].y + el[id].offsetHeight + 80);
    }
    svg.setAttribute("width", maxX);
    svg.setAttribute("height", maxY);
    const G0 = famData();
    const LANE = laneMap(G0);                                 // id -> "stars" | "dust" (owner 12-04: keep them apart)
    const NL = isGraph(G0) ? nonlinearFrom(G0) : new Set();     // wires out of these carry stretched data
    const bendDots = [];                                      // drawn last: on top of every wire (owner 12-13)
    svg.innerHTML = ((custom() || ONE_GRAPH) ? laneSvg(G0) : "") + G0.links.map(([a, b, label], li) => {
      if (!el[a] || !el[b]) return "";
      const outKey = (id, l) => (id === "category" ? l : SPLIT_ID(id) ? splitKey(l) : TAP_ID(id) ? tapKey(l) : null);
      const inRow = isGraph(G0) && LINEAR_IN[baseOf(b)] ? inKey(label, b) : null;
      const p = sock(a, "out", isGraph(G0) ? outKey(a, label) : null), q = sock(b, "in", inRow);
      if (isGraph(G0)) {
        const dx2 = Math.max(50, Math.abs(q.x - p.x) * 0.5);
        const off2 = el[a].classList.contains("st-off") || el[b].classList.contains("st-off");
        const key = outKey(a, label);
        let dd, rt;
        const m = G0.links[li][3] || {};                      // the wire's ends (fs / ts) and middle (mx / my), set by hand
        // owner 12-04 "it doesn't attach EXACTLY where I drop it": a wire dropped on a point stays on THAT point (ts),
        // dragged from a point it leaves from it (fs); otherwise the sides that face each other
        let [sa, sb] = sidesFor(a, b);
        if (key) {                                            // a labelled output ALWAYS leaves from its own row (owner 12-04)
          sa = "right";
          const r0 = sock(a, "out", key);
          sb = pos[b].x > r0.x + 20 ? "left" : (pos[b].y + el[b].offsetHeight / 2 < r0.y ? "bottom" : "top");
        }
        if (m.fs) sa = m.fs;
        if (m.ts) sb = m.ts;
        const merge = el[b].querySelector(".in-row");         // Screen stars back: the Star / Dust input of the wire's layer
        if (merge) sb = "left";
        const p2 = key && sa === "right" ? sock(a, "out", key) : sideAt(a, sa);
        const nudge = key === "stars" || key === "IRCUT" ? -12 : key === "dust" || key === "LP" ? 12 : 0;
        const q2 = merge ? sock(b, "in", inKey(label, b)) : sideAt(b, sb);        const hz = (x) => x === "left" || x === "right";
        if (m.pts && m.pts.length) {                         // the owner's own bends (double-click a pipe)
          dd = bendPath(p2, q2, sa, sb, m.pts); rt = "";
          if (!EXPORT) m.pts.forEach(([x, y], bi) => bendDots.push(`<circle class="pipe-bend${selLink === li ? " sel" : ""}" ` +
            `data-li="${li}" data-bi="${bi}" cx="${x}" cy="${y}" r="${selLink === li ? 6 : 4.5}"><title>Drag to move the bend; ` +
            `double-click to remove it</title></circle>`));
        } else if (hz(sa) && hz(sb)) {
          // never underneath a node: the first bend whose runs are all clear, else the gap below the row
          const mx = m.mx !== undefined ? m.mx : [toGrid((p2.x + q2.x) / 2) + nudge, toGrid(q2.x - (q2.x > p2.x ? 24 : -24)) + nudge, toGrid(p2.x + (q2.x > p2.x ? 24 : -24)) + nudge]
            .find((x) => !hitsAny([[p2.x, p2.y, x, p2.y], [x, p2.y, x, q2.y], [x, q2.y, q2.x, q2.y]], a, b));
          if (m.my !== undefined || mx === undefined) { dd = channel(p2, q2, a, b, m.my); rt = "c"; }
          else { dd = orthoH(p2, q2, mx); rt = "h"; }
        } else if (!hz(sa) && !hz(sb)) {
          const my = m.my !== undefined ? m.my : [toGrid((p2.y + q2.y) / 2), toGrid(q2.y - (q2.y > p2.y ? 24 : -24)), toGrid(p2.y + (q2.y > p2.y ? 24 : -24))]
            .find((y) => !hitsAny([[p2.x, p2.y, p2.x, y], [p2.x, y, q2.x, y], [q2.x, y, q2.x, q2.y]], a, b));
          dd = orthoV(p2, q2, my); rt = "v";
        } else if (hz(sa)) {                                  // out of a side, into a top / bottom: across, then down / up
          dd = bevel([[p2.x, p2.y], [q2.x, p2.y], [q2.x, q2.y]], 12); rt = "";
        } else {                                              // out of a top / bottom, into a side: down / up, then across
          dd = bevel([[p2.x, p2.y], [p2.x, q2.y], [q2.x, q2.y]], 12); rt = "";
        }
        const wl = wireLane(a, b, label, LANE), mods = `${off2 ? " off" : ""}${selLink === li ? " sel" : ""}${wl ? " lane-" + wl : ""}`;
        // a thick middle line between two thin edges: solid edges = linear data, dotted edges = nonlinear (stretched)
        const nlEdge = NL.has(a) && !(TAP_ID(a) && tapKey(label) === "A");
        return `<path class="pipe-link-hit" data-li="${li}" data-rt="${rt}" d="${dd}"/>` +
          `<path class="pipe-link-edge${nlEdge ? " nl" : ""}${mods}" d="${dd}"/><path class="pipe-link-gap" d="${dd}"/>` +
          `<path class="pipe-link user${mods}" data-li="${li}" data-rt="${rt}" d="${dd}"/>`;
      }
      const dx = Math.max(50, Math.abs(q.x - p.x) * 0.5);
      const off = el[a].classList.contains("st-off") || el[b].classList.contains("st-off");
      const cls = ["pipe-link", label === "dev" ? "dev" : "", label === "planned" ? "planned" : "",
        label === "per-target" ? "pt" : "", off ? "off" : ""].join(" ");
      const mx = (p.x + q.x) / 2, my = (p.y + q.y) / 2;
      if (Math.abs(pos[a].x - pos[b].x) < 40 && Math.abs(pos[a].y - pos[b].y) > 20) {
        // two nodes in one column: a straight vertical connector, edge to edge (owner 2026-11-28:
        // "align them and fix their connectors"; a side-socket curve looped round both nodes)
        const ax = pos[a].x + el[a].offsetWidth / 2, bx = pos[b].x + el[b].offsetWidth / 2;
        const up = pos[b].y < pos[a].y;
        const y1 = up ? pos[a].y : pos[a].y + el[a].offsetHeight;
        const y2 = up ? pos[b].y + el[b].offsetHeight : pos[b].y;
        const k = Math.max(20, Math.abs(y2 - y1) * 0.4) * (up ? -1 : 1);
        return `<path class="${cls}" d="M${ax},${y1} C${ax},${y1 + k} ${bx},${y2 - k} ${bx},${y2}"/>`;
      }
      const txt = label && label !== "dev" && label !== "per-target" && label !== "planned"
        ? `<text class="pipe-ll" x="${mx}" y="${my - 6}">${esc(label)}</text>` : "";
      if (q.x < p.x - 60 && q.y - p.y > 140) {
        // band wrap: out to the right, along the gap above the next band, down into it
        const r = 16, a = p.x + 36, b = q.x - 36, yM = q.y - 72;
        return `<path class="${cls} wrap" d="M${p.x},${p.y} H${a - r} Q${a},${p.y} ${a},${p.y + r} ` +
          `V${yM - r} Q${a},${yM} ${a - r},${yM} H${b + r} Q${b},${yM} ${b},${yM + r} ` +
          `V${q.y - r} Q${b},${q.y} ${b + r},${q.y} H${q.x}"/>`;
      }
      return `<path class="${cls}" d="M${p.x},${p.y} C${p.x + dx},${p.y} ${q.x - dx},${q.y} ${q.x},${q.y}"/>${txt}`;
    }).join("") + bendDots.join("");
    markUsedSockets(G0);
    linkArrows(svg);
    if (ed && ed.sticky && ed.q) stickyDraw(ed.q);           // a redraw while routing keeps the pipe on the pointer
  }

  // Sockets no connector touches fade to 10% (owner 2026-12-03), so the ones in use stand out. Same side rules as
  // drawLinks: a same-column pair joins bottom -> top (or top -> bottom going up); everything else out -> in.
  function markUsedSockets(G0) {
    const used = new Set();
    for (const [a, b] of G0.links) {
      if (!el[a] || !el[b]) continue;
      if (!isGraph(G0) && Math.abs(pos[a].x - pos[b].x) < 40 && Math.abs(pos[a].y - pos[b].y) > 20) {
        const up = pos[b].y < pos[a].y;
        used.add(a + (up ? ":top" : ":bottom")); used.add(b + (up ? ":bottom" : ":top"));
      } else { used.add(a + ":out"); used.add(b + ":in"); }
    }
    for (const id of Object.keys(el))
      el[id].querySelectorAll(":scope > .pipe-sock").forEach((so) => {
        const side = ["in", "out", "top", "bottom"].find((c) => so.classList.contains(c));
        so.classList.toggle("unused", !used.has(id + ":" + side));
      });
  }

  // A small arrow mid-way along every connector, pointing the way the data flows (owner 2026-12-03), in the
  // link's own colour and opacity.
  // owner 2026-12-10: "you can say what the data type is in a pipe ... These datatypes (#) are little circles in the middle
  // of the pipes ... the (#) will inherit the arrow on the pipe so like (F)> shows the direction". The type a pipe carries is
  // what its node gives (tools/pipeline_recipe.py PIPE_IO); out of a split, the row's own layer
  const PIPE_TYPE_WORDS = [["F", "FITS"], ["P", "PNG"], ["J", "JPEG"], ["HC", "hydrogen"], ["OC", "oxygen"], ["SC", "sulfur"],
                           ["M", "mask"], ["S", "stars"], ["D", "dust"], ["R", "removed"]];
  let _ioRec = null, _io = null;
  function pipeType(a, label, b) {
    if (SPLIT_ID(a)) { const k = splitKey(label); return k === "stars" ? "S" : k === "dust" ? "D" : "F"; }
    if (TAP_ID(a)) { const k = tapKey(label); return k === "HC" ? "HC" : k === "OC" ? "OC" : "F"; }
    // owner 2026-12-10: the conditioner's outgoing pipe is its mode's channel: HC for LP -> galaxy, F for IRCUT -> nebula
    if (baseOf(a) === "filter_conditioner") return /@nebula\b/.test(a) ? "F" : "HC";
    if (REC && _ioRec !== REC) { _io = paletteNodes(REC); _ioRec = REC; }
    // owner 2026-12-11: "(P) for the tail end of the pipeline and then (J) for the very last step" -- a node that takes
    // the picture (DSND final, Gaia star colour, Output) reads the lossless PNG the step before it wrote
    if (b && /^P\b/.test(((_io && _io.get(baseOf(b))) || {}).takes || "")) return "P";
    const g = ((_io && _io.get(baseOf(a))) || {}).gives || "F";
    const m = /^(HC|OC|SC|F|P|J|M|S|D|R)\b/.exec(g);
    return m ? m[1] : "F";
  }
  const TYPE_DOT = (t, stroke) => `<circle r="${t.length > 1 ? 10 : 8}" stroke="${stroke}"/><text dy="3.5">${t}</text>`;
  function linkArrows(svg) {
    const add = [], G = famData();
    for (const p of svg.querySelectorAll("path.pipe-link")) {
      const L = p.getTotalLength ? p.getTotalLength() : 0;
      if (L < 30) continue;
      const li = p.dataset.li !== undefined ? Number(p.dataset.li) : null;
      if (li !== null && isGraph(G) && G.links[li] && L >= 36) {
        const [a, b, label] = G.links[li], t = pipeType(a, label, b);
        const m = p.getPointAtLength(L / 2), m2 = p.getPointAtLength(Math.min(L, L / 2 + 3));
        const deg = Math.atan2(m2.y - m.y, m2.x - m.x) * 180 / Math.PI, cs = getComputedStyle(p), r = t.length > 1 ? 10 : 8;
        add.push(`<g class="pipe-dt" opacity="${cs.opacity}" transform="translate(${m.x.toFixed(1)},${m.y.toFixed(1)})">` +
          `<path class="pipe-arrow" d="M${r + 1},-4.5 L${r + 8},0 L${r + 1},4.5 Z" fill="${cs.stroke}" transform="rotate(${deg.toFixed(1)})"/>` +
          `${TYPE_DOT(t, cs.stroke)}</g>`);
        continue;
      }
      // Just before the line enters its node, where it always points INTO the node (owner 2026-12-03: "many arrows
      // visually go against the pipeline flow"): mid-way, a close pair's S-curve doubles back and a band wrap runs
      // left along the gap between bands.
      const at = Math.max(0, L - 16);
      const a = p.getPointAtLength(at), b = p.getPointAtLength(Math.min(L, at + 3));
      const deg = Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI;
      const cs = getComputedStyle(p);
      add.push(`<path class="pipe-arrow" d="M-5,-4 L4,0 L-5,4 Z" fill="${cs.stroke}" opacity="${cs.opacity}"
        transform="translate(${a.x.toFixed(1)},${a.y.toFixed(1)}) rotate(${deg.toFixed(1)})"/>`);
    }
    svg.insertAdjacentHTML("beforeend", add.join(""));
  }

  function applyView() {
    win.querySelector(".pipe-world").style.transform =
      `translate(${view.x}px, ${view.y}px) scale(${view.k})`;
    const cv = win.querySelector(".pipe-canvas"), g = SNAP_PX * view.k;      // owner 2026-12-04: the grid sticks to the
    cv.style.backgroundSize = `${g}px ${g}px, ${g}px ${g}px, ${5 * g}px ${5 * g}px, ${5 * g}px ${5 * g}px`;   // nodes
    cv.style.backgroundPosition = `${view.x}px ${view.y}px`;
    win.querySelector(".pipe-zoom").textContent = Math.round(view.k * 100) + "%";
  }

  function zoomAt(f, cx, cy) {
    const c = win.querySelector(".pipe-canvas").getBoundingClientRect();
    if (cx === undefined) { cx = c.width / 2; cy = c.height / 2; }
    const k = Math.min(2.5, Math.max(0.2, view.k * f));
    view.x = cx - (cx - view.x) * (k / view.k);
    view.y = cy - (cy - view.y) * (k / view.k);
    view.k = k;
    applyView();
  }

  function fit() {
    const c = win.querySelector(".pipe-canvas").getBoundingClientRect();
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const id of Object.keys(pos)) {
      x0 = Math.min(x0, pos[id].x); y0 = Math.min(y0, pos[id].y);
      x1 = Math.max(x1, pos[id].x + el[id].offsetWidth);
      y1 = Math.max(y1, pos[id].y + el[id].offsetHeight);
    }
    if (x1 < x0) return;
    const k = Math.min(1.2, Math.max(0.2, Math.min((c.width - 40) / (x1 - x0), (c.height - 70) / (y1 - y0))));
    view.k = k;
    view.x = (c.width - (x1 - x0) * k) / 2 - x0 * k;
    view.y = (c.height - (y1 - y0) * k) / 2 - y0 * k + 10;
    applyView();
  }

  function exportView() {
    const PAD = 60, G = famData();
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const id of Object.keys(pos)) {
      x0 = Math.min(x0, pos[id].x); y0 = Math.min(y0, pos[id].y);
      x1 = Math.max(x1, pos[id].x + el[id].offsetWidth); y1 = Math.max(y1, pos[id].y + el[id].offsetHeight);
    }
    for (const b of (G && G.boxes) || []) {
      x0 = Math.min(x0, b.x); y0 = Math.min(y0, b.y - 36); x1 = Math.max(x1, b.x + b.w); y1 = Math.max(y1, b.y + b.h);
    }
    view.k = 1; view.x = PAD - x0; view.y = PAD - y0; applyView();
    const rects = {};
    for (const id of Object.keys(pos)) rects[id] = [pos[id].x - x0 + PAD, pos[id].y - y0 + PAD, el[id].offsetWidth, el[id].offsetHeight];
    let out = document.getElementById("pipe-export");
    if (!out) { out = document.createElement("script"); out.type = "application/json"; out.id = "pipe-export"; document.body.appendChild(out); }
    out.textContent = JSON.stringify({ w: Math.ceil(x1 - x0 + 2 * PAD), h: Math.ceil(y1 - y0 + 2 * PAD), rects,
                                       draw: exportDrawing(x0 - PAD, y0 - PAD) });
  }
  // Owner 2026-12-12: the site DRAWS the editor instead of showing a screenshot of it (the screenshot's stretch
  // switches looked real and did nothing). Everything the editor drew, in export coordinates, with the colours the
  // editor computed written in -- the site needs none of this stylesheet. No settings or values: the export mode
  // hides them, and hidden elements are skipped.
  function exportDrawing(ox, oy) {
    const world = win.querySelector(".pipe-world"), wr = world.getBoundingClientRect();
    const at = (e) => { const r = e.getBoundingClientRect(); return [r.left - wr.left - ox, r.top - wr.top - oy, r.width, r.height]; };
    const shown = (e) => e && getComputedStyle(e).display !== "none" && getComputedStyle(e).visibility !== "hidden";
    const nodes = Object.keys(pos).map((id) => {
      const d = el[id], cs = getComputedStyle(d), nh = d.querySelector(".pipe-nh");
      const [x, y, w, h] = at(d);
      const rel = (e) => { const a = at(e); return [a[0] - x, a[1] - y, a[2], a[3]]; };
      const img = d.querySelector("img.pipe-img");
      const src = img ? decodeURIComponent(new URL(img.getAttribute("src") || "", location.href).pathname) : "";   // absolute or not: the path
      return { id, x, y, w, h, cls: [...d.classList].filter((c) => /^(cat-|st-)/.test(c)),
        bg: cs.backgroundColor, border: `${cs.borderTopWidth} ${cs.borderTopStyle} ${cs.borderTopColor}`, op: cs.opacity,
        head: nh ? { h: nh.offsetHeight, bg: getComputedStyle(nh).backgroundColor, color: getComputedStyle(nh).color } : null,
        title: (d.querySelector(".pipe-nt") || {}).textContent || id,
        badge: shown(d.querySelector(".pipe-badge")) ? d.querySelector(".pipe-badge").textContent : "",
        rows: [...d.querySelectorAll(".pipe-cat-row")].filter(shown).map((r) => ({ at: rel(r),
          label: ((r.querySelector("span:not(.pipe-sock):not(.pipe-cat-base)") || {}).textContent || "").trim(),
          color: getComputedStyle(r).color })),
        img: img && shown(img) ? { at: rel(img), src, pass: img.classList.contains("pass"),
          border: `${getComputedStyle(img).borderTopStyle} ${getComputedStyle(img).borderTopColor}`, op: getComputedStyle(img).opacity } : null };
    });
    const boxes = [...world.querySelectorAll(".pipe-box")].map((b) => ({ at: at(b),
      title: (b.querySelector(".pipe-box-h") || {}).textContent || "", border: getComputedStyle(b).borderTopColor }));
    const svg = win.querySelector(".pipe-links");
    const PAINT = ["fill", "stroke", "stroke-width", "stroke-dasharray", "opacity", "fill-opacity", "stroke-opacity",
                   "font-size", "font-weight", "letter-spacing", "text-anchor", "dominant-baseline"];
    const GEOM = ["d", "x", "y", "cx", "cy", "r", "rx", "ry", "width", "height", "x1", "y1", "x2", "y2", "points", "transform"];
    const ser = (e) => {
      if (!shown(e)) return null;
      const o = { t: e.tagName.toLowerCase(), a: {} };
      for (const k of GEOM) if (e.hasAttribute(k)) o.a[k] = e.getAttribute(k);
      const cs = getComputedStyle(e);
      for (const k of PAINT) { const v = cs.getPropertyValue(k); if (v && v !== "normal" && v !== "auto") o.a[k] = v; }
      if (o.t === "text") o.text = e.textContent;
      const kids = [...e.children].map(ser).filter(Boolean);
      if (kids.length) o.c = kids;
      return o;
    };
    // the wires' SVG sits at the world's origin; where that lands in export coordinates, measured, not assumed
    return { svgAt: svg ? at(svg).slice(0, 2) : [-ox, -oy], nodes, boxes, svg: svg ? [...svg.children].map(ser).filter(Boolean) : [],
             pipeline: PIPE === BUILTIN ? BUILTIN_NAME : PIPE, images: PIPE_HIT ? "pipeline" : "album" };
  }

  function wireCanvas() {
    const cv = win.querySelector(".pipe-canvas");
    let drag = null;
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = cv.getBoundingClientRect();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    cv.addEventListener("pointerdown", (e) => {
      if (custom()) { try { cv.setPointerCapture(e.pointerId); } catch (_) { /* synthetic or ended pointer */ } edDown(e, cv); return; }
      if (e.button !== 0) return;
      // owner 2026-12-04 "I still can't click node lines": the album's wires select too (highlighted, named in the panel)
      if (e.target.matches && e.target.matches("path.pipe-link.user, path.pipe-link-hit")) {
        selLink = Number(e.target.dataset.li); drawLinks();
        const [a0, b0, l0] = famData().links[selLink] || [];
        const nm = (id) => (famData().nodes.find((n) => n.id === id) || {}).title || id;
        win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">Wire</div><div class="pipe-does"><b>${esc(nm(a0))}</b> → <b>${esc(nm(b0))}</b>${l0 ? ` · ${esc(l0)}` : ""}</div>`;
        return;
      }
      if (selLink !== null) { selLink = null; drawLinks(); }
      const node = e.target.closest(".pipe-node");
      drag = { sx: e.clientX, sy: e.clientY, moved: false, id: node ? node.dataset.id : null,
               ox: node ? pos[node.dataset.id].x : view.x, oy: node ? pos[node.dataset.id].y : view.y };
      cv.setPointerCapture(e.pointerId);
      cv.classList.add(node ? "moving-node" : "panning");
    });
    cv.addEventListener("pointermove", (e) => {
      if (custom()) { edMove(e); return; }
      if (!drag) return;
      const dx = e.clientX - drag.sx, dy = e.clientY - drag.sy;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (!drag.moved) return;
      if (drag.id) {
        pos[drag.id] = { x: toGrid(drag.ox + dx / view.k), y: toGrid(drag.oy + dy / view.k) };
        place(drag.id);
        drawLinks();
      } else {
        view.x = drag.ox + dx; view.y = drag.oy + dy;
        applyView();
      }
    });
    const end = (e) => {
      if (custom()) { edUp(e, cv); return; }
      if (!drag) return;
      cv.classList.remove("moving-node", "panning");
      if (drag.id && drag.moved) {
        store.set(posKey(), pos);
        if (custom()) { relink(famData()); saveUser(PIPE); drawLinks(); }
      }
      if (drag.id && !drag.moved) select(drag.id);
      if (!drag.id && !drag.moved) select(null);
      drag = null;
    };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
  }

  function select(id) {
    sel = id;
    if (FILTER_INV === null) {
      FILTER_INV = {};
      loadFilterInv().then(() => { if (sel) select(sel); });
    }
    Object.values(el).forEach((d) => d.classList.toggle("sel", d.dataset.id === id));
    const info = win.querySelector(".pipe-info");
    if (!id) { info.innerHTML = familyInfo(); return; }
    const n = famData().nodes.find((x) => x.id === id);
    const rows = (a, cols) => a.length ? `<table class="pipe-t"><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>` +
      a.map((r) => `<tr>${r.map((v) => `<td>${esc(fmt2(v))}</td>`).join("")}</tr>`).join("") + "</table>" : `<div class="pipe-none">none</div>`;
    // owner 2026-12-03: "for every node ... show the controls first and then the pipeline image before and after
    // images in the node" -- title, then the controls (settings, pins, per-target overrides), then the images, then
    // what the step is and what it handles.
    info.innerHTML = `
      <div class="pipe-ih cat-${n.cat}">${esc(n.title)} <span class="pipe-badge st-${stOf(n)}">${esc(stOf(n))}${STG && STG.status ? ` for ${esc(TGT)}` : ""}</span></div>
      ${custom() && n.type === "category" ? categoryBlock(n) : custom() ? editBlock(n) : `<div class="pipe-sh">Settings</div>${rows(n.params, ["flag", "value", "from"])}${pinBlock(baseOf(n.id))}`}
      ${tuneBlock(n)}
      <div class="pipe-sh">Per-target overrides</div>${rows(n.overrides, ["target", "flag", "value"])}
      <div class="pipe-img-slot"></div>
      <div class="pipe-kv">${custom() ? "" : `<span>family</span><b>${esc(fam)}</b>`}<span>stage</span><b>${esc(n.where)}</b><span>code</span><b>${esc(n.file)}</b></div>
      ${custom() && USER[PIPE].lastTest && USER[PIPE].lastTest.node === n.id ? `<div class="pipe-sh">Last test · ${esc(USER[PIPE].lastTest.set || "")} · ${esc(USER[PIPE].lastTest.at || "")}</div>
        <div class="pt-last-slot"></div>` : ""}
      <div class="pipe-sh">Handles</div>${n.fixes.length ? `<div class="pipe-chips">${n.fixes.map((s) =>
        `<span class="pipe-chip fix${s === problem ? " hit" : ""}">${esc(s)}</span>`).join("")}</div>` : `<div class="pipe-none">—</div>`}
      <div class="pipe-sh">Measured</div>${n.facts.length ? `<ul class="pipe-facts">${n.facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>` : `<div class="pipe-none">—</div>`}
      <div class="pipe-sh">What it does</div><div class="pipe-does">${esc(n.does)}</div>`;
    if (STG) {
      const lay = (NODE_IMG[baseOf(id)] || {}).layout || "ba";
      const head = lay === "ba" ? "before / after this step" : "this step";
      info.querySelector(".pipe-img-slot").insertAdjacentHTML("afterbegin",
        `<div class="pipe-sh">${esc(TGT)} · ${head}</div>${compareBlock(id, n)}${cmpBlock(id)}${factsBlock(id)}${curveBlock(id)}${subsBlock(id)}${scatterBlock(id)}`
        + (STG.made_with && STG.made_with.warn ? `<div class="pipe-warn">⚠ ${esc(STG.made_with.warn)}</div>` : ""));
      wireCompare(info);
      wireExtras(info);
      wireEdit(info, n);
      if ((NODE_IMG[baseOf(id)] || {}).zoom || NOISE.has(baseOf(id))) info.querySelector('.ba-modes button[data-m="zoom"]')?.click();
    }
    if (custom() && !STG) { if (n.type === "category") wireCategory(info, n); else wireEdit(info, n); }
    const lts = custom() && USER[PIPE].lastTest, slot = info.querySelector(".pt-last-slot");
    if (lts && slot) testPicture(slot, n.id, lts.image, lts.image_view, lts.at, "Last test result", "pt-preview");
  }

  /* ── Pinned settings: a dropdown per pinnable key (owner 2026-12-03, the denoise model) ── */
  let PINS = null;
  async function loadPins() {
    // never null after a try: a server without the route (app not restarted) must not loop select -> pinBlock -> load
    try { const r = await fetch(`/node-settings?t=${Date.now()}`, { cache: "no-store" }); PINS = r.ok ? await r.json() : {}; }
    catch (e) { PINS = {}; }
    if (sel) select(sel);
  }
  function pinBlock(id) {
    if (PINS === null) { loadPins(); return ""; }
    const c = (PINS.choices || {})[id];
    if (!c) return "";
    const cur = (PINS.settings || {})[id] || {};
    return `<div class="pipe-sh">Controls</div><table class="pipe-t">${Object.entries(c).map(([k, d]) =>
      `<tr><td title="${esc(d.help || "")}">${esc(d.label)}</td><td><select class="pin-v" data-node="${esc(id)}" data-key="${esc(k)}">${
        d.options.map((o) => `<option ${(cur[k] || d.default) === o ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></td></tr>`).join("")}</table>`;
  }
  document.addEventListener("change", async (e) => {
    const s = e.target.closest && e.target.closest("select.pin-v");
    if (!s) return;
    if (win && win.classList.contains("pipe-locked")) { loadPins(); return; }   // a locked pipeline's panel saves nothing
    try {
      const r = await fetch("/node-settings", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: s.dataset.node, key: s.dataset.key, value: s.value }) });
      const d = await r.json();
      if (d.ok) PINS.settings = d.settings; else { alertLine(d.error || "not saved"); loadPins(); }
    } catch (err) { loadPins(); }
  });
  function alertLine(msg) { console.warn("pin:", msg); }

  function fmt2(v) { return v === true ? "on" : v === false ? "off" : (v === null || v === "" ? "—" : v); }

  /* ── The step's own numbers, curves and every photo at this step ───────────── */
  function factsBlock(id) {
    const rows = [];
    for (const s of stagesFor(id)) for (const [a, b] of s.facts || []) rows.push([a, b]);
    if (id === "stack" && TGT && FILTER_INV && FILTER_INV.targets && FILTER_INV.targets[TGT]) {
      const f = FILTER_INV.targets[TGT], fs = (f.staged || {}).filters || {};
      const present = ["IRCUT", "LP"];
      rows.push(["subs by filter", present.map(k => `${k} ${fs[k]?.subs || 0}`).join(" · ")]);
      const h = present.filter(k => fs[k]?.hours).map(k => `${k} ${fs[k].hours} h`).join(" · ");
      if (h) rows.push(["hours by filter", h]);
      if (f.mixed) rows.push(["production master", `MIXED · ${f.dominant || "?"} dominates`]);
      else if (f.mixed === false) rows.push(["production master", `${f.dominant || "single"} only`]);
    }
    if (!rows.length) return "";
    const seen = new Set();
    const uniq = rows.filter(([a, b]) => { const k = a + "|" + b; if (seen.has(k)) return false; seen.add(k); return true; });
    const t = (STG.timings || []).filter(([k]) => (TIME_OF[baseOf(id)] || []).includes(k));
    const mine = (TIMES && TIMES[TGT]) || {};
    const exact = (NODE_TIMES[id] || []).filter((k) => mine[k] != null).map((k) => [k.includes("@2x") ? "time (2x pass)" : "time", fmtDur(mine[k])]);
    return `<div class="pipe-sh">Measured · ${esc(TGT)}</div><table class="pipe-t">${uniq.map(([a, b]) =>
      `<tr><td>${esc(a)}</td><td><b>${esc(b)}</b></td></tr>`).join("")}${t.map(([k, v]) =>
      `<tr><td>time this step took</td><td><b>${v} s</b></td></tr>`).join("")}${exact.map(([a, b]) =>
      `<tr><td>${esc(a)}</td><td><b>${esc(b)}</b></td></tr>`).join("")}</table>`;
  }
  // explicit step times (pipeline/step_timer.py -> data/step_timings.json), per photo, by node id
  let TIMES = null;
  async function loadTimes() {
    try { const r = await fetch(`/data/step_timings.json?t=${Date.now()}`, { cache: "no-store" }); TIMES = r.ok ? await r.json() : null; }
    catch (e) { TIMES = null; }
  }
  const fmtDur = (s) => (s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 60 ? `${(s / 60).toFixed(1)} min` : `${Math.round(s)} s`);
  const NODE_TIMES = { stack: ["stack"], supersample: ["supersample"], bgext: ["bgext"], pcc: ["pcc", "pcc@2x"],
    sky_colour: ["sky_colour", "sky_colour@2x"], denoise: ["denoise", "denoise@2x"], stretch: ["stretch", "stretch@2x"],
    starnet: ["starnet", "starnet@2x"], handback: ["handback", "handback@2x"], tone: ["finish", "finish@2x"],
    minimal: ["finish", "finish@2x"], final_denoise: ["final_denoise", "final_denoise@2x"], sharpen: ["sharpen", "sharpen@2x"],
    mscale_nr: ["mscale_nr", "mscale_nr@2x"],
    shrink: ["shrink"], output: ["condition"] };
  const TIME_OF = { bgext: ["DBE"], pcc: ["plate solve + colour"], denoise: ["AI denoise"], stretch: ["colour smooth + stretch"],
    starnet: ["StarNet split"], handback: ["protect / hand-back"], tone: ["tone"], minimal: ["min_smooth"], blowout: ["blowout"],
    balance: ["balance"], midband: ["midband"], saturation: ["saturation"], carpet: ["carpet"], recombine: ["recombine"],
    starcolour: ["starcolour"], final_denoise: ["final AI denoise"], disk_lift: ["disk lift"], sharpen: ["sharpen"] };

  function cmpBlock(id) {
    if (!CMP || !STG2) return "";
    const A = ((NODE_IMG[baseOf(id)] || {}).after || []).map((k) => STG2.stages.find((s) => s.key === k)).find(Boolean);
    if (!A) return `<div class="pipe-sh">vs ${esc(CMP)}</div><div class="pipe-none">No image at this step for ${esc(CMP)}${STG2.absent && STG2.absent[((NODE_IMG[baseOf(id)] || {}).after || [])[0]] ? ": " + esc(STG2.absent[NODE_IMG[baseOf(id)].after[0]]) : ""}.</div>`;
    const url = `/data/${OLD_SPD()}/${encodeURIComponent(CMP)}/${encodeURIComponent(A.file)}?v=${Math.round(A.made || 0)}`;
    return `<div class="pipe-sh">vs ${esc(CMP)} · same step</div><figure class="pipe-extra"><img src="${url}" alt=""><figcaption>${esc(A.title)}${A.note ? ` · ${esc(A.note)}` : ""}</figcaption></figure>`;
  }

  // chart colours: the app is dark; categorical slots 1-3 (the only ones that stay
  // apart pairwise in a scatter), dark steps
  const CLS = { galaxy: "#338ced", nebula: "#e76624", cluster: "#00a888" };
  const CLS_OTHER = "#9c9c9c";
  const INK = "#efefef", INK2 = "#9c9c9c", GRID = "#303030", AXIS = "#474747", SURF = "var(--bg-2)";
  const N_ = (r, n, k) => ((r.nodes || {})[n] || {})[k];
  const dif = (a, b) => (a == null || b == null) ? null : a - b;
  const cast = (rg, bg) => (rg == null || bg == null) ? null : 100 * Math.max(Math.abs(rg - 1), Math.abs(bg - 1));
  // x = the reading the step answers to, y = what the step did (empirical, per photo)
  const SCATTER = {
    subs: { x: (r) => N_(r, "subs", "subs"), y: (r) => (N_(r, "subs", "integration_s") || 0) / 3600, xl: "subs in the collection", yl: "integration (h)" },
    discard: { x: (r) => N_(r, "discard", "transparency"), y: (r) => N_(r, "discard", "lost_pct"), xl: "night's median transparency (gate)", yl: "integration dropped (%)" },
    register: { x: (r) => N_(r, "register", "rotation_span_deg"), y: (r) => N_(r, "register", "covered95_pct"), xl: "field rotation over the collection (deg)", yl: "frame covered by ≥95% of subs (%)" },
    stack: { x: (r) => { const s = N_(r, "stack", "integration_s"); return s ? Math.sqrt(s / 60) : null; }, y: (r) => N_(r, "stack", "snr"), xl: "√ integration (√ min)", yl: "subject SNR at the stack" },
    supersample: { x: (r) => N_(r, "supersample", "subject_frac"), y: (r) => N_(r, "supersample", "two_x"), xl: "subject size / frame's short side", yl: "2x: on 1, off 0" },
    bgext: { x: (r) => N_(r, "bgext", "subject_frac"), y: (r) => N_(r, "bgext", "sky_mid_x_fine"), xl: "subject size / frame's short side", yl: "sky mottle left (4-32 px / pixel noise)" },
    pcc: { x: (r) => cast(N_(r, "pcc", "sky_r_g_in"), N_(r, "pcc", "sky_b_g_in")), y: (r) => cast(N_(r, "pcc", "sky_r_g"), N_(r, "pcc", "sky_b_g")), xl: "sky colour cast going in (%)", yl: "after calibration (%)" },
    sky_colour: { x: (r) => N_(r, "pcc", "sky_r_g"), y: (r) => N_(r, "pcc", "sky_b_g"), xl: "sky R / G", yl: "sky B / G" },
    denoise: { x: (r) => N_(r, "denoise", "snr_in"), y: (r) => N_(r, "denoise", "removed_pct"), xl: "subject SNR going in", yl: "sky noise removed (%)" },
    stretch: { x: (r) => N_(r, "stretch", "snr_in"), y: (r) => N_(r, "stretch", "chroma"), xl: "subject SNR going in", yl: "sky colour noise after (a*/b*)" },
    tone: { x: (r) => N_(r, "stack", "snr"), y: (r) => N_(r, "tone", "snr"), xl: "subject SNR at the stack", yl: "subject above sky after tone (σ)" },
    blowout: { x: (r) => N_(r, "tone", "subject"), y: (r) => N_(r, "blowout", "subject"), xl: "subject level after tone", yl: "after core HDR" },
    balance: { x: (r) => N_(r, "balance", "fine_in"), y: (r) => N_(r, "balance", "fine"), xl: "fine noise going in (1:1)", yl: "fine noise after" },
    midband: { x: (r) => N_(r, "midband", "mid_in"), y: (r) => N_(r, "midband", "mid"), xl: "4-32 px mottle going in", yl: "mottle after" },
    minimal: { x: (r) => N_(r, "minimal", "fine_in"), y: (r) => N_(r, "minimal", "fine"), xl: "fine noise going in (1:1)", yl: "fine noise after" },
    // absolute, not %: a photo with almost no colour going in reads as +1000%
    saturation: { x: (r) => dif(N_(r, "saturation", "chroma"), N_(r, "saturation", "chroma_in")), y: (r) => dif(N_(r, "saturation", "subject_chroma"), N_(r, "saturation", "subject_chroma_in")), xl: "sky colour noise added (a*/b*)", yl: "subject colour gained (chroma)" },
    carpet: { x: (r) => N_(r, "carpet", "fine_in"), y: (r) => N_(r, "carpet", "fine"), xl: "noise going in (1:1)", yl: "noise after" },
    recombine: { x: (r) => N_(r, "saturation", "sky"), y: (r) => N_(r, "recombine", "sky"), xl: "starless sky level", yl: "sky level with the stars back" },
    starcolour: { x: (r) => N_(r, "starcolour", "chroma_in"), y: (r) => N_(r, "starcolour", "chroma"), xl: "sky colour noise going in", yl: "after" },
    output: { x: (r) => N_(r, "stack", "snr"), y: (r) => N_(r, "output", "snr"), xl: "subject SNR at the stack", yl: "subject SNR in the final" },
    crop: { x: (r) => N_(r, "register", "covered95_pct"), y: (r) => N_(r, "crop", "kept_pct"), xl: "frame covered by ≥95% of subs (%)", yl: "crop keeps (%)" },
  };

  function ticks(lo, hi, n) {
    const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12));
    return out;
  }
  const tf = (v) => Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? (+v.toFixed(1)).toString() : (+v.toPrecision(3)).toString();

  // an SVG plot frame: returns {svg parts, sx, sy}
  function frame(W, H, xs, ys, xl, yl) {
    const L = 46, Rm = 10, T = 8, Bm = 36;
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const px = (x1 - x0) * 0.06 || Math.abs(x0) * 0.1 || 1, py = (y1 - y0) * 0.08 || Math.abs(y0) * 0.1 || 1;
    x0 -= px; x1 += px; y0 -= py; y1 += py;
    const sx = (v) => L + (v - x0) / (x1 - x0) * (W - L - Rm), sy = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - Bm);
    const xt = ticks(x0, x1, 4), yt = ticks(y0, y1, 4);
    const g = [
      ...yt.map((v) => `<line x1="${L}" x2="${W - Rm}" y1="${sy(v)}" y2="${sy(v)}" stroke="${GRID}" stroke-width="1"/><text x="${L - 5}" y="${sy(v) + 3}" text-anchor="end" class="ax">${tf(v)}</text>`),
      ...xt.map((v) => `<text x="${sx(v)}" y="${H - Bm + 13}" text-anchor="middle" class="ax">${tf(v)}</text>`),
      `<line x1="${L}" x2="${W - Rm}" y1="${H - Bm}" y2="${H - Bm}" stroke="${AXIS}"/>`,
      `<text x="${(L + W - Rm) / 2}" y="${H - 6}" text-anchor="middle" class="axt">${esc(xl)}</text>`,
      `<text transform="translate(11 ${(T + H - Bm) / 2}) rotate(-90)" text-anchor="middle" class="axt">${esc(yl)}</text>`];
    return { g: g.join(""), sx, sy };
  }

  function scatterBlock(id) {
    const sp = SCATTER[id];
    if (!sp) return "";
    if (!READ) return `<div class="pipe-sh">All photos at this step</div><div class="pipe-none">No readings yet (data/step_readings.json): every render records them.</div>`;
    const pts = [];
    for (const [tid, r] of Object.entries(READ.targets || {})) {
      const x = sp.x(r), y = sp.y(r);
      if (x == null || y == null || !isFinite(x) || !isFinite(y)) continue;
      pts.push({ tid, name: r.name || tid, cls: r.class, x, y, own: !!((r.overrides || {})[id]), me: tid === TGT });
    }
    const head = `<div class="pipe-sh">All photos at this step · ${pts.length} measured</div>`;
    if (pts.length < 2) return head + `<div class="pipe-none">Too few photos measured at this step yet: every render from now on records it.</div>`;
    const W = 410, H = 250;
    const f = frame(W, H, pts.map((p) => p.x), pts.map((p) => p.y), sp.xl, sp.yl);
    pts.sort((a, b) => a.me - b.me);              // this photo on top
    const dots = pts.map((p) => {
      const c = CLS[p.cls] || CLS_OTHER, cx = f.sx(p.x), cy = f.sy(p.y);
      const mark = p.own
        ? `<circle cx="${cx}" cy="${cy}" r="4" fill="${SURF}" stroke="${c}" stroke-width="2"/>`
        : `<circle cx="${cx}" cy="${cy}" r="4" fill="${c}" stroke="${SURF}" stroke-width="2"/>`;
      const ring = p.me ? `<circle cx="${cx}" cy="${cy}" r="8" fill="none" stroke="${INK}" stroke-width="2"/><text x="${cx + 11}" y="${cy + 4}" class="lab">${esc(p.name)}</text>` : "";
      return `<g class="pt" data-tip="${esc(p.name)} (${esc(p.cls || "?")}) · ${esc(sp.xl)} ${tf(p.x)} · ${esc(sp.yl)} ${tf(p.y)}${p.own ? " · own settings" : ""}">${mark}<circle cx="${cx}" cy="${cy}" r="10" fill="transparent"/>${ring}</g>`;
    }).join("");
    const classes = [...new Set(pts.map((p) => p.cls))].sort();
    const legend = classes.map((c) => `<span><i style="background:${CLS[c] || CLS_OTHER}"></i>${esc(c || "other")}</span>`).join("")
      + `<span><i class="hollow"></i>own settings for this step</span><span><i class="ring"></i>${esc(TGT)}</span>`;
    const table = `<details class="pipe-tv"><summary>table</summary><table class="pipe-t"><tr><th>photo</th><th>${esc(sp.xl)}</th><th>${esc(sp.yl)}</th></tr>${
      [...pts].sort((a, b) => a.x - b.x).map((p) => `<tr${p.me ? ' class="me"' : ""}><td>${esc(p.name)}${p.own ? " *" : ""}</td><td>${tf(p.x)}</td><td>${tf(p.y)}</td></tr>`).join("")}</table></details>`;
    return head + `<div class="pipe-chart"><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(sp.yl)} against ${esc(sp.xl)}, one dot per photo">${f.g}${dots}</svg><div class="pipe-tip"></div></div><div class="pipe-legend2">${legend}</div>${table}`;
  }

  function curveBlock(id) {
    const s = stagesFor(id).find((x) => x.curve);
    if (!s) return "";
    const c = s.curve, W = 410, H = 230;
    const pts = c.x.map((x, i) => [x, c.y[i]]).filter((p) => p[1] != null);
    if (pts.length < 3) return "";
    const f = frame(W, H, pts.map((p) => p[0]), pts.map((p) => p[1]), c.x_label + " (" + (c.before || "before") + ")", c.y_label);
    const hmax = Math.max(...c.hist_in, 1);
    const bw = (f.sx(c.x[c.x.length - 1]) - f.sx(c.x[0])) / c.hist_in.length;
    const hx0 = f.sx(c.x[0]) - bw / 2;
    const bars = c.hist_in.map((v, i) => `<rect x="${hx0 + i * bw}" y="${H - 36 - (v / hmax) * 60}" width="${Math.max(bw - 1, 1)}" height="${(v / hmax) * 60}" fill="${INK2}" opacity="0.22"/>`).join("");
    const line = `<polyline fill="none" stroke="${CLS.galaxy}" stroke-width="2" points="${pts.map((p) => `${f.sx(p[0])},${f.sy(p[1])}`).join(" ")}"/>`;
    let out = `<div class="pipe-sh">Measured curve · ${esc(s.title)}</div><div class="pipe-chart"><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="output against input">${f.g}${bars}${line}</svg></div>
      <div class="pipe-foot">Each point: the median output of this photo's pixels at that input. Grey bars: where its pixels are going in.</div>`;
    if (c.detail && c.detail.some((v) => v != null)) {
      const dp = c.x.map((x, i) => [x, c.detail[i]]).filter((p) => p[1] != null);
      const g = frame(W, 190, dp.map((p) => p[0]), dp.map((p) => p[1]).concat([1]), c.x_label, "fine detail out / what the curve alone gives");
      const one = `<line x1="46" x2="${W - 10}" y1="${g.sy(1)}" y2="${g.sy(1)}" stroke="${INK2}" stroke-dasharray="4 3"/>`;
      out += `<div class="pipe-chart"><svg viewBox="0 0 ${W} 190" width="100%" role="img" aria-label="detail ratio against input">${g.g}${one}<polyline fill="none" stroke="${CLS.nebula}" stroke-width="2" points="${dp.map((p) => `${g.sx(p[0])},${g.sy(p[1])}`).join(" ")}"/></svg></div>
        <div class="pipe-foot">Detail curve: 1 (dashed) = the step only applied its curve; above = it added local contrast, below = it flattened it.</div>`;
    }
    return out;
  }

  // the Subs and discard steps: every sub through the night (C5)
  function subsBlock(id) {
    if (!["subs", "discard"].includes(id) || !SUBROWS || SUBROWS.length < 2) return "";
    const rows = SUBROWS.filter((r) => r.stars != null);
    if (rows.length < 2) return "";
    const W = 410, H = 200;
    const f = frame(W, H, rows.map((_, i) => i), rows.map((r) => r.stars), "subs in time order", "stars found (gate)");
    const dots = rows.map((r, i) => {
      const cx = f.sx(i), cy = f.sy(r.stars);
      const m = r.kept ? `<circle cx="${cx}" cy="${cy}" r="3" fill="${CLS.galaxy}"/>` : `<circle cx="${cx}" cy="${cy}" r="4" fill="${SURF}" stroke="${CLS.nebula}" stroke-width="2"/>`;
      return `<g class="pt" data-tip="${esc(r.t)} · ${r.stars} stars · SNR ${r.snr != null ? Math.round(r.snr) : "?"} · ${r.kept ? "kept" : "dropped"}">${m}<circle cx="${cx}" cy="${cy}" r="8" fill="transparent"/></g>`;
    }).join("");
    const nd = rows.filter((r) => !r.kept).length;
    return `<div class="pipe-sh">Every sub through the night · ${rows.length} subs, ${nd} dropped</div><div class="pipe-chart"><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="stars found per sub, in time order">${f.g}${dots}</svg><div class="pipe-tip"></div></div>
      <div class="pipe-legend2"><span><i style="background:${CLS.galaxy}"></i>kept</span><span><i class="hollow o"></i>dropped</span></div>`;
  }

  function wireExtras(info) {
    // hover: the nearest dot's values
    info.querySelectorAll(".pipe-chart").forEach((ch) => {
      const tip = ch.querySelector(".pipe-tip");
      if (!tip) return;
      ch.addEventListener("mousemove", (e) => {
        const g = e.target.closest(".pt");
        if (!g) { tip.style.display = "none"; return; }
        const r = ch.getBoundingClientRect();
        tip.textContent = g.dataset.tip;
        tip.style.display = "block";
        tip.style.left = Math.min(e.clientX - r.left + 12, r.width - 200) + "px";
        tip.style.top = (e.clientY - r.top + 12) + "px";
      });
      ch.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    });
    // stars over the starless layer, at the slider's opacity (screen blend)
    const bl = info.querySelector(".pipe-blend");
    if (bl) {
      const cv = bl.querySelector("canvas"), ctx = cv.getContext("2d");
      const a = new Image(), b = new Image();
      let ready = 0, base = null, top = null;
      const draw = () => {
        if (ready < 2) return;
        const al = +info.querySelector(".blend-r").value / 100;
        const out = ctx.createImageData(cv.width, cv.height);
        for (let i = 0; i < out.data.length; i += 4) {
          for (let c = 0; c < 3; c++) {
            const s = base[i + c] / 255, t = top[i + c] / 255 * al;
            out.data[i + c] = 255 * (1 - (1 - s) * (1 - t));
          }
          out.data[i + 3] = 255;
        }
        ctx.putImageData(out, 0, 0);
        info.querySelector(".blend-v").textContent = `stars ${Math.round(al * 100)}%`;
      };
      const grab = (img) => {
        const c = document.createElement("canvas"); c.width = cv.width; c.height = cv.height;
        const x = c.getContext("2d"); x.drawImage(img, 0, 0, cv.width, cv.height);
        return x.getImageData(0, 0, cv.width, cv.height).data;
      };
      a.onload = () => { cv.width = a.naturalWidth; cv.height = a.naturalHeight; base = grab(a); ready++; if (b.complete && b.naturalWidth) { top = grab(b); ready = 2; } draw(); };
      b.onload = () => { if (cv.width) { top = grab(b); ready++; draw(); } };
      a.src = bl.dataset.base; b.src = bl.dataset.top;
      info.querySelector(".blend-r").addEventListener("input", draw);
    }
    // the full-resolution render: open it to inspect (wheel zooms, drag pans)
    const full = info.querySelector(".pipe-full");
    if (full) full.addEventListener("click", () => fullView(full.dataset.url));
  }

  function fullView(url) {
    document.querySelector(".stage-lightbox")?.remove();
    const box = document.createElement("div");
    box.className = "stage-lightbox pipe-fullview";
    box.innerHTML = `<div class="fv-scroll"><img src="${esc(url)}" alt=""></div><div class="fv-bar">wheel = zoom · drag = pan · Esc closes</div>`;
    document.body.appendChild(box);
    const sc = box.querySelector(".fv-scroll"), im = box.querySelector("img");
    let k = 0;
    im.onload = () => { k = Math.min(sc.clientWidth / im.naturalWidth, sc.clientHeight / im.naturalHeight); im.style.width = im.naturalWidth * k + "px"; };
    sc.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = sc.getBoundingClientRect(), fx = (e.clientX - r.left + sc.scrollLeft) / (im.naturalWidth * k), fy = (e.clientY - r.top + sc.scrollTop) / (im.naturalHeight * k);
      k = Math.min(8, Math.max(0.05, k * Math.exp(-e.deltaY * 0.0015)));
      im.style.width = im.naturalWidth * k + "px";
      sc.scrollLeft = fx * im.naturalWidth * k - (e.clientX - r.left);
      sc.scrollTop = fy * im.naturalHeight * k - (e.clientY - r.top);
    }, { passive: false });
    let d = null;
    sc.addEventListener("pointerdown", (e) => { d = { x: e.clientX, y: e.clientY, l: sc.scrollLeft, t: sc.scrollTop }; sc.setPointerCapture(e.pointerId); });
    sc.addEventListener("pointermove", (e) => { if (d) { sc.scrollLeft = d.l - (e.clientX - d.x); sc.scrollTop = d.t - (e.clientY - d.y); } });
    sc.addEventListener("pointerup", () => { d = null; });
    const key = (e) => { if (e.key === "Escape") { e.stopImmediatePropagation(); box.remove(); document.removeEventListener("keydown", key, true); } };
    document.addEventListener("keydown", key, true);
  }



  // ════════════════════════════════════════════════════════════════════════════
  // One graph per pipeline (owner 2026-11-29: "make Galaxy Nebula and Cluster a node that goes in
  // between subs and stack, this way the pipeline is in one graph. We can call it a category node").
  // A user pipeline is P.graph = {kind:"graph", nodes, links, layout, boxes}; the CATEGORY node sends
  // each target down one branch: its categories are tried top to bottom, the first that matches wins
  // (base class, object type, size in the frame). Links are explicit: drawn socket to socket.
  // ════════════════════════════════════════════════════════════════════════════
  const BASES = ["galaxy", "nebula", "cluster"];
  const CAT_NODE = () => ({
    id: "category", title: "Category", cat: "category", where: "route", type: "category", status: "on",
    takes: "F linear subs", gives: "F linear subs per class lane",
    params: [], overrides: [], facts: [], fixes: [], file: "the pipeline's own routing",
    does: "Sends each target down the branch for its kind. Categories are tried top to bottom; the first one a target matches wins. Add your own: by object type (planetary nebula, dark nebula) or by how much of the frame it fills.",
    categories: BASES.map((b) => ({ key: b, label: b[0].toUpperCase() + b.slice(1), base: b, types: "", min_pct: null, max_pct: null })),
  });
  const isGraph = (F) => F && F.kind === "graph";
  // owner 2026-11-29: "generalized image compositing nodes like combine with % threshold, saturation HSV,
  // sharpness, brightness" -- each does one plain thing to the picture (tools/node_runner.py ADJUST)
  const ADJ = (id, title, params, does) => ({ id, title, cat: "adjust", where: "adjust", status: "on", type: "adjust",
    takes: id === "combine" ? "F nonlinear + F nonlinear" : "F nonlinear", gives: "F nonlinear",
    params: params.map(([k, v]) => [k, v, "yours"]), overrides: [], facts: ["Works on the picture the stage before it left. After a Stretch that is a viewable 0-1 picture; on linear (unstretched) data most adjustments show little."],
    fixes: [], file: "tools/node_runner.py", does });
  const ADJUST_NODES = () => [
    ADJ("brightness", "Brightness", [["--amount", 0.05]], "Adds the amount to every pixel: lifts the whole picture (a negative amount lowers it)."),
    ADJ("contrast", "Contrast", [["--amount", 0.2]], "Spreads the tones away from the picture's middle grey; a negative amount flattens them."),
    ADJ("gamma", "Gamma", [["--gamma", 1.2]], "Brightens the shadows and midtones without moving black or white; below 1 darkens them."),
    ADJ("levels", "Levels", [["--black", 0.02], ["--white", 1.0]], "Black point and white point: below black becomes black, above white becomes white, the rest is spread between."),
    ADJ("curves", "S-curve", [["--strength", 0.3]], "An S-curve: deeper shadows and brighter highlights for more punch."),
    ADJ("hsv", "Hue / saturation / value", [["--hue", 0], ["--saturation", 1.2], ["--value", 1.0]], "Turns every colour round the colour wheel (hue, in degrees) and scales its saturation and brightness."),
    ADJ("color_balance", "Colour balance", [["--red", 1.0], ["--green", 1.0], ["--blue", 1.0]], "Multiplies each colour channel: warm or cool the picture, or fix a colour cast by hand."),
    ADJ("blur", "Blur", [["--radius", 2.0]], "Softens the picture (radius in pixels)."),
    ADJ("chroma_smooth", "Smooth colour noise", [["--radius", 3.0]], "Blurs only the colour, never the brightness: coloured blotches go, detail stays."),
    ADJ("combine", "Combine", [["--with", "stretch"], ["--mode", "normal"], ["--opacity", 50], ["--threshold", 0]],
        "Blends in the picture an earlier stage left (with): mode normal, screen, lighten, darken, add or multiply; opacity in %; threshold in % — only where that other picture is brighter than it (0 = everywhere)."),
  ];
  const COMBINE_MODES = ["normal", "screen", "lighten", "darken", "add", "multiply"];
  const CAT_ORDER = ["input", "category", "stack", "linear", "colour", "noise", "stretch", "tone", "split", "finish", "adjust", "output", "dev"];
  const CAT_LABEL = { input: "Find", category: "Route", stack: "Stack", linear: "Clean linear", colour: "Colour",
                      noise: "Noise", stretch: "Stretch", tone: "Tone", split: "Stars", finish: "Finish",
                      adjust: "Adjust", output: "Output",
                      dev: "Experimental",
                    };
  // owner 2026-11-29: "This category node is right after the ASTAP" -- the solve says what is in the
  // frame and how big, which is what the Category node routes on
  const SOLVE_NODE = () => ({
    id: "platesolve", title: "Plate solve ASTAP", cat: "input", where: "solve", status: "on", takes: "F linear subs", gives: "F linear subs",
    params: [], overrides: [], facts: ["Solves ONE raw sub (the pinned reference) in under a second: nothing has to be stacked or conditioned first.",
      "The colour calibration later reuses this solve; DBE never moves the stars."], fixes: [],
    file: "pipeline/astap_presolve.py", does: "Finds where the telescope pointed from one raw sub and names what is in the frame: the main target's type and how much of the frame it fills (catalogue size). The Category node after it routes on that, before any sub is assessed or stacked.",
  });
  // a pipeline of the old three-family shape becomes one graph: Subs -> Category -> a branch per family
  function toGraph(P) {
    if (P.graph) return P;
    const g = { kind: "graph", nodes: [], links: [], layout: {}, boxes: [] };
    let fams = BASES.filter((f) => P.families && P.families[f]);
    let subs = null, y = 40;
    const cat = CAT_NODE();
    g.nodes.push(cat);
    // "With the test pipeline everything is handled the same": same stages, same settings -> one chain
    const sig = (F) => JSON.stringify(F.nodes.filter((n) => n.id !== "subs").map((n) => [n.id, n.status, n.params]).sort());
    const shared = fams.length > 1 && fams.every((f) => sig(P.families[f]) === sig(P.families[fams[0]]));
    if (shared) fams = [fams[0]];
    fams.forEach((f) => {
      const F = P.families[f];
      const lay = F.layout || {};
      const at = (n) => lay[n.id] || { x: X0 + n.col * COL_W, y: Y0 + n.row * ROW_H };
      const ys = F.nodes.map((n) => at(n).y);
      const y0 = Math.min(...ys), y1 = Math.max(...ys);
      const ren = (id) => (shared ? id : `${id}@${f}`);
      for (const n of F.nodes) {
        if (n.id === "subs") { if (!subs) subs = JSON.parse(JSON.stringify(n)); continue; }
        const c = JSON.parse(JSON.stringify(n));
        c.id = ren(n.id); if (!shared) c.branch = f;
        g.nodes.push(c);
        const p = at(n);
        g.layout[c.id] = { x: p.x + 460, y: p.y - y0 + y, ...(p.w ? { w: p.w } : {}) };
      }
      for (const [a, b, l] of F.links || []) {
        if (a === "subs") {
          for (const k of (shared ? BASES : [f])) g.links.push(["category", ren(b), k]);
        } else if (b !== "subs") g.links.push([ren(a), ren(b), l || ""]);
      }
      for (const bx of F.boxes || []) {
        g.boxes.push({ ...bx, id: shared ? bx.id : `${bx.id}@${f}`, title: shared ? bx.title : `${f[0].toUpperCase() + f.slice(1)} · ${bx.title}`,
                       x: bx.x + 460, y: bx.y - y0 + y });
      }
      y += (y1 - y0) + 300;
    });
    subs = subs || { id: "subs", title: "Telescope subs", cat: "input", where: "deposit", status: "on", params: [], overrides: [], facts: [], fixes: [], file: "", does: "The night's light frames." };
    g.nodes.unshift(subs, SOLVE_NODE());
    g.links.unshift(["subs", "platesolve", ""], ["platesolve", "category", ""]);
    const ym = Math.max(40, (y - 300) / 2);
    // room for the solve: everything after the Category node moves right one column
    for (const n of g.nodes) if (g.layout[n.id]) g.layout[n.id].x += 230;
    for (const bx of g.boxes) bx.x += 230;
    g.layout.subs = { x: X0, y: ym };
    g.layout.platesolve = { x: X0 + 230, y: ym };
    g.layout.category = { x: X0 + 460, y: ym };
    const out = { ...P, version: 2, graph: g };
    delete out.families;
    return out;
  }
  // which category a target takes: its class, its catalogue type, its size against the telescope's frame
  function targetFacts() {
    const out = [];
    for (const [f, F] of Object.entries(REC.families)) {
      // member_ids is {name: target id}
      Object.entries(F.member_ids || {}).forEach(([name, tid]) => {
        let obj = null;
        try {
          const key = String(name).replace(/\s+/g, "").toUpperCase();
          obj = (CATALOG?.objects || []).find((o) => o.id.toUpperCase() === key || (o.aliases || []).some((a) => a.replace(/\s+/g, "").toUpperCase() === key));
        } catch (e) { obj = null; }
        let pct = null;
        try {
          const a = obj ? objMajorAxisArcsec(obj) : null;
          const d = currentDevice();
          if (a) pct = a / 60 / Math.min(d.fovW, d.fovH) * 100;
        } catch (e) { pct = null; }
        out.push({ id: tid, name, base: f, type: obj?.type || "", pct });
      });
    }
    return out;
  }
  function categoryOf(t, cats) {
    for (const c of cats) {
      if (c.base && c.base !== t.base) continue;
      const types = String(c.types || "").split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
      const ty = (t.type === "*" ? "star" : t.type).toLowerCase();
      if (types.length && !types.some((s) => ty.includes(s) || t.name.toLowerCase().includes(s))) continue;
      if (c.min_pct != null && c.min_pct !== "" && !(t.pct != null && t.pct >= Number(c.min_pct))) continue;
      if (c.max_pct != null && c.max_pct !== "" && !(t.pct != null && t.pct <= Number(c.max_pct))) continue;
      return c.key;
    }
    return null;
  }
  // the stages one target runs, in order: follow the links from Subs; at each Category node take the
  // first category it matches. Also returns the class the last category gave (the album's base flags).
  function resolveChain(G, t) {
    const seen = new Set(), chain = [];
    let cur = "subs", base = t.base;
    while (cur && !seen.has(cur)) {
      seen.add(cur);
      const n = G.nodes.find((x) => x.id === cur);
      if (!n) break;
      chain.push(n);
      if (n.type === "category") {
        const k = categoryOf(t, n.categories || []);
        const c = (n.categories || []).find((x) => x.key === k);
        if (c && c.base) base = c.base;
        cur = (G.links.find(([a, , l]) => a === cur && l === k) || [])[1];
      } else {
        cur = (G.links.find(([a]) => a === cur) || [])[1];
      }
    }
    return { chain, base };
  }
  function branchChain(G, key) {
    const seen = new Set(), chain = [];
    let cur = (G.links.find(([a, , l]) => a === "category" && l === key) || [])[1];
    while (cur && !seen.has(cur)) {
      seen.add(cur);
      const n = G.nodes.find((x) => x.id === cur);
      if (!n) break;
      chain.push(n);
      cur = (G.links.find(([a]) => a === cur) || [])[1];
    }
    return chain;
  }
  // owner 2026-11-29: "Type needs to be a dropdown" -- every object type the catalogue has, most
  // common first (parenthesised detail like a star's spectral class folded away)
  let _types = null;
  function catalogTypes() {
    if (_types) return _types;
    const count = new Map();
    const skip = /^(constellation|planet|dwarf planet|moon|sky field|unidentified|)$/i;
    for (const o of (typeof CATALOG === "object" && CATALOG ? CATALOG.objects || [] : [])) {
      let t = String(o.type || "").replace(/\s*\(.*\)$/, "").trim();
      if (t === "*") t = "Star";                     // OpenNGC's code for a star
      if (skip.test(t)) continue;
      count.set(t, (count.get(t) || 0) + 1);
    }
    _types = [...count.entries()].sort((a, b) => b[1] - a[1]).map(([t, n]) => ({ t, n }));
    return _types;
  }
  function typeSelect(cur) {
    const v = String(cur || "").trim().toLowerCase();
    const list = catalogTypes();
    const known = list.some((x) => x.t.toLowerCase() === v);
    return `<select class="pc-types"><option value="">any type</option>` +
      (v && !known ? `<option value="${esc(v)}" selected>${esc(cur)}</option>` : "") +
      list.map((x) => `<option value="${esc(x.t.toLowerCase())}" ${x.t.toLowerCase() === v ? "selected" : ""}>${esc(x.t)} (${x.n})</option>`).join("") +
      `</select>`;
  }
  // the category node's own panel: its categories, editable, with how many targets each takes now
  function categoryBlock(n) {
    const facts = targetFacts(), count = {};
    for (const t of facts) { const k = categoryOf(t, n.categories); if (k) count[k] = (count[k] || 0) + 1; }
    const none = facts.filter((t) => !categoryOf(t, n.categories)).length;
    return `<div class="pipe-sh">Categories — tried top to bottom, the first match wins</div>
      <table class="pipe-t pipe-edit pipe-cats"><tr><th>name</th><th>class</th><th>type</th><th>% of frame</th><th></th></tr>
      ${n.categories.map((c, i) => `<tr data-i="${i}">
        <td><input class="pc-label" value="${esc(c.label)}" /><div class="pc-n">${count[c.key] || 0} targets</div></td>
        <td><select class="pc-base">${BASES.map((b) => `<option ${c.base === b ? "selected" : ""}>${b}</option>`).join("")}</select></td>
        <td>${typeSelect(c.types)}</td>
        <td class="pc-size"><input class="pc-min" value="${c.min_pct ?? ""}" placeholder="min" /> – <input class="pc-max" value="${c.max_pct ?? ""}" placeholder="max" /></td>
        <td><button class="btn pc-up" title="Try earlier">↑</button><button class="btn pc-del" title="Remove">✕</button></td></tr>`).join("")}
      <tr><td colspan="5"><button class="btn pc-add">+ category</button>
        ${none ? `<span class="pipe-none">${none} target${none === 1 ? "" : "s"} match none — they keep the album's own pipeline</span>` : ""}</td></tr></table>
      <div class="pipe-does">% of frame = the object's size against the short side of your telescope's view (${esc(currentDevice().name)}). Each category gets its own output socket: drag from it to the first stage of its branch.</div>`;
  }
  function wireCategory(info, n) {
    if (LOCKED()) { lockPanel(info); return; }
    const G = famData();
    const rowOf = (el2) => n.categories[Number(el2.closest("tr").dataset.i)];
    const redo = () => { saveUser(PIPE); drawFamily(fam, true); select(n.id); };
    info.querySelectorAll(".pc-label").forEach((x) => x.addEventListener("change", () => { checkpoint(); rowOf(x).label = x.value.trim() || "Category"; redo(); }));
    info.querySelectorAll(".pc-base").forEach((x) => x.addEventListener("change", () => { checkpoint(); rowOf(x).base = x.value; redo(); }));
    info.querySelectorAll(".pc-types").forEach((x) => x.addEventListener("change", () => { checkpoint(); rowOf(x).types = x.value.trim(); redo(); }));
    info.querySelectorAll(".pc-min, .pc-max").forEach((x) => x.addEventListener("change", () => {
      checkpoint();
      const v = x.value.trim() === "" ? null : Number(x.value);
      rowOf(x)[x.classList.contains("pc-min") ? "min_pct" : "max_pct"] = Number.isFinite(v) ? v : null;
      redo();
    }));
    info.querySelectorAll(".pc-up").forEach((x) => x.addEventListener("click", () => {
      const i = Number(x.closest("tr").dataset.i);
      if (i < 1) return;
      checkpoint(); [n.categories[i - 1], n.categories[i]] = [n.categories[i], n.categories[i - 1]]; redo();
    }));
    info.querySelectorAll(".pc-del").forEach((x) => x.addEventListener("click", () => {
      const c = rowOf(x);
      checkpoint();
      n.categories = n.categories.filter((y) => y !== c);
      G.links = G.links.filter(([a, , l]) => !(a === n.id && l === c.key));
      redo();
    }));
    info.querySelector(".pc-add")?.addEventListener("click", () => {
      checkpoint();
      let k = "custom", j = 2;
      while (n.categories.some((c) => c.key === k)) k = `custom${j++}`;
      n.categories.unshift({ key: k, label: "New category", base: "nebula", types: "planetary nebula", min_pct: null, max_pct: null });
      // it starts on the same branch as the categories already there ("handled the same") until rewired
      const first = G.links.find(([a, , l]) => a === n.id && l);
      if (first) G.links.push([n.id, first[1], k]);
      redo();
    });
  }
  // the starting point for + New pipeline: the one marked ⭐, else Subs -> Category -> a short chain
  function starterGraph() {
    const tpl = Object.values(USER).find((p) => p.template);
    if (tpl) return JSON.parse(JSON.stringify(toGraph(tpl).graph));
    const protos = new Map();
    for (const F of Object.values(REC.families)) for (const n of (F.plan || F).nodes.concat(F.nodes)) if (!protos.has(n.id)) protos.set(n.id, n);
    const g = { kind: "graph", nodes: [], links: [["subs", "platesolve", ""], ["platesolve", "category", ""]], layout: {}, boxes: [] };
    g.nodes.push(JSON.parse(JSON.stringify(protos.get("subs"))), SOLVE_NODE(), CAT_NODE());
    g.layout.subs = { x: X0, y: 80 }; g.layout.platesolve = { x: X0 + 230, y: 80 }; g.layout.category = { x: X0 + 460, y: 60 };
    let prev = null, x = X0 + 720;
    for (const id of ["stack", "bgext", "denoise", "ship"]) {
      const p = protos.get(id);
      if (!p) continue;
      const c = JSON.parse(JSON.stringify(p));
      c.status = "on";
      g.nodes.push(c);
      g.layout[c.id] = { x, y: 80 };
      if (prev) g.links.push([prev, c.id, ""]);
      else for (const b of BASES) g.links.push(["category", c.id, b]);     // every category: the same chain
      prev = c.id; x += 230;
    }
    return g;
  }

  // ════════════════════════════════════════════════════════════════════════════
  // The editor for the user's own pipelines (owner 2026-11-29: "a full blown editor with all the
  // controls, resizing the nodes, drawing backdrop boxes, getting a brief rundown on the nodes on the
  // left, allowing them to test on a test collection of fit files to get a preview image, drag to
  // select, undo, redo, all the good stuff"). The album's own pipeline stays read-only.
  //   layout  F.layout = {id: {x, y, w}}   (travels with the pipeline, not this browser)
  //   boxes   F.boxes  = [{id, title, x, y, w, h}]
  // ════════════════════════════════════════════════════════════════════════════
  // owner 2026-11-29: a node's picture is EXACTLY its output; "a little slide switch on each image to turn
  // on a stretched version for ones that are hard to see" (linear stages, and a final that was never stretched)
  const viewOn = new Set();                 // "<pipeline>|<node>" whose switch is on
  function testPicture(holder, nid, exact, view, at, title, cls) {
    const key = `${PIPE}|${nid}`;
    const wrap = document.createElement("div");
    const stale = custom() && USER[PIPE].lastTest && USER[PIPE].lastTest.stale;
    wrap.className = "pipe-pic " + (cls || "") + (stale ? " stale" : "");
    if (stale) wrap.title = "The pipeline changed since this test: ▶ Test again to bring the pictures up to date";
    wrap.dataset.key = key;
    const im = document.createElement("img");
    im.className = "pipe-img pipe-test-img " + (cls || "");
    im.alt = title; im.title = title;
    const show = () => { im.src = `${viewOn.has(key) && view ? view : exact}?v=${encodeURIComponent(at || "")}`; };
    wrap.appendChild(im);
    if (view) {
      const tog = document.createElement("label");
      tog.className = "pipe-view-tog";
      tog.title = "The exact output is linear (near black). Switch on to see it stretched for viewing.";
      tog.innerHTML = `<input type="checkbox" ${viewOn.has(key) ? "checked" : ""}/><span class="pipe-tog-track"><i></i></span><b>stretch</b>`;
      tog.addEventListener("pointerdown", (e) => e.stopPropagation());
      const input = tog.querySelector("input");
      input.addEventListener("change", () => {
        if (input.checked) viewOn.add(key); else viewOn.delete(key);
        // every copy of this picture (the node and the side panel) follows, without firing events again
        win.querySelectorAll(`.pipe-pic[data-key="${CSS.escape(key)}"]`).forEach((w) => { if (w._input) w._input.checked = input.checked; if (w._show) w._show(); });
      });
      wrap._input = input;
      wrap.appendChild(tog);
    }
    wrap._show = show;
    show();
    holder.appendChild(wrap);
    return wrap;
  }
  const selSet = new Set();
  let selBox = null, ed = null, spaceDown = false, clip = null, selLink = null;
  const hist = { undo: [], redo: [] };
  let wireOK = false;                       // the last pipe drop connected (a moved pipe goes back when it did not)
  const famKey = () => PIPE + "|" + fam;
  const snap = () => JSON.stringify({ k: famKey(), F: famData(), pos });
  function checkpoint() {
    const lt0 = custom() && USER[PIPE].lastTest;
    if (lt0 && !lt0.stale) {                     // pictures dim: changed since this test (no redraw: a drag may be under way)
      lt0.stale = true;
      win.querySelectorAll(".pipe-pic").forEach((w) => { w.classList.add("stale"); w.title = "The pipeline changed since this test: ▶ Test again to bring the pictures up to date"; });
    }
    hist.undo.push(snap());
    if (hist.undo.length > 100) hist.undo.shift();
    hist.redo.length = 0;
    toolbarState();
  }
  function restore(s) {
    const o = JSON.parse(s);
    if (o.k !== famKey()) return false;
    USER[PIPE].families[fam] = o.F;
    selSet.clear(); selBox = null;
    saveUser(PIPE);
    drawFamily(fam, true);
    return true;
  }
  function undo() { const s = hist.undo.pop(); if (!s) return; hist.redo.push(snap()); restore(s); toolbarState(); }
  function redo() { const s = hist.redo.pop(); if (!s) return; hist.undo.push(snap()); restore(s); toolbarState(); }
  function toolbarState() {
    const t = win && win.querySelector(".pipe-edtools");
    if (!t) return;
    t.hidden = !custom();
    t.querySelector("[data-ed=undo]").disabled = !hist.undo.length;
    t.querySelector("[data-ed=redo]").disabled = !hist.redo.length;
    t.querySelector("[data-ed=del]").disabled = !selSet.size && !selBox;
  }
  // the layout is kept IN the pipeline: positions and widths go with it to another computer
  function commitLayout() {
    const F = famData();
    F.layout = F.layout || {};
    for (const id of Object.keys(pos)) F.layout[id] = { ...(F.layout[id] || {}), x: Math.round(pos[id].x), y: Math.round(pos[id].y) };
    relink(F);
    saveUser(PIPE);
  }
  function showSel() {
    Object.values(el).forEach((d) => d.classList.toggle("multi", selSet.has(d.dataset.id)));
    win.querySelectorAll(".pipe-box").forEach((b) => b.classList.toggle("sel", b.dataset.box === selBox));
    toolbarState();
  }
  // copied frames become boxes the first time a user pipeline is drawn
  function ensureBoxes(F) {
    if (F.boxes) return;
    F.boxes = [];
    for (const [title, c0, r0, c1, r1] of F.frames || []) {
      const inside = F.nodes.filter((n) => n.col >= c0 && n.col <= c1 && n.row >= r0 && n.row <= r1 && el[n.id]);
      if (!inside.length) continue;
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (const n of inside) {
        x0 = Math.min(x0, pos[n.id].x); y0 = Math.min(y0, pos[n.id].y);
        x1 = Math.max(x1, pos[n.id].x + el[n.id].offsetWidth); y1 = Math.max(y1, pos[n.id].y + el[n.id].offsetHeight);
      }
      F.boxes.push({ id: "b" + F.boxes.length, title, x: x0 - 20, y: y0 - 36, w: x1 - x0 + 40, h: y1 - y0 + 56 });
    }
    F.frames = [];
  }
  function drawBoxes() {
    const world = win.querySelector(".pipe-world"), svg = world.querySelector(".pipe-links");
    world.querySelectorAll(".pipe-frame, .pipe-box").forEach((n) => n.remove());
    const F = famData();
    ensureBoxes(F);
    for (const b of F.boxes) {
      const d = document.createElement("div");
      d.className = "pipe-box" + (selBox === b.id ? " sel" : "");
      d.dataset.box = b.id;
      d.style.transform = `translate(${b.x}px, ${b.y}px)`;
      d.style.width = b.w + "px"; d.style.height = b.h + "px";
      d.innerHTML = `<div class="pipe-box-h" title="Drag to move the box and what is in it; double-click to rename">${esc(b.title || "Box")}</div><span class="pipe-box-rs" title="Resize"></span>`;
      world.insertBefore(d, svg);
    }
  }
  function nodesIn(b) {
    return Object.keys(pos).filter((id) => {
      const cx = pos[id].x + el[id].offsetWidth / 2, cy = pos[id].y + 20;
      return cx > b.x && cx < b.x + b.w && cy > b.y && cy < b.y + b.h;
    });
  }
  function worldAt(e) {
    const r = win.querySelector(".pipe-canvas").getBoundingClientRect();
    return { x: (e.clientX - r.left - view.x) / view.k, y: (e.clientY - r.top - view.y) / view.k };
  }
  // ── pointer: select, multi-drag, marquee, resize, boxes, pan ────────────────
  // a pipe's end lifted off its node: it follows the pointer and is dropped like a new pipe (edUp puts it back when
  // the drop is refused or lands on nothing)
  function pickUp(li, end) {
    const G = famData(), L0 = G.links[li];
    checkpoint();
    const saved = G.links.map((x) => x.map((v) => (v && typeof v === "object" ? { ...v } : v)));
    G.links.splice(li, 1);
    selLink = null; selSet.clear(); selBox = null; drawLinks(); showSel();
    ed.mode = "wire"; ed.re = { L: [...L0], end, saved, li };
    ed.from = L0[0];
    ed.key = SPLIT_ID(L0[0]) || TAP_ID(L0[0]) || baseOf(L0[0]) === "category" ? (L0[2] || "") : "";
    ed.side = end === "to" ? (L0[3] || {}).fs : undefined;
    ed.wire = document.createElementNS("http://www.w3.org/2000/svg", "path");
    ed.wire.setAttribute("class", "pipe-link pipe-wire");
    win.querySelector(".pipe-links").appendChild(ed.wire);
  }
  // the pipe whose ARROW end sits on this dot (owner 12-12: one pipe per input, so there is at most one)
  function pipeOnDot(dot, nodeId) {
    const r = dot.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    for (const p of win.querySelectorAll("path.pipe-link-hit")) {
      const L = famData().links[Number(p.dataset.li)];
      if (!L || L[1] !== nodeId) continue;
      try {
        const q = p.getPointAtLength(p.getTotalLength()), m = p.getScreenCTM();
        const pt = new DOMPoint(q.x, q.y).matrixTransform(m);
        if (Math.hypot(pt.x - cx, pt.y - cy) <= Math.max(10, r.width)) return Number(p.dataset.li);
      } catch (err) { /* not drawn */ }
    }
    return null;
  }
  function edDown(e, cv) {
    if (LOCKED()) {                                         // a system / locked pipeline: view only -- but it can be looked round
      // owner 2026-12-13: "for locked pipelines I should still be able to pan and look around": any drag pans, a click on
      // a node shows it (its panel), nothing is ever moved, wired or saved
      const nd = e.target.closest(".pipe-node");
      ed = { sx: e.clientX, sy: e.clientY, w0: worldAt(e), moved: false, mode: "pan", ox: view.x, oy: view.y, look: true, id: nd ? nd.dataset.id : null };
      cv.classList.add("panning"); return;
    }
    if (ed && ed.sticky) {                                  // routing a pipe (owner 2026-12-13): every press is a step
      if (e.button === 1 || e.button === 2 || spaceDown) { ed.pan = { sx: e.clientX, sy: e.clientY, ox: view.x, oy: view.y }; return; }
      const nd = document.elementsFromPoint(e.clientX, e.clientY).map((x) => x.closest && x.closest(".pipe-node")).find(Boolean);
      if (nd && nd.dataset.id !== ed.from) { edUp0(e, cv); return; }    // a node: connect, by the drop's own rules
      if (nd) return;                                                   // its own node: nothing
      const w0 = worldAt(e), W = [toGrid(w0.x), toGrid(w0.y)], last = ed.pts[ed.pts.length - 1];
      if (!last || last[0] !== W[0] || last[1] !== W[1]) ed.pts.push(W);   // the canvas: a bend, on the grid
      stickyDraw(w0); return;
    }
    const w = worldAt(e);
    const pan = e.button === 1 || e.button === 2 || spaceDown;
    const node = e.target.closest(".pipe-node"), boxEl = e.target.closest(".pipe-box");
    ed = { sx: e.clientX, sy: e.clientY, w0: w, moved: false };
    if (pan) { ed.mode = "pan"; ed.ox = view.x; ed.oy = view.y; cv.classList.add("panning"); return; }
    // owner 2026-12-04: "Inputs and outputs should not be side specific, it is the arrow direction ... just a graph of
    // parents and children": any of a node's points starts a wire FROM it; the node you drop on is its child
    const sideOf = (t) => ["top", "bottom", "in", "out"].find((c) => t.classList.contains(c));
    if (e.target.classList.contains("pipe-sock") && node && !e.shiftKey && !e.target.classList.contains("cat-out")) {
      // owner 12-12 "move and retach node pipes" + "one pipe per node input side": the dot that already has a pipe
      // arriving hands you that pipe's arrow end; Shift+press starts a new pipe from the node as before
      const li = pipeOnDot(e.target, node.dataset.id);
      if (li !== null) { pickUp(li, "to"); return; }
    }
    if (e.target.classList.contains("pipe-sock") && node) {
      const sd = sideOf(e.target);
      ed.mode = "wire"; ed.from = node.dataset.id; ed.key = e.target.dataset.key || "";
      ed.side = sd === "in" ? "left" : sd === "out" ? "right" : sd;
      const svg = win.querySelector(".pipe-links");
      ed.wire = document.createElementNS("http://www.w3.org/2000/svg", "path");
      const lk = SPLIT_ID(ed.from) ? splitKey(ed.key) : (laneMap(famData())[ed.from] || null);
      ed.wire.setAttribute("class", "pipe-link pipe-wire" + (lk ? " lane-" + lk : ""));
      svg.appendChild(ed.wire);
      return;
    }
    if (e.target.matches && e.target.matches("path.lane-fill")) {
      laneEdit = e.target.dataset.lane; selLink = null; selSet.clear(); selBox = null;
      ed.mode = "lane"; showSel(); drawLinks(); laneInfo(); return;
    }
    if (e.target.matches && e.target.matches("circle.pipe-bend")) {   // owner 12-13: a bend is dragged on the grid
      if (dblPress("b" + e.target.dataset.li + ":" + e.target.dataset.bi, e)) {           // double-press: gone
        removeBend(Number(e.target.dataset.li), Number(e.target.dataset.bi)); ed = null; return;
      }
      selLink = Number(e.target.dataset.li); selSet.clear(); selBox = null;
      ed.mode = "bend"; ed.li = selLink; ed.bi = Number(e.target.dataset.bi); drawLinks(); showSel(); return;
    }
    // owner 2026-12-12 "Allow me to move and retach node pipes in ASIP 3 because I want to rearrange all the nodes": grab
    // a pipe by either END and drop that end on another node -- the arrow end picks a new child, the tail a new parent.
    // The pipe leaves on pick-up and comes back untouched if the drop is refused (the same rules as a new pipe).
    if (e.target.matches && e.target.matches("path.pipe-link.user, path.pipe-link-hit")) {
      const li = Number(e.target.dataset.li), G = famData(), L0 = G.links[li];
      if (dblPress("p" + li, e)) { addBend(li, w); ed = null; return; }   // owner 12-13: double-press = a bend here
      let end = null;
      try {
        const len = e.target.getTotalLength(), a0 = e.target.getPointAtLength(0), a1 = e.target.getPointAtLength(len);
        const R = Math.max(22, 24 / view.k), d = (q) => Math.hypot(q.x - w.x, q.y - w.y);
        end = d(a1) <= R ? "to" : d(a0) <= R ? "from" : null;
      } catch (err) { end = null; }
      if (L0 && end) { pickUp(li, end); return; }
      selLink = Number(e.target.dataset.li); selSet.clear(); selBox = null;
      ed.mode = "link"; ed.li = selLink; ed.rt = e.target.dataset.rt; drawLinks(); showSel(); return;
    }
    if (selLink !== null) { selLink = null; drawLinks(); }
    if (e.target.classList.contains("pipe-rs") && node) {
      ed.mode = "resize"; ed.id = node.dataset.id; ed.ow = node.offsetWidth; return;
    }
    if (node && laneEdit) { ed.mode = "lanepick"; ed.id = node.dataset.id; return; }
    if (node) {
      const id = node.dataset.id;
      if (e.shiftKey || e.ctrlKey || e.metaKey) { selSet.has(id) ? selSet.delete(id) : selSet.add(id); }
      else if (!selSet.has(id)) { selSet.clear(); selSet.add(id); }
      selBox = null;
      ed.mode = "move"; ed.id = id;
      ed.orig = Object.fromEntries([...selSet].map((k) => [k, { ...pos[k] }]));
      showSel(); return;
    }
    if (boxEl) {
      const F = famData(), b = F.boxes.find((x) => x.id === boxEl.dataset.box);
      selBox = b.id; selSet.clear();
      if (e.target.classList.contains("pipe-box-rs")) { ed.mode = "boxrs"; ed.box = b; ed.ob = { ...b }; }
      else if (e.target.classList.contains("pipe-box-h")) {
        ed.mode = "boxmove"; ed.box = b; ed.ob = { ...b };
        ed.orig = Object.fromEntries(nodesIn(b).map((k) => [k, { ...pos[k] }]));
      } else { ed.mode = "marquee"; }
      showSel();
      if (ed.mode !== "marquee") return;
    }
    // empty canvas: drag to select (Shift adds to the selection)
    ed.mode = "marquee";
    if (!e.shiftKey) { selSet.clear(); selBox = null; showSel(); }
    ed.keep = new Set(selSet);
    const m = document.createElement("div");
    m.className = "pipe-marquee";
    win.querySelector(".pipe-world").appendChild(m);
    ed.m = m;
  }
  function edMove(e) {
    if (!ed) return;
    if (ed.sticky) {
      if (ed.pan) { view.x = ed.pan.ox + (e.clientX - ed.pan.sx); view.y = ed.pan.oy + (e.clientY - ed.pan.sy); applyView(); }
      stickyDraw(worldAt(e)); return;
    }
    const dx = (e.clientX - ed.sx) / view.k, dy = (e.clientY - ed.sy) / view.k;
    if (!ed.moved && Math.abs(e.clientX - ed.sx) + Math.abs(e.clientY - ed.sy) > 3) {
      ed.moved = true;
      if (["move", "resize", "boxmove", "boxrs", "link", "bend"].includes(ed.mode)) checkpoint();   // a slid wire can be undone too
    }
    if (!ed.moved) return;
    if (ed.mode === "pan") { view.x = ed.ox + (e.clientX - ed.sx); view.y = ed.oy + (e.clientY - ed.sy); applyView(); return; }
    if (ed.mode === "bend") {                                // drag a bend (owner 2026-12-13), on the grid
      const L = famData().links[ed.li], w = worldAt(e);
      if (L && L[3] && L[3].pts && L[3].pts[ed.bi]) { L[3].pts[ed.bi] = [toGrid(w.x), toGrid(w.y)]; ed.slid = true; drawLinks(); }
      return;
    }
    if (ed.mode === "link" && ed.rt) {                       // slide the wire's middle run (owner 2026-12-04)
      const L = famData().links[ed.li], w = worldAt(e);
      if (L) {
        const m = { ...(L[3] || {}) };
        if (ed.rt === "h") { m.mx = toGrid(w.x); delete m.my; } else { m.my = toGrid(w.y); delete m.mx; }
        L[3] = m; ed.slid = true; drawLinks();
      }
      return;
    }
    if (ed.mode === "wire" && ed.re && ed.re.end === "from") {
      const q = worldAt(e), b = ed.re.L[1];
      const p1 = el[b] && el[b].querySelector(".in-row") ? sock(b, "in", inKey(ed.re.L[2], b)) : sideAt(b, "left");
      ed.wire.setAttribute("d", `M${q.x},${q.y} L${p1.x},${p1.y}`);
      return;
    }
    if (ed.mode === "wire") {
      const q = worldAt(e);
      const p0 = ed.key ? sock(ed.from, "out", ed.key) : sideAt(ed.from, ed.side || "right");
      ed.wire.setAttribute("d", `M${p0.x},${p0.y} L${q.x},${q.y}`);
      return;
    }
    if (ed.mode === "move" || ed.mode === "boxmove") {
      for (const [k, o] of Object.entries(ed.orig)) { pos[k] = { x: toGrid(o.x + dx), y: toGrid(o.y + dy) }; place(k); }
      if (ed.mode === "boxmove") {
        ed.box.x = ed.ob.x + dx; ed.box.y = ed.ob.y + dy;
        const d = win.querySelector(`.pipe-box[data-box="${ed.box.id}"]`);
        if (d) d.style.transform = `translate(${ed.box.x}px, ${ed.box.y}px)`;
      }
      drawLinks(); return;
    }
    if (ed.mode === "resize") {
      const wpx = Math.max(150, Math.min(700, ed.ow + dx));
      el[ed.id].style.width = wpx + "px";
      const F = famData(); F.layout = F.layout || {};
      F.layout[ed.id] = { ...(F.layout[ed.id] || pos[ed.id]), w: Math.round(wpx) };
      drawLinks(); return;
    }
    if (ed.mode === "boxrs") {
      ed.box.w = Math.max(120, ed.ob.w + dx); ed.box.h = Math.max(60, ed.ob.h + dy);
      const d = win.querySelector(`.pipe-box[data-box="${ed.box.id}"]`);
      if (d) { d.style.width = ed.box.w + "px"; d.style.height = ed.box.h + "px"; }
      return;
    }
    if (ed.mode === "marquee") {
      const w = worldAt(e);
      const x0 = Math.min(ed.w0.x, w.x), y0 = Math.min(ed.w0.y, w.y), x1 = Math.max(ed.w0.x, w.x), y1 = Math.max(ed.w0.y, w.y);
      Object.assign(ed.m.style, { transform: `translate(${x0}px, ${y0}px)`, width: `${x1 - x0}px`, height: `${y1 - y0}px` });
      selSet.clear(); ed.keep.forEach((k) => selSet.add(k));
      for (const id of Object.keys(pos)) {
        const nx0 = pos[id].x, ny0 = pos[id].y, nx1 = nx0 + el[id].offsetWidth, ny1 = ny0 + el[id].offsetHeight;
        if (nx1 > x0 && nx0 < x1 && ny1 > y0 && ny0 < y1) selSet.add(id);
      }
      showSel();
    }
  }
  function edUp(e, cv) {
    if (ed && ed.sticky) { ed.pan = null; return; }
    if (ed && ed.mode === "wire" && !ed.re && !ed.moved) {
      // owner 2026-12-13: "I click the output of a node and a pipe sticks to my mouse cursor ... as I click on the canvas it
      // adds anchor points, the line continues to follow my mouse orthogonally until I click an input node." A drag
      // from an output still drops where it is let go.
      ed.sticky = true; ed.pts = [];
      ed.dots = document.createElementNS("http://www.w3.org/2000/svg", "g");
      ed.dots.setAttribute("class", "pipe-wire-dots");
      win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">Routing a pipe</div><div class="pipe-does">Click the ` +
        `canvas to add a bend (it snaps to the grid); click a node's input to connect. Backspace takes the last bend off, ` +
        `Esc cancels.</div>`;
      stickyDraw(worldAt(e)); return;
    }
    const re = ed && ed.mode === "wire" && ed.re;
    wireOK = false;
    if (re && !ed.moved) {                                 // a click on a pipe's end, not a drag: select it, change nothing
      ed.wire.remove(); famData().links = re.saved; hist.undo.pop(); toolbarState();
      selLink = re.li; ed = null; drawLinks(); showSel(); return;
    }
    edUp0(e, cv);
    if (re) {
      const G = famData();
      if (!wireOK) { G.links = re.saved; drawLinks(); }   // refused, dropped on nothing, or onto itself: put it back
    }
  }
  function edUp0(e, cv) {
    if (!ed) return;
    if (ed.look) { cv.classList.remove("panning"); if (!ed.moved) select(ed.id); ed = null; return; }   // locked: look only
    if (ed.mode === "link" && ed.slid) { saveUser(PIPE); ed = null; return; }
    if (ed.mode === "bend") { if (ed.slid) saveUser(PIPE); ed = null; return; }
    cv.classList.remove("panning");
    if (ed.mode === "wire") {
      ed.wire.remove();
      if (ed.dots) ed.dots.remove();
      // owner 12-12 "I still can't attach node pipes": the pipes' wide grab strokes (and the coloured sections) lie
      // OVER the nodes, so a drop on an input row where another pipe arrives hit that pipe and connected nothing.
      // The drop goes to the node under the pointer, whatever is drawn on top of it.
      const under = document.elementsFromPoint(e.clientX, e.clientY);
      let hit = under.find((x) => x.closest && x.closest(".pipe-node")) || under[0] || null;
      let to = hit && hit.closest && hit.closest(".pipe-node");
      if (ed.re && ed.re.end === "from") {                 // the tail moved: the node dropped on is the new parent
        const child = ed.re.L[1], par = to && to.dataset.id;
        if (!par || par === child || !el[child]) to = null;
        else {
          ed.key = hit.classList && hit.classList.contains("cat-out") ? (hit.dataset.key || "") : "";
          const sd0 = hit.classList && hit.classList.contains("pipe-sock") && !hit.classList.contains("cat-out")
            ? ["top", "bottom", "in", "out"].find((c) => hit.classList.contains(c)) : null;
          ed.from = par; ed.side = sd0 === "in" ? "left" : sd0 === "out" ? "right" : sd0 || undefined;
          const row = el[child].querySelector(`.in-row[data-key="${CSS.escape(inKey(ed.re.L[2], child))}"]`);
          to = el[child]; hit = row || el[child];
        }
      }
      const G = famData();
      if (to && to.dataset.id !== ed.from && to.dataset.id !== "subs") {   // the subs are never a child
        if (!ed.re) checkpoint();                         // a moved pipe's undo point was taken when it was picked up
        // one way OUT per socket; a stage may be reached from several (categories handled the same)
        if (ed.key) G.links = G.links.filter(([a, b, l]) => !(a === ed.from && (l || "") === ed.key));   // one per keyed output
        const L = [ed.from, to.dataset.id, ed.key || ""];
        let replaced = [], rowPicked = false;
        const tsk = hit.classList && hit.classList.contains("pipe-sock") && !hit.classList.contains("cat-in")
          ? ["top", "bottom", "in", "out"].find((c) => hit.classList.contains(c)) : null;
        const ends = {};
        if (ed.side && !ed.key) ends.fs = ed.side;
        if (tsk) ends.ts = tsk === "in" ? "left" : tsk === "out" ? "right" : tsk;
        if (Object.keys(ends).length) L[3] = ends;
        if (ed.pts && ed.pts.length) L[3] = { ...(L[3] || {}), pts: ed.pts.map((q) => q.slice()) };   // routed (owner 12-13)
        {                                           // owner 12-04: "only connect dust to dust and star to star"
          const LANE = laneMap(G), from = SPLIT_ID(L[0]) ? splitKey(L[2]) || null : LANE[L[0]] || null;
          const row0 = hit.closest && hit.closest(".in-row");
          // the lane of the input row when the row is a lane row (Screen stars back's Star / Dust inputs), else the
          // child's own lane; only lanes of the SAME split are kept apart (Star vs Dust, IRCUT vs LP) -- a filter-lane
          // stage may feed a Dust-layer one (12-12 test: a Star pipe dropped on Tone solve's row was let through)
          const into = row0 && LANE_KEYS.has(row0.dataset.key) ? row0.dataset.key : (LANE[L[1]] || null);
          const fam = (k) => (k === "stars" || k === "dust" ? "starnet" : k === "IRCUT" || k === "LP" ? "filter" : k);
          if (from && into && from !== into && fam(from) === fam(into)) {
            const nm = (k) => ({ stars: "Star layer", dust: "Dust layer", IRCUT: "IRCUT lane", LP: "LP lane" })[k] || k;
            win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">Not connected</div><div class="pipe-does">The ${nm(from)} only connects to the ${nm(from)}.</div>`;
            ed = null; drawLinks(); return;
          }
          if (from && to.querySelector(".in-row") && !row0) L[2] = from;   // Screen stars back: the input of its own layer
        }
        // Owner 2026-12-10: a LINEAR pipe into a nonlinear socket without a declared conversion is an error.
        // The only declared conversion is Tone solve's `linear` input.  A from Dual-band bias is the case.
        if (TAP_ID(L[0]) && tapKey(L[2]) === "A") {
          const row0 = hit.closest && hit.closest(".in-row");
          if (!(row0 && row0.dataset.key === "linear")) {
            win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">Not connected</div><div class="pipe-does">` +
              `A is LINEAR. It can only enter a nonlinear socket that declares the conversion: Tone solve's ` +
              `<b>Linear · converted</b> input. Use the HC or OC tap for a linear channel into a conditioner.</div>`;
            ed = null; drawLinks(); return;
          }
        }
        if (to.querySelector(".in-row")) {
          const row = hit.closest && hit.closest(".in-row");
          const rows = inRows({ id: L[1] }).map((r) => r.key);   // takes a node (it read .id of a bare string: null.map threw on every drop into a two-input node)
          // owner 12-12 "I need to rearrange them because they keep hiding under nodes": the wire being dragged again
          // is not "taken" -- the dup branch below moves it to the points used this time
          const taken = new Set(G.links.filter(([a, b]) => b === L[1] && a !== L[0]).map(([, , l]) => inKey(l, L[1])));
          rowPicked = !!row;
          const pick = row ? row.dataset.key : rows.includes(L[2]) && !taken.has(L[2]) ? L[2]
            : (rows.find((k) => !taken.has(k)) || rows[0]);
          // owner 2026-12-13: the label names BOTH ends. A Dust layer pipe into Tone's starless (Main) row keeps "dust",
          // which inKey already maps to Main; writing the row's own key ("main") is what drew it as the Star layer
          if (!(L[2] && inKey(L[2], L[1]) === pick)) L[2] = pick;
          const slot = inKey(L[2], L[1]);
          if (taken.has(slot)) {                    // owner 12-12 "allow me to move and retach": the new pipe replaces it
            const gone = G.links.filter(([a, b, l]) => b === L[1] && a !== L[0] && inKey(l, L[1]) === slot);
            G.links = G.links.filter((x) => !gone.includes(x));
            replaced = gone.map(([a]) => a);
          }
        }
        if (!COMBINER(L[1]) && !inRows({ id: L[1] }) && G.links.some(([a, b]) => b === L[1] && a !== L[0])) {   // one input unless a combiner
          // owner 12-12 "allow me to move and retach node pipes": the new pipe REPLACES the node's input (still one input)
          const gone = G.links.filter(([a, b]) => b === L[1] && a !== L[0]);
          G.links = G.links.filter((x) => !gone.includes(x));
          replaced = [...replaced, ...gone.map(([a]) => a)];
        }
        // one wire per parent and child (owner 12-04: a second StarNet -> Dual-band wire crept in from another point)
        const dup = G.links.find(([a, b]) => a === L[0] && b === L[1]);
        if (dup) {                                  // dragged again: the wire moves to the points used this time
          if (L[2] && (!dup[2] || rowPicked)) dup[2] = L[2];   // dropped on a named input row: it moves to that row
          const mm = { ...(dup[3] || {}) }; delete mm.pts; delete mm.fs; delete mm.ts; delete mm.mx; delete mm.my;
          dup[3] = { ...mm, ...(L[3] || {}) };
          wireOK = true; saveUser(PIPE); drawLinks(); ed = null; return;
        }
        G.links.push(L); wireOK = true;
        if (PIPE === BUILTIN) USER[BUILTIN].added = [...(USER[BUILTIN].added || []), L];
        saveUser(PIPE); drawLinks();
        if (replaced.length) {
          const t = (i) => esc((G.nodes.find((n) => n.id === i) || {}).title || i);
          win.querySelector(".pipe-info").innerHTML = `<div class="pipe-ih">Connected</div><div class="pipe-does"><b>${t(L[1])}</b> ` +
            `now takes its input from <b>${t(L[0])}</b>. The pipe from ${replaced.map(t).join(", ")} was removed (Ctrl+Z puts it back).</div>`;
        }
      }
      ed = null; return;
    }
    if (ed.mode === "link" || ed.mode === "lane") { ed = null; return; }
    if (ed.mode === "lanepick") { if (!ed.moved) laneToggle(ed.id, laneEdit, e.shiftKey); ed = null; return; }
    if (ed.m) ed.m.remove();
    if (ed.moved && ["move", "resize", "boxmove", "boxrs"].includes(ed.mode)) { commitLayout(); drawLinks(); }
    if (!ed.moved && ed.mode === "move") {
      if (!(e.shiftKey || e.ctrlKey || e.metaKey)) { selSet.clear(); selSet.add(ed.id); showSel(); }
      select(ed.id);
    }
    if (!ed.moved && ed.mode === "marquee") { if (laneEdit) { laneEdit = null; drawLinks(); } select(null); }
    ed = null;
  }
  // ── commands ────────────────────────────────────────────────────────────────
  function delSelected() {
    const F = famData();
    if (selLink !== null && isGraph(F)) {
      checkpoint();
      if (PIPE === BUILTIN && F.links[selLink]) USER[BUILTIN].removed = [...(USER[BUILTIN].removed || []), F.links[selLink].join("|")];
      F.links.splice(selLink, 1); selLink = null; saveUser(PIPE); drawLinks(); return;
    }
    if (!selSet.size && !selBox) return;
    checkpoint();
    if (selBox) F.boxes = F.boxes.filter((b) => b.id !== selBox);
    if (selSet.size) {
      selSet.delete("subs");
      if (isGraph(F)) {
        // a stage taken out of a chain joins its neighbours, so the branch keeps running
        for (const id of selSet) {
          const ins = F.links.filter(([, b]) => b === id), outs = F.links.filter(([a]) => a === id);
          F.links = F.links.filter(([a, b]) => a !== id && b !== id);
          if (outs.length === 1 && !selSet.has(outs[0][1])) {
            for (const [a, , l] of ins) if (!selSet.has(a)) F.links.push([a, outs[0][1], l || ""]);
          }
        }
      }
      if (PIPE === BUILTIN) USER[BUILTIN].removedNodes = [...(USER[BUILTIN].removedNodes || []), ...selSet];
      F.nodes = F.nodes.filter((n) => !selSet.has(n.id));
      for (const id of selSet) { if (F.layout) delete F.layout[id]; }
    }
    selSet.clear(); selBox = null;
    relink(F); saveUser(PIPE); drawFamily(fam, true); select(null);
  }
  function addBox() {
    const F = famData();
    checkpoint();
    ensureBoxes(F);
    let b;
    if (selSet.size) {
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (const id of selSet) {
        x0 = Math.min(x0, pos[id].x); y0 = Math.min(y0, pos[id].y);
        x1 = Math.max(x1, pos[id].x + el[id].offsetWidth); y1 = Math.max(y1, pos[id].y + el[id].offsetHeight);
      }
      b = { x: x0 - 20, y: y0 - 36, w: x1 - x0 + 40, h: y1 - y0 + 56 };
    } else {
      const c = win.querySelector(".pipe-canvas").getBoundingClientRect();
      b = { x: (c.width / 2 - view.x) / view.k - 150, y: (c.height / 2 - view.y) / view.k - 80, w: 300, h: 160 };
    }
    b.id = "b" + Date.now().toString(36); b.title = "New box";
    F.boxes.push(b); selBox = b.id; selSet.clear();
    saveUser(PIPE); drawBoxes(); showSel();
  }
  function copySel() {
    const F = famData();
    clip = F.nodes.filter((n) => selSet.has(n.id)).map((n) => ({ n: JSON.parse(JSON.stringify(n)), p: { ...pos[n.id] } }));
  }
  function paste(offset = 40) {
    if (!clip || !clip.length) return;
    const F = famData();
    checkpoint();
    F.layout = F.layout || {};
    selSet.clear();
    for (const { n, p } of clip) {
      let id = n.id.replace(/_\d+$/, ""), k = 2;
      while (F.nodes.some((x) => x.id === id)) id = `${n.id.replace(/_\d+$/, "")}_${k++}`;
      F.nodes.push({ ...JSON.parse(JSON.stringify(n)), id });
      F.layout[id] = { x: p.x + offset, y: p.y + offset };
      selSet.add(id);
    }
    relink(F); saveUser(PIPE); drawFamily(fam, true); showSel();
  }
  function renameBox(boxEl) {
    const F = famData(), b = F.boxes.find((x) => x.id === boxEl.dataset.box);
    const h = boxEl.querySelector(".pipe-box-h");
    h.contentEditable = "true"; h.focus();
    document.getSelection().selectAllChildren(h);
    const done = () => {
      h.contentEditable = "false";
      const t = h.textContent.trim() || "Box";
      if (t !== b.title) { checkpoint(); b.title = t; saveUser(PIPE); }
    };
    h.addEventListener("blur", done, { once: true });
    h.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); h.blur(); } });
  }
  let lastPress = null;
  function dblPress(key, e) {                    // a second press on the same thing within 450 ms and 8 px (the browser's
    const t = performance.now();                 // dblclick never reached the pipe: the first press redraws it)
    const hit = !!lastPress && lastPress.key === key && t - lastPress.t < 450 && Math.hypot(e.clientX - lastPress.x, e.clientY - lastPress.y) < 8;
    lastPress = hit ? null : { key, t, x: e.clientX, y: e.clientY };
    return hit;
  }
  function stickyDraw(q) {                       // the pipe being routed: from its output, through its bends, to the pointer
    if (!ed || !ed.sticky) return;
    ed.q = q;
    const p0 = ed.key ? sock(ed.from, "out", ed.key) : sideAt(ed.from, ed.side || "right");
    const c = { x: toGrid(q.x), y: toGrid(q.y) };     // owner 12-13: "Grid snap should be active for where the pipe snaps"
    ed.wire.setAttribute("d", bendPath(p0, c, ed.key ? "right" : ed.side || "right", null, ed.pts));
    ed.dots.innerHTML = ed.pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4"/>`).join("") + `<circle class="tip" cx="${c.x}" cy="${c.y}" r="3"/>`;
    const svg = win.querySelector(".pipe-links");
    if (ed.wire.parentNode !== svg) svg.appendChild(ed.wire);
    if (ed.dots.parentNode !== svg) svg.appendChild(ed.dots);
  }
  function addBend(li, w) {                       // owner 2026-12-13: a bend where the pipe was double-clicked
    const L = famData().links[li], hit = win.querySelector(`path.pipe-link-hit[data-li="${li}"]`);
    if (!L || !hit) return;
    let a0, a1;
    try { a0 = hit.getPointAtLength(0); a1 = hit.getPointAtLength(hit.getTotalLength()); } catch (err) { return; }
    checkpoint();
    const m = { ...(L[3] || {}) }, pts = (m.pts || []).map((x) => x.slice()), W = [toGrid(w.x), toGrid(w.y)];
    const P = [[a0.x, a0.y], ...pts, [a1.x, a1.y]], md = (u, v) => Math.abs(u[0] - v[0]) + Math.abs(u[1] - v[1]);
    let at = 0, best = Infinity;                    // between the two points it adds the least run to
    for (let i = 0; i < P.length - 1; i++) {
      const c = md(P[i], W) + md(W, P[i + 1]) - md(P[i], P[i + 1]);
      if (c < best - 0.5) { best = c; at = i; }
    }
    pts.splice(at, 0, W);
    delete m.mx; delete m.my;                       // the bends own the route now
    m.pts = pts; L[3] = m;
    selLink = li; saveUser(PIPE); drawLinks(); showSel();
  }
  function removeBend(li, bi) {
    const L = famData().links[li];
    if (!L || !L[3] || !L[3].pts || !L[3].pts[bi]) return;
    checkpoint();
    const m = { ...L[3], pts: L[3].pts.filter((_, i) => i !== bi) };
    if (!m.pts.length) delete m.pts;
    L[3] = m;
    if (!Object.keys(m).length) L.length = 3;
    selLink = li; saveUser(PIPE); drawLinks(); showSel();
  }
  function wireEditor() {
    const cv = win.querySelector(".pipe-canvas");
    cv.addEventListener("contextmenu", (e) => { if (custom()) e.preventDefault(); });
    cv.addEventListener("dblclick", (e) => {
      const b = e.target.closest(".pipe-box-h");
      if (custom() && b && !LOCKED()) renameBox(b.parentElement);
    });
    document.addEventListener("keydown", (e) => {
      if (!win || win.classList.contains("hidden") || !custom()) return;
      if (e.target && e.target.closest && e.target.closest("input, textarea, select, [contenteditable=true]")) return;
      const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
      if (k === " ") { spaceDown = true; cv.classList.add("space"); e.preventDefault(); return; }
      if (ed && ed.sticky) {                                 // routing a pipe: Esc cancels, Backspace takes the last bend off
        if (k === "escape") { ed.wire.remove(); if (ed.dots) ed.dots.remove(); ed = null; drawLinks(); e.preventDefault(); return; }
        if (k === "backspace" || k === "delete") { ed.pts.pop(); if (ed.q) stickyDraw(ed.q); e.preventDefault(); return; }
      }
      if (LOCKED() && k !== "escape") return;               // the Raw system pipeline: view only
      if (mod && k === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
      else if (mod && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); redo(); }
      else if (mod && k === "a") { e.preventDefault(); Object.keys(pos).forEach((id) => selSet.add(id)); showSel(); }
      else if (mod && k === "c") copySel();
      else if (mod && k === "v") { e.preventDefault(); paste(); }
      else if (mod && k === "d") { e.preventDefault(); copySel(); paste(30); }
      else if (k === "delete" || k === "backspace") { e.preventDefault(); delSelected(); }
      else if (k === "b" && !mod) addBox();
      else if (k === "escape") { selSet.clear(); selBox = null; showSel(); select(null); }
    });
    document.addEventListener("keyup", (e) => { if (e.key === " ") { spaceDown = false; cv.classList.remove("space"); } });
    win.querySelector(".pipe-edtools").addEventListener("click", (e) => {
      const b = e.target.closest("[data-ed]");
      if (!b || (LOCKED() && b.dataset.ed !== "help")) return;
      ({ undo, redo, box: addBox, del: delSelected, test: openTest,
         help: () => alertHelp() })[b.dataset.ed]?.();
    });
  }
  function alertHelp() {
    const info = win.querySelector(".pipe-info");
    info.innerHTML = `<div class="pipe-ih">Editor controls</div><table class="pipe-t">
      <tr><td>Select</td><td>click · Shift/Ctrl-click adds · drag on empty canvas to draw a selection</td></tr>
      <tr><td>Move</td><td>drag a node (moves everything selected)</td></tr>
      <tr><td>Pan / zoom</td><td>middle or right drag, or hold Space · mouse wheel</td></tr>
      <tr><td>Resize a node</td><td>drag its bottom-right corner</td></tr>
      <tr><td>Box</td><td>B (around the selection) · drag its title bar · double-click to rename · corner to resize</td></tr>
      <tr><td>Add a node</td><td>+ Node, then drag one in</td></tr>
      <tr><td>Undo / redo</td><td>Ctrl+Z · Ctrl+Y (or Ctrl+Shift+Z)</td></tr>
      <tr><td>Copy / paste / duplicate</td><td>Ctrl+C · Ctrl+V · Ctrl+D</td></tr>
      <tr><td>Delete</td><td>Delete or Backspace</td></tr>
      <tr><td>Order</td><td>stages run top band first, then left to right</td></tr></table>`;
  }
  // ── test on a small collection of FITS: a preview image ─────────────────────
  async function openTest() {
    const info = win.querySelector(".pipe-info");
    let tests = [];
    try { tests = await fetch(`/pipeline-test?list=1&t=${Date.now()}`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : { sets: [] })).then((d) => d.sets || []); }
    catch (e) { tests = []; }
    const facts = targetFacts();
    const G = famData();
    const route = (tid) => {
      const t = facts.find((x) => x.id === tid) || { id: tid, name: tid, base: (tests.find((s) => s.id === tid) || {}).class, type: "", pct: null };
      const r = resolveChain(G, t);
      const c = r.chain.filter((n) => n.type === "category").map((n) => (n.categories || []).find((x) => x.key === categoryOf(t, n.categories || []))?.label).filter(Boolean);
      return { ...r, label: c.join(" → ") || "no category" };
    };
    info.innerHTML = `<div class="pipe-ih">▶ Test this pipeline</div>
      <div class="pipe-does">Runs your graph <b>node by node</b> on the test set's own subs: Stack really stacks them, DBE extracts the background, Stretch stretches — each stage does exactly its job and nothing else runs. Every stage leaves a snapshot on its node. No Stretch in the chain means Ship gets the linear (near-black) image: that is the true result.</div>
      <div class="pipe-none">Stages of the album's own finishing script that cannot run on their own yet are skipped and listed at the end. If the album is rendering, it is paused for the test and carries on after.</div>
      <label class="pipe-kv"><span>test set</span><b><select class="pt-set">${tests.length
        ? tests.map((t) => `<option value="${esc(t.id)}">${esc(t.name)} · ${t.subs} subs · ${esc(route(t.id).label)}</option>`).join("")
        : `<option value="">(none yet)</option>`}</select></b></label>
      <button class="btn pt-run">▶ Run test</button>
      <div class="pt-bar" hidden><i></i></div>
      <div class="pt-status pipe-none"></div><div class="pt-img"></div>`;
    info.querySelector(".pt-run").addEventListener("click", async () => {
      const st = info.querySelector(".pt-status");
      st.textContent = "starting…";
      try {
        const r = await fetch("/pipeline-test", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify((() => {
            const sid = info.querySelector(".pt-set").value, r = route(sid);
            return { pipeline: PIPE, family: r.base, set: sid, chain: r.chain.map((n) => n.id) };
          })()) });
        const d = await r.json().catch(() => ({}));
        if (r.status === 404) { st.textContent = "Needs an app restart first (new server code)."; return; }
        if (!r.ok || !d.ok) { st.textContent = d.error || `HTTP ${r.status}`; return; }
        const note = d.paused_render ? " · the album render is paused for this test and resumes after" : "";
        st.textContent = "starting…" + note;
        const bar = info.querySelector(".pt-bar"), fill = bar.querySelector("i");
        bar.hidden = false; fill.style.width = "2%";
        const testSet = info.querySelector(".pt-set").value;
        // owner 2026-11-29: "a load bar showing which stage the image is in" -- the bar, the stage's
        // name, and the stage lit on the canvas as the test passes through it
        const light = (s) => {
          Object.values(el).forEach((x) => x.classList.remove("testing"));
          (s.passed || []).forEach((id) => el[id]?.classList.add("tested"));
          if (s.node && el[s.node]) el[s.node].classList.add("testing");
        };
        const traceLine = (t) => !t ? "" : t.ok
          ? ` · Node trace ✓ ${t.number}`
          : ` · Node trace ✗ diverged at ${t.diverged || "a node"}`;
        for (let i = 0; i < 1200; i++) {
          await new Promise((res) => setTimeout(res, 1500));
          const s = await fetch(`/pipeline-test?job=${encodeURIComponent(d.job)}&t=${Date.now()}`, { cache: "no-store" }).then((x) => x.json()).catch(() => null);
          if (!s) continue;
          if (typeof s.pct === "number") fill.style.width = `${Math.max(2, s.pct)}%`;
          st.textContent = (s.state === "running" ? `Stage: ${s.step}` : s.step || s.state) + note + traceLine(s.trace);
          light(s);
          if (s.state === "done") {
            fill.style.width = "100%";
            Object.values(el).forEach((x) => x.classList.remove("testing", "tested"));
            // the picture stays on the branch's last stage (Ship to album) -- saved with the pipeline
            const P = USER[PIPE];
            P.lastTest = { image: s.image, set: testSet, at: new Date().toISOString().slice(0, 16).replace("T", " "),
                           node: s.end || (route(testSet).chain.slice(-1)[0] || {}).id, snaps: s.snaps || {},
                           views: s.views || {}, image_view: s.image_view || null,
                           notes: s.notes || [], skipped: s.skipped || [], trace: s.trace || null };
            saveUser(PIPE);
            drawFamily(fam, true);                 // puts each stage's snapshot on its node (and resets this panel)
            const endTitle = (famData().nodes.find((n) => n.id === P.lastTest.node) || {}).title || "the last stage";
            const tr = s.trace;
            info.innerHTML = `<div class="pipe-ih">▶ Test result · ${esc(testSet)}</div>
              <div class="pipe-none">Done — every stage that ran shows what it left on its node; the picture is on “${esc(endTitle)}”.</div>
              ${tr ? `<div class="pipe-trace ${tr.ok ? "is-ok" : "is-bad"}">Node trace ${tr.ok ? "✓" : "✗"} ${esc(tr.ok ? tr.number : (tr.diverged || "diverged"))}</div>` : ""}
              <div class="pt-pic-slot"></div>` +
              ((s.skipped || []).length ? `<div class="pipe-warn">Skipped (not runnable on their own yet): ${esc(s.skipped.join(", "))}</div>` : "") +
              ((s.notes || []).length ? `<div class="pipe-sh">What each stage did</div><ul class="pipe-facts">${s.notes.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "") +
              `<button class="btn pt-again">▶ Test again</button>`;
            info.querySelector(".pt-again")?.addEventListener("click", openTest);
            const slot = info.querySelector(".pt-pic-slot");
            if (slot) testPicture(slot, P.lastTest.node, s.image, s.image_view, P.lastTest.at, "Test result", "pt-preview");
            return;
          }
          if (s.state === "error") { Object.values(el).forEach((x) => x.classList.remove("testing", "tested")); bar.hidden = true; st.textContent = s.error || "the test failed"; return; }
        }
      } catch (e) { st.textContent = String(e?.message || e); }
    });
  }

  // ── the user's pipelines ──────────────────────────────────────────────────
  async function loadUser() {
    try {
      const r = await fetch(`/user-pipelines?t=${Date.now()}`, { cache: "no-store" });   // the SW must not answer this
      if (!r.ok) throw new Error("HTTP " + r.status);
      USER = await r.json();
      USER_LOADED = true;                     // only the SERVER's copy may be built on and saved back
      for (const k of Object.keys(USER)) synced[k] = canon(USER[k]);
    } catch (e) { USER = store.get("user-pipelines") || {}; }   // offline: shown, never saved over the server's
    USER[RAW_PIPE] = rawPipeline();          // a system pipeline: made here every time, never saved, never edited
  }
  // owner 2026-12-04: "lets make a raw pipeline, it is a uneditable system pipeline that is the most barebones ever, it
  // simply stacks the images and that is it ... Maybe stretch so you can see it, and inside the app you can view it" --
  // with colour calibration (his pick: without it the light-pollution cast came back, R/B 2.48, red patches on the
  // dome). What Ship makes every photo's raw with (pipeline/stack_preview.py): the album's slider "before".
  const RAW_PIPE = "Raw — stack only (system)";
  const SYSTEM = (k) => !!(USER[k] && USER[k].system);
  const LOCKED = () => SYSTEM(PIPE);
  function rawPipeline() {
    const N = (id, col, title, cat, where, file, does, facts) => ({ id, col, row: 0, status: "on", params: [], overrides: [],
      facts, fixes: [], title, cat, where, file, does });
    const nodes = [
      N("subs", 0, "Telescope subs", "input", "deposit", "tools/ (ingest)", "The night's light frames off the telescope.",
        ["The device calibrates darks + flats itself."]),
      N("stack", 1, "Stack", "linear", "condition", "pipeline/cloud_weight_stack.py", "Every sub registered and stacked: the master.",
        ["The same master the album's pipeline starts from."]),
      N("raw_spcc", 2, "Colour calibration (SPCC)", "linear", "ship", "pipeline/stack_preview.py",
        "Siril's photometric colour calibration on the master -- the light-pollution cast taken out, nothing else.",
        ["Without it raws measured R/B 2.48 (NGC 188 6.74) and read as red patches on the dome."]),
      N("raw_stretch", 3, "Display stretch → Raw", "stretch", "ship", "pipeline/stack_preview.py",
        "autostretch -linked -2.8 0.25: Siril's screen stretch, so the stack can be seen. The album's raw.",
        ["Linked: the channels keep their ratios -- no colour work smuggled in.", "Cropped with the photo's own box."]),
    ];
    const layout = {};
    nodes.forEach((n, i) => { layout[n.id] = { x: 40 + i * 300, y: 60 }; });
    return { name: RAW_PIPE, system: true, author: "system", note: "View only: the album's raws are made by this.",
      graph: { kind: "graph", nodes, layout, boxes: [],
        links: [["subs", "stack", ""], ["stack", "raw_spcc", ""], ["raw_spcc", "raw_stretch", ""]] } };
  }
  let saveT = null, saving = 0, saveSeq = 0;
  function saveUser(name) {
    if (SYSTEM(name)) return;                               // a system pipeline is never saved
    const keep = USER[RAW_PIPE]; delete USER[RAW_PIPE];
    store.set("user-pipelines", USER);                      // a copy here too, in case the server is away
    USER[RAW_PIPE] = keep;
    clearTimeout(saveT);
    saveT = setTimeout(() => {
      saveT = null; saving++; saveSeq++;
      synced[name] = USER[name] ? canon(USER[name]) : undefined;   // what the file holds once this lands
      fetch("/user-pipelines", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, pipeline: USER[name] || null }) }).catch(() => {}).finally(() => { saving--; });
    }, 400);
  }
  // owner 2026-12-12: an editor left open wrote its whole older copy of ASIP 3 over wiring fixed in the file meanwhile
  // (twice in one evening). The open editor now follows the saved file: every few seconds, while it is on screen and
  // nothing is being dragged or saved, a pipeline that changed outside this window is taken from the file and redrawn.
  const canon = (o) => JSON.stringify(o, (k, v) => (v && typeof v === "object" && !Array.isArray(v)
    ? Object.fromEntries(Object.keys(v).sort().map((x) => [x, v[x]])) : v));
  const synced = {};                                        // name -> the copy last read from / written to the file
  async function followFile() {
    if (!win || win.classList.contains("hidden") || document.hidden || !USER_LOADED) return;
    if (!PIPE || PIPE === BUILTIN || SYSTEM(PIPE) || !USER[PIPE] || ed || saveT || saving) return;
    const seq = saveSeq, name = PIPE;
    let srv;
    try {
      const r = await fetch(`/user-pipelines?t=${Date.now()}`, { cache: "no-store" });
      if (!r.ok) return;
      srv = await r.json();
    } catch (e) { return; }
    if (seq !== saveSeq || saving || saveT || ed || name !== PIPE || !srv[name]) return;   // a save raced the read
    const c = canon(srv[name]);
    if (synced[name] === undefined || c === synced[name] || c === canon(USER[name])) { synced[name] = c; return; }
    USER[name] = srv[name]; synced[name] = c;
    hist.undo.length = 0; hist.redo.length = 0; toolbarState();   // the undo steps were of the older copy
    selSet.clear(); selBox = null; selLink = null;
    drawFamily(fam, true);
    const info = win.querySelector(".pipe-info");
    if (info) info.insertAdjacentHTML("afterbegin", `<div class="pipe-ih">Updated from the saved file</div>` +
      `<div class="pipe-does">${esc(name)} was changed outside this window; this is the saved copy now.</div>`);
  }
  setInterval(followFile, 4000);
  function fillPick() {
    const s = win.querySelector("#pipe-pick");
    s.innerHTML = `<option value="${BUILTIN}">${esc(BUILTIN_NAME)}</option>` +
      Object.keys(USER).filter((k) => SYSTEM(k)).map((k) => `<option value="${esc(k)}">🔒 ${esc(k)}</option>`).join("") +
      Object.keys(USER).filter((k) => k !== BUILTIN && !SYSTEM(k)).sort().map((k) => `<option value="${esc(k)}">${esc(k)}${USER[k].author ? " — " + esc(USER[k].author) : ""}</option>`).join("") +
      `<option value="__new">+ New pipeline…</option>` +
      `<option value="__copy">⧉ Copy of the one on screen…</option>` +
      (custom() && PIPE !== BUILTIN && !LOCKED() ? `<option value="__del">✕ Delete “${esc(PIPE)}”</option>` : "");
    s.value = PIPE;
    win.querySelector(".pipe-palette-btn").hidden = !custom() || LOCKED();
    win.classList.toggle("pipe-locked", LOCKED());           // view only: settings and wiring are inert
    win.querySelector(".pipe-tabs").hidden = !!custom();
    win.classList.toggle("graph-mode", !!custom());     // fixed-size nodes (owner 2026-11-29)
    hist.undo.length = 0; hist.redo.length = 0; selSet.clear(); selBox = null;
    toolbarState();
    if (!custom()) win.querySelector(".pipe-palette").hidden = true;
  }
  function wirePick() {
    const s = win.querySelector("#pipe-pick");
    fillPick();
    s.addEventListener("change", () => {
      if (s.value === "__new" || s.value === "__copy") {
        win.querySelector(".pipe-new").dataset.copy = s.value === "__copy" ? "1" : "";
        s.hidden = true;
        const box = win.querySelector(".pipe-new");
        box.hidden = false;
        box.querySelector("input").value = "";
        box.querySelector("input").focus();
        return;
      }
      if (s.value === "__del") {
        delete USER[PIPE];
        saveUser(PIPE);
        PIPE = BUILTIN;
      } else PIPE = s.value;
      store.set("pipe-sel", PIPE);
      fillPick();
      drawFamily(fam, true); fit();
      if (TGT && (PIPE_IMG() || PIPE_HIT)) setTarget(TGT);   // the pictures follow the pipeline (12-12)
      if (!custom() && !TGT) autoTarget();             // the album's own pipeline: its stage images at once
    });
    win.querySelector("#pipe-new-name").addEventListener("keydown", (e) => { if (e.key === "Enter") createPipeline(); });
  }
  function createPipeline() {
    const box = win.querySelector(".pipe-new");
    const name = box.querySelector("input").value.trim();
    box.hidden = true;
    win.querySelector("#pipe-pick").hidden = false;
    if (!name || name === BUILTIN_NAME || name.startsWith("__")) { fillPick(); return; }
    // owner 2026-11-29: the pipeline marked ⭐ is the starting point of every new one; "Copy of"
    // starts from the one on screen (the album's own becomes one graph with a branch per class)
    let graph, based;
    if (box.dataset.copy === "1") {
      if (custom()) graph = JSON.parse(JSON.stringify(famData()));
      else {
        const fams = {};
        for (const k of Object.keys(REC.families)) {
          const F = REC.families[k].plan && VIEW === "plan" ? REC.families[k].plan : REC.families[k];
          fams[k] = JSON.parse(JSON.stringify({ nodes: F.nodes, links: F.links, frames: F.frames || [] }));
        }
        graph = toGraph({ families: fams }).graph;
      }
      based = custom() ? PIPE : BUILTIN_NAME;
    } else {
      graph = starterGraph();
      based = (Object.values(USER).find((p) => p.template) || {}).name || "the starter graph";
    }
    const srcP = box.dataset.copy === "1" ? (custom() ? USER[PIPE] : null) : Object.values(USER).find((p) => p.template);
    box.dataset.copy = "";
    USER[name] = { name, author: "", created: new Date().toISOString().slice(0, 10), version: 2,
                   based_on: based, use_for: [], graph };
    // owner 2026-11-29: "I should see it in every pipeline" -- the same graph keeps the same pictures
    if (srcP && srcP.lastTest) USER[name].lastTest = JSON.parse(JSON.stringify(srcP.lastTest));
    PIPE = name;
    store.set("pipe-sel", PIPE);
    saveUser(name);
    fillPick();
    drawFamily(fam, true); fit();
    win.querySelector(".pipe-palette").hidden = false;
    fillPalette();
  }
  // every stage any family of the album's own pipeline has, to drag in
  function paletteNodes(rec) {                     // every node of the + Node palette, in one place (the glossary reads it too)
    const seen = new Map([["category", CAT_NODE()], ["platesolve", SOLVE_NODE()], ...ADJUST_NODES().map((n) => [n.id, n])]);
    for (const F of Object.values(rec.families)) {
      for (const n of (F.plan || F).nodes.concat(F.nodes)) if (!seen.has(n.id)) seen.set(n.id, n);
    }
    for (const n of rec.palette_extra || []) if (!seen.has(n.id)) seen.set(n.id, n);   // owner 12-10: every block a pipeline uses
    return seen;
  }
  // owner 2026-12-10: "put a (?) to the right of every node which brings you to the glossary to explain what that node does"
  window.asipPaletteNodes = async () => {
    const rec = REC || await (await fetch(`data/pipeline_recipe.json?t=${Date.now()}`, { cache: "no-store" })).json();
    const seen = paletteNodes(rec), order = [];
    for (const c of [...CAT_ORDER, ...new Set([...seen.values()].map((n) => n.cat))])
      for (const n of seen.values()) if (n.cat === c && !order.includes(n)) order.push(n);
    return order.map((n) => ({ id: n.id, title: n.title, does: n.does || "", cat: CAT_LABEL[n.cat] || n.cat, fixes: n.fixes || [],
                               takes: n.takes || "", gives: n.gives || "" }));
  };
  function fillPalette() {
    const pal = win.querySelector(".pipe-palette");
    const seen = paletteNodes(REC);
    // owner 2026-11-29: "group nodes by color by similar operation" -- the groups in the order a picture
    // goes through them, each in its colour (the same colour as its nodes' title bars)
    const groups = {};
    for (const n of seen.values()) (groups[n.cat] = groups[n.cat] || []).push(n);
    const ordered = {};
    for (const c of [...CAT_ORDER, ...Object.keys(groups)]) if (groups[c] && !ordered[c]) ordered[c] = groups[c];
    pal.innerHTML = `<input class="pipe-pal-q" type="search" placeholder="Find a node…" />
      <div class="pipe-pal-hint">Drag a node onto the canvas · click one to read about it</div>` +
      Object.entries(ordered).map(([cat, list]) => `<div class="pipe-pal-g"><i class="pipe-sw cat-${esc(cat)}"></i>${esc(CAT_LABEL[cat] || cat)}</div>` +
        list.map((n) => `<div class="pipe-pal-item cat-${esc(n.cat)}" draggable="true" data-id="${esc(n.id)}"><span>${esc(n.title)}</span>` +
          `<button type="button" class="pipe-pal-help" draggable="false" data-help="${esc(n.id)}" title="What this node does: the glossary">?</button></div>`).join("")).join("") +
      `<div class="pipe-pal-about"></div>`;
    pal._nodes = seen;
    pal.querySelector(".pipe-pal-q").addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase();
      pal.querySelectorAll(".pipe-pal-item").forEach((it) => {
        const n = seen.get(it.dataset.id);
        it.hidden = q && !(`${n.title} ${n.does || ""} ${(n.fixes || []).join(" ")}`.toLowerCase().includes(q));
      });
    });
    pal.querySelectorAll(".pipe-pal-help").forEach((b) => b.addEventListener("click", (e) => {
      e.stopPropagation();
      if (window.openGlossaryNode) window.openGlossaryNode(b.dataset.help);
    }));
    pal.querySelectorAll(".pipe-pal-item").forEach((it) => it.addEventListener("click", () => {
      const n = seen.get(it.dataset.id);
      pal.querySelectorAll(".pipe-pal-item").forEach((x) => x.classList.toggle("on", x === it));
      pal.querySelector(".pipe-pal-about").innerHTML = `<div class="pipe-sh">${esc(n.title)}</div>
        <div class="pipe-does">${esc(n.does || "")}</div>
        ${(n.fixes || []).length ? `<div class="pipe-chips">${n.fixes.map((s) => `<span class="pipe-chip fix">${esc(s)}</span>`).join("")}</div>` : ""}
        ${(n.params || []).length ? `<div class="pipe-pal-params">${n.params.map(([k, v]) => `<span>${esc(k)} <b>${esc(fmt(v))}</b></span>`).join("")}</div>` : ""}`;
    }));
    pal.querySelectorAll(".pipe-pal-item").forEach((it) => it.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("text/pipe-stage", it.dataset.id);
      e.dataTransfer.effectAllowed = "copy";
    }));
    const cv = win.querySelector(".pipe-canvas");
    if (cv._dropWired) return;
    cv._dropWired = true;
    cv.addEventListener("dragover", (e) => { if (custom()) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } });
    cv.addEventListener("drop", (e) => {
      const sid = e.dataTransfer.getData("text/pipe-stage");
      const proto = win.querySelector(".pipe-palette")._nodes?.get(sid);
      if (!custom() || !proto) return;
      e.preventDefault();
      const r = cv.getBoundingClientRect();
      const wx = (e.clientX - r.left - view.x) / view.k, wy = (e.clientY - r.top - view.y) / view.k;
      const F = famData();
      checkpoint();
      let id = proto.id, k = 2;
      while (F.nodes.some((x) => x.id === id)) id = `${proto.id}_${k++}`;
      const node = JSON.parse(JSON.stringify(proto));
      node.id = id; node.status = "on"; node.overrides = [];
      node.col = Math.max(0, Math.round((wx - X0) / colW())); node.row = Math.max(0, Math.round((wy - Y0) / ROW_H));
      F.nodes.push(node);
      F.layout = F.layout || {};
      for (const k2 of Object.keys(pos)) F.layout[k2] = { ...(F.layout[k2] || {}), x: Math.round(pos[k2].x), y: Math.round(pos[k2].y) };
      F.layout[id] = { x: Math.round(wx), y: Math.round(wy) };
      if (isGraph(F) && selSet.size === 1) {
        const after = [...selSet][0];
        if (after !== "category") {
          const nx = F.links.find(([a]) => a === after);
          F.links = F.links.filter((l) => l !== nx);
          F.links.push([after, id, ""]);
          if (nx) F.links.push([id, nx[1], ""]);
        }
      }
      relink(F);
      saveUser(PIPE);
      drawFamily(fam, true);
      select(id);
    });
  }
  // a user pipeline runs its stages in reading order: by band (row), then left to right
  function relink(F) {
    if (isGraph(F)) return;                  // a graph's links are drawn by hand
    const saved = F.layout || {};
    const at = (n) => pos[n.id] || saved[n.id] || { x: X0 + n.col * colW(), y: Y0 + n.row * ROW_H };
    const order = F.nodes.slice().sort((a, b) => (Math.round(at(a).y / ROW_H) - Math.round(at(b).y / ROW_H)) || (at(a).x - at(b).x));
    F.links = order.slice(1).map((n, i) => [order[i].id, n.id, ""]);
  }
  const FLAGCAT = () => (REC && REC.flag_catalog) || {};
  const nodeFlags = (n) => (n.flags && n.flags.length ? n.flags
    : (Object.values(REC.families).flatMap((F) => F.nodes).find((x) => x.id === baseOf(n.id)) || {}).flags || []);
  function editBlock(n) {
    const G = famData();
    const valueCell = (k, v, i) => {
      if (k === "--with") {
        const opts = (isGraph(G) ? G.nodes : []).filter((x) => x.id !== n.id && x.type !== "category");
        return `<select class="pe-v" data-i="${i}">${opts.map((x) => `<option value="${esc(x.id)}" ${x.id === v ? "selected" : ""}>${esc(x.title)}</option>`).join("")}</select>`;
      }
      if (k === "--stack-filter") {                // owner 12-10: a Stack takes the subs of one filter (auto = its lane's)
        return `<select class="pe-v" data-i="${i}">${["auto", "IRCUT", "LP", "all"].map((m) => `<option ${m === v ? "selected" : ""}>${m}</option>`).join("")}</select>`;
      }
      if (k === "--mode") {
        return `<select class="pe-v" data-i="${i}">${COMBINE_MODES.map((m) => `<option ${m === v ? "selected" : ""}>${m}</option>`).join("")}</select>`;
      }
      const c = FLAGCAT()[k];                    // owner 12-04: values from the driver's own choices / defaults
      if (c && (c.choices || c.kind === "bool")) {
        const opts = c.choices ? c.choices.map(String) : ["on", "off"];
        const cur = v === true ? "on" : v === false ? "off" : String(v ?? "");
        return `<select class="pe-v" data-i="${i}" title="${esc(c.help || "")}">${opts.map((o) => `<option ${o === cur ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
      }
      return `<input class="pe-v" data-i="${i}" value="${esc(v === true ? "on" : v === false ? "off" : v ?? "")}"
        placeholder="${esc(c ? "default " + String(c.default ?? "") : "")}" title="${esc(c ? c.help || "" : "")}" />`;
    };
    // owner 2026-12-04: "For each node, there has to be a dropdown of flags that users can set. Like settings."
    const own = nodeFlags(n), all = Object.keys(FLAGCAT());
    const flagCell = (k, i) => `<select class="pe-k" data-i="${i}" title="${esc((FLAGCAT()[k] || {}).help || "")}">
      <optgroup label="This stage">${[...new Set([k, ...own])].filter((f) => own.includes(f) || f === k).map((f) =>
        `<option ${f === k ? "selected" : ""} title="${esc((FLAGCAT()[f] || {}).help || "")}">${esc(f)}</option>`).join("")}</optgroup>
      <optgroup label="Every setting">${all.filter((f) => !own.includes(f) && f !== k).map((f) =>
        `<option title="${esc((FLAGCAT()[f] || {}).help || "")}">${esc(f)}</option>`).join("")}</optgroup></select>`;
    const rowsH = n.params.map(([k, v], i) => `<tr><td>${flagCell(k, i)}</td>
      <td>${valueCell(k, v, i)}</td>
      <td><button class="btn pe-del" data-i="${i}" title="Remove this setting">−</button></td></tr>`).join("");
    return `<div class="pipe-sh">Settings — yours to change</div>
      <table class="pipe-t pipe-edit"><tr><th>flag</th><th>value</th><th></th></tr>${rowsH}
      <tr><td colspan="3"><button class="btn pe-add">+ setting</button></td></tr></table>
      <div class="pipe-edit-row">
        <label><input type="checkbox" class="pe-on" ${n.status === "off" ? "" : "checked"} /> stage on</label>
        ${laneRows(G).length ? `<label>Section <select class="pe-lane">${(() => {
          const v = ((G.layout || {})[n.id] || {}).lane || "", auto = laneMap(G, true)[n.id];
          const nm = (k) => (laneRows(G).find((r) => r.key === k) || {}).label || k;
          return [["", `auto: ${auto ? nm(auto) : "none"}`], ...laneRows(G).map((r) => [r.key, r.label]), ["none", "none"]]
            .map(([k, l]) => `<option value="${esc(k)}" ${k === v ? "selected" : ""}>${esc(l)}</option>`).join("");
        })()}</select></label>` : ""}
        <button class="btn pe-remove">Remove this stage</button>
      </div>`;
  }
  // owner 2026-12-13: "I can still add settings for the locked pipelines, all buttons should be grayed out." + "Same with
  // stage on or off and Section." A locked pipeline's panel is shown, every control in it disabled, no handler wired.
  function lockPanel(info) {
    info.querySelectorAll("button, select, input, textarea").forEach((x) => {
      // owner 2026-12-13 "Locked pipelines can still show their per node images": the picture area (whole frame /
      // noise 1:1, compare picks, curves, subs) is looking, not editing -- it stays live
      if (x.closest(".ba-modes, .pipe-img-slot")) return;
      x.disabled = true; x.title = "This pipeline is locked: view only";
    });
    info.querySelectorAll("label").forEach((x) => { if (!x.closest(".pipe-img-slot")) x.classList.add("pipe-locked-label"); });
  }
  function wireEdit(info, n) {
    if (!custom()) return;
    if (LOCKED()) { lockPanel(info); return; }
    const F = famData();
    const commit = () => { saveUser(PIPE); };
    info.querySelectorAll(".pe-k, .pe-v").forEach((inp) => inp.addEventListener("change", () => {
      checkpoint();
      const i = Number(inp.dataset.i);
      if (inp.classList.contains("pe-k")) {
        n.params[i][0] = inp.value.trim();
        const d = (FLAGCAT()[n.params[i][0]] || {}).default;
        if (d !== undefined && d !== null) n.params[i][1] = d;
      }
      else {
        const t = inp.value.trim();
        n.params[i][1] = t === "on" ? true : t === "off" ? false : (t !== "" && !isNaN(Number(t)) ? Number(t) : t);
      }
      n.params[i][2] = "yours";
      commit(); drawFamily(fam, true); select(n.id);
    }));
    info.querySelectorAll(".pe-del").forEach((b) => b.addEventListener("click", () => {
      checkpoint();
      n.params.splice(Number(b.dataset.i), 1); commit(); drawFamily(fam, true); select(n.id);
    }));
    info.querySelector(".pe-add")?.addEventListener("click", () => {
      checkpoint();
      const have = new Set(n.params.map((p) => p[0]));
      const f = nodeFlags(n).find((x) => !have.has(x)) || Object.keys(FLAGCAT()).find((x) => !have.has(x)) || "--setting";
      const d = (FLAGCAT()[f] || {}).default;
      n.params.push([f, d === undefined || d === null ? "" : d, "yours"]); commit(); select(n.id);
    });
    info.querySelector(".pe-lane")?.addEventListener("change", (e) => {
      checkpoint();
      F.layout = F.layout || {};
      const cur = { ...(F.layout[n.id] || pos[n.id] || {}) };
      if (e.target.value) cur.lane = e.target.value; else delete cur.lane;
      F.layout[n.id] = cur; commit(); drawLinks(); select(n.id);
    });
    info.querySelector(".pe-on")?.addEventListener("change", (e) => {
      checkpoint();
      n.status = e.target.checked ? "on" : "off"; commit(); drawFamily(fam, true); select(n.id);
    });
    info.querySelector(".pe-remove")?.addEventListener("click", () => {
      checkpoint();
      F.nodes = F.nodes.filter((x) => x.id !== n.id);
      relink(F); commit(); drawFamily(fam, true); select(null);
    });
  }

  function familyInfo() {
    if (custom()) {
      const P = USER[PIPE], F = famData();
      const use = ["galaxy", "nebula", "cluster"].map((c) =>
        `<label><input type="checkbox" class="pu-use" value="${c}" ${(P.use_for || []).includes(c) ? "checked" : ""}/> ${c}</label>`).join(" ");
      setTimeout(() => {
        win.querySelectorAll(".pu-use").forEach((cb) => cb.addEventListener("change", () => {
          P.use_for = [...win.querySelectorAll(".pu-use:checked")].map((x) => x.value); saveUser(PIPE);
        }));
        win.querySelector(".pu-author")?.addEventListener("change", (e) => { P.author = e.target.value.trim(); saveUser(PIPE); fillPick(); });
        win.querySelector(".pu-tpl")?.addEventListener("change", (e) => {
          for (const [k, q] of Object.entries(USER)) {
            if (q.template && k !== PIPE) { q.template = false; saveUser(k); }
          }
          P.template = e.target.checked; saveUser(PIPE);
        });
      }, 0);
      // The built-in base is stored under the key "builtin"; people read its name, and who made it (12-18 preview review).
      return `<div class="pipe-ih">${esc(PIPE === BUILTIN ? BUILTIN_NAME : PIPE)} <span class="pipe-n">${F.nodes.length} stages · one graph</span></div>
        <div class="pipe-kv"><span>made by</span><b><input class="pu-author" value="${esc(P.author || (PIPE === BUILTIN ? "Nathan Fikes" : ""))}" placeholder="your name" /></b>
          <span>based on</span><b>${esc(P.based_on || "")}</b><span>created</span><b>${esc(P.created || "")}</b></div>
        <div class="pipe-sh">Use it for</div><div class="pipe-use">${use}</div>
        <label class="pipe-tpl"><input type="checkbox" class="pu-tpl" ${P.template ? "checked" : ""}/> ⭐ starting point for new pipelines</label>
        <div class="pipe-does">Subs → <b>Category</b> sends each target down its branch. Drag from a socket to a stage to connect them; click a wire and press Delete to cut it. + Stages adds a stage (right after the selected one). Saved as you go.</div>
        <div class="pipe-does">▶ Test runs it on a small test set and shows the picture (whenever the album is not rendering). ⌨ lists the editor's controls.</div>`
        + `<div class="pipe-does">Your album's photos are rendered with ${esc(BUILTIN_NAME)}.</div>`
        ;
    }
    const f = REC.families[fam];
    return `<div class="pipe-ih">${esc(fam)} <span class="pipe-n">${f.count} targets</span></div>
      <div class="pipe-sh">Family knobs</div><div class="pipe-knobs">${esc(f.knobs.join(" "))}</div>
      <div class="pipe-sh">Targets</div><div class="pipe-members">${f.members.map(esc).join(" · ")}</div>
      <div class="pipe-foot">${esc(REC.source)} · ${esc(REC.generated)}</div>`;
  }

  // the yellow node's panel: what its photo's labels ask of it, and the values other photos were fixed with
  function tuneBlock(n) {
    const a = tuneOf(n.id);
    if (!a) return "";
    const v = (x) => x === null || x === undefined || x === "" ? "—" : esc(String(x));
    const tr = a.map((s) => {
      if (s.flag === "pin") {
        const nm = (f) => f ? esc(String(f).replace(/^Light_/, "").replace(/\.fit$/, "")) : "—";
        return `<tr><td>${esc(s.defect)}</td><td>pin</td><td>${nm(s.current)}</td><td><b>${s.suggest ? nm(s.suggest) : "keep"}</b></td></tr>
          <tr class="pipe-tune-ev"><td colspan="4">today's rule: ${nm(s.today && s.today.best)}${s.today && s.today.why ? " (" + esc(s.today.why) + ")" : ""} ·
            stricter: ${nm(s.strict && s.strict.best)}${s.strict && s.strict.why ? " (" + esc(s.strict.why) + ")" : ""}</td></tr>`;
      }
      if (!s.flag) return `<tr><td>${esc(s.defect)}</td><td colspan="3">${esc(s.note || "")}</td></tr>`;
      const ev = (s.evidence || []).map((e) => `${esc(e.target)} ${v(e.value)}${e.fixed ? " ✓" : ""}`).join(" · ");
      return `<tr><td>${esc(s.defect)}</td><td>${esc(s.flag.replace(/^--/, ""))}</td><td>${v(s.current)}</td>
          <td><b>${s.suggest !== null && s.suggest !== undefined ? v(s.suggest) : esc(s.direction || "—")}</b></td></tr>
        <tr class="pipe-tune-ev"><td colspan="4">${ev ? ev + " (✓ confirmed later)" : esc(s.basis || "")}</td></tr>`;
    }).join("");
    return `<div class="pipe-sh pipe-tune-h">Fine-tune · ${esc(TUNE.name || TUNE.tid)}${LOCKED() ? " · locked: ⧉ copy to change" : ""}</div>
      <table class="pipe-t pipe-tune-t"><tr><th>defect</th><th>setting</th><th>now</th><th>try</th></tr>${tr}</table>`;
  }

  function applyProblem() {
    if (!fam) return;
    const nodes = famData().nodes;
    for (const n of nodes) {
      const hit = problem && n.fixes.includes(problem);
      el[n.id].classList.toggle("hit", !!hit);
      el[n.id].classList.toggle("dim", !!problem && !hit);
      el[n.id].classList.toggle("tune", !!tuneOf(n.id));
    }
    if (sel) select(sel);
  }

  function wire() {
    // The app bar's "🧩 Pipeline Development" opens the editor itself. It used to forward a click to the Dev screen's
    // 🧩 Pipelines button, so the public app (which has no Dev screen) had a button that did nothing (12-18).
    for (const bid of ["pipe-open", "dev-btn"]) {
      const b = document.getElementById(bid);
      if (b) b.addEventListener("click", open);
    }
    // #pipelines[&target=<id>][&view=today]: open the recipe book straight away, on that
    // photo's family and images (owner 2026-11-28: "Open up the APP to show me what PLAN 2
    // pipeline looks like")
    const h = window.location.hash || "";
    if (/(^|[#&])pipelines\b/i.test(h)) {
      const t = (/[#&]target=([a-z0-9_]+)/i.exec(h) || [])[1];

      setTimeout(async () => {
        await open();
        win.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x.dataset.view === VIEW));
        if (t) {
          const f = Object.keys(REC.families).find((k) => Object.values(REC.families[k].member_ids || {}).includes(t));
          if (f) { drawFamily(f); fit(); }
          if (EXPORT) {                  // the images already on disk: never wait on (or start) a remake
            try {
              let r = null;
              if (PIPE_IMG()) {           // the pipeline's own render, when there is one (12-12)
                r = await fetch(`/data/stage_previews_pipe/${pipeSlug(PIPE)}/${encodeURIComponent(t)}/index.json?t=${Date.now()}`, { cache: "no-store" });
                PIPE_HIT = r.ok;
              }
              if (!r || !r.ok) r = await fetch(`/data/${SPD()}/${encodeURIComponent(t)}/index.json?t=${Date.now()}`, { cache: "no-store" });
              if (r.ok) { TGT = t; STG = await r.json(); drawFamily(f || fam, true); }
            } catch (e) { /* drawn without pictures */ }
          } else await setTarget(t);
        } else { drawFamily(fam, true); fit(); }
        if (EXPORT) setTimeout(exportView, 1500);
      }, 600);
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();
  window.openPipelineRecipes = open;
  // Review → Deny → "Open in pipeline to fine-tune" (renders_browser.js): open THAT pipeline on the photo, its advised
  // nodes yellow, the first one selected so its suggestion shows
  window.asipOpenTune = async (tid, pipe) => {
    await open();
    if (pipe && pipe !== PIPE && (pipe === BUILTIN || USER[pipe])) {
      PIPE = pipe; store.set("pipe-sel", PIPE); fillPick(); drawFamily(fam, true); fit();
    }
    TUNE = null;
    try {
      const r = await fetch(`/data/tune_advice.json?t=${Date.now()}`, { cache: "no-store" });
      const all = r.ok ? await r.json() : {};
      const a = (all.targets || {})[tid];
      if (a) TUNE = { tid, name: a.name || tid, nodes: a.nodes || {} };
    } catch (e) { /* opened without advice */ }
    await setTarget(tid);
    applyProblem();
    const first = fam && famData().nodes.find((n) => tuneOf(n.id));
    if (first) select(first.id);
    const msg = win.querySelector(".pipe-load");
    if (msg && !TUNE) msg.textContent += " · no fine-tune advice for this photo yet (Deny makes it)";
  };
})();
