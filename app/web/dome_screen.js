// Collection -> Dome (owner 2026-12-14: "Add a dome button to the left of the inventory button in the APP", "The dome
// should be served right in the APP itself no going anywhere", "since it is rendered right in the app it can be much
// faster").
//
// The app draws the dome itself: the dome's own markup, style and drawing code (web/dome/) in a frame of its own,
// because its style sheet would restyle the app. The sky's sections are read straight from data/.dome_survey/.
// The frame is made once and kept: closing puts the dome to sleep, opening it again is immediate.
//
// A slide's "Open in dome" flies there (owner 2026-12-14: "The same zoom and zoom out should be the animation in the app",
// "Preloading bar when you click dome on the slide show so it is ready 100% when the animation starts"). The dome draws
// the whole flight, starting with the slide's own picture in the slide's own place (sky_dome.js, pfPrepare); here is
// where that place is measured, the window it shows through, and the bar. Closing it runs the same flight backwards.
//
// Uses app.js's globals: CATALOG, FAMILIES, PHOTOS, ASTAP_CACHE, slideshowState, setStageIdle, stopSlideTimer,
// startSlideTimer, pinSlideshowToPhoto.

const _dome = { panel: null, frame: null, ready: null, stamp: "", deepLinked: false, has: null, warm: false,
                paths: new Map(), views: {}, job: null, cameFrom: null, resume: false };
// The map is written by every site build (publish.build_sky_map); the build's own copy covers the first run.
const DOME_MAPS = ["/data/.dome_survey/sky_map.json"];
const DOME_TILES = "/data/.dome_survey/tiles/";
// A dome bake rewrites the sections and this manifest, not the map (only a site build does): the app takes the sections'
// stamp from here, so a new bake is drawn the next time the dome opens and no cached section from the old one is shown.
const DOME_MANIFEST = DOME_TILES + "manifest.json";

async function domeMapUrl() {
  for (const u of DOME_MAPS) {
    const r = await fetch(u, { method: "HEAD", cache: "no-store" }).catch(() => null);
    if (r && r.ok) {
      const m = await fetch(DOME_MANIFEST, { method: "HEAD", cache: "no-store" }).catch(() => null);
      return { url: u, stamp: u + (r.headers.get("Last-Modified") || "") + "|" + ((m && m.ok && m.headers.get("Last-Modified")) || "") };
    }
  }
  return null;
}

async function wireDomeButton(btn) {
  if (!btn) return;
  btn.addEventListener("click", openDomeScreen);
  if (_dome.has === null) _dome.has = fetch("/dome/sky_dome.js", { method: "HEAD" }).then(r => r.ok).catch(() => false);
  const has = await _dome.has;
  btn.hidden = !has;
  if (has && !_dome.warm) {                                  // made ready while the app is idle: the click only shows it
    _dome.warm = true;
    setTimeout(() => (window.requestIdleCallback || setTimeout)(() => domeFrame().catch(() => {})), 2500);
  }
  if (has && !_dome.deepLinked && /(^|[#&])dome\b/i.test(window.location.hash || "")) {
    _dome.deepLinked = true;
    openDomeScreen();
  }
}

function domePanel() {
  if (_dome.panel) return _dome.panel;
  const el = _dome.panel = document.createElement("section");
  el.className = "inv-panel dome-panel";
  el.hidden = true;
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", "Sky dome");
  el.innerHTML = `<div class="dome-wait"><span class="inv-sub"></span>
    <button type="button" class="inv-close" aria-label="Close">✕</button></div>
    <div class="dome-load" hidden><span></span><i></i></div>`;
  el.querySelector(".inv-close").addEventListener("click", () => leaveDomeScreen());
  document.documentElement.appendChild(el);                  // not in <body>: the app zooms its body to fit the screen
  return el;
}

/* The frame with the dome in it, its map loaded: made on first use, made again when a newer sky was baked. */
async function domeFrame() {
  if (_dome.ready) {
    // Never wait for the server here: it answers one request at a time, and 6 s went by behind a slide's images. A newer
    // sky is looked for on the side and drawn the next time the dome opens.
    // Never while a flight is using the frame: taking it down mid-flight left a dead window ("reading 'matches'").
    domeMapUrl().then(m => { if (m && m.stamp !== _dome.stamp && _dome.panel.hidden && !_dome.job) { _dome.ready = null; domeFrame().catch(() => {}); } });
    return _dome.ready;
  }
  const map = await domeMapUrl();
  if (!map) throw new Error("the sky is not baked yet: System Actions → Build local site makes it");
  if (_dome.ready) return _dome.ready;                       // the click came while the idle one was being made
  _dome.stamp = map.stamp;
  if (_dome.frame) _dome.frame.remove();
  _dome.ready = makeDomeFrame(map.url).catch(e => { _dome.ready = null; throw e; });
  return _dome.ready;
}

async function makeDomeFrame(mapUrl) {
  const [page, map, views, man] = await Promise.all([
    fetch("/dome/overlay.html", { cache: "no-store" }).then(r => r.text()),
    fetch(mapUrl, { cache: "no-store" }).then(r => r.json()),
    fetch("/data/view_index.json", { cache: "no-store" }).then(r => r.json()).then(j => j.byPath || {}).catch(() => ({})),
    fetch(DOME_MANIFEST, { cache: "no-store" }).then(r => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  if (man && man.orders) {                                   // the sections as baked, not as the last site build saw them
    map.tiles = Object.assign(map.tiles || {}, { tile: man.tile, max_order: man.max_order, orders: man.orders,
                                                  made: String(man.made || "").replace(/\D/g, ""),
                                                  hashes: man.hashes || null,   // the build's stamps follow ITS orders
                                                  objects: man.objects || [] });   // what the dome's own frames circle (12-17)
  }
  _dome.views = views;
  _dome.paths = new Map((map.shots || []).map(s => [s.path.replace(/\.\w+$/, ""), s.path]));
  if (!map.tiles) throw new Error("this sky map holds no picture: System Actions → Build local site makes it");
  map.tiles.base = DOME_TILES;
  const overlay = new DOMParser().parseFromString(page, "text/html").getElementById("dome-overlay");
  const frame = _dome.frame = document.createElement("iframe");
  frame.className = "dome-frame";
  frame.title = "Sky dome";
  frame.srcdoc = `<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="/dome/">
    <link rel="stylesheet" href="/dome/dome.css"><style>html,body{margin:0;background:#020308;overflow:hidden}
      #dome-overlay>:not(canvas){transition:opacity .35s}
      #dome-overlay.is-flight>:not(canvas){opacity:0!important;transition-duration:.15s}</style></head>
    <body>${overlay.outerHTML}</body></html>`;
  const loaded = new Promise((ok) => frame.addEventListener("load", ok, { once: true }));
  domePanel().appendChild(frame);
  await loaded;
  const w = frame.contentWindow, d = frame.contentDocument;
  const net = w.fetch.bind(w);
  w.fetch = (u, ...a) => (/(^|\/)data\/sky_map\.json/.test(String(u)) ? Promise.resolve(new w.Response(JSON.stringify(map))) : net(u, ...a));
  w.domePhotoChosen = (p) => domePhotoInApp(p);
  w.domeLeave = domeWantsOut;
  w.domeKeepsCaptures = true;
  // Customize tab (owner 12-18): the dome draws its grid and the outline of your photos in the theme's colours
  const domeTheme = () => {
    const cz = window.Customize, cur = cz ? cz.current().vars : {};
    w.DOME_THEME = cz && (cur["--dome-grid"] || cur["--dome-outline"])
      ? { grid: cz.rgba("--dome-grid"), over: cz.rgba("--dome-outline") } : null;
  };
  domeTheme();
  window.addEventListener("cz-theme-change", domeTheme);
  // A map with no frames of its own (the public app's starter sky) opens on the album's first plate-solved photo.
  const firstSolve = Object.values(typeof ASTAP_CACHE === "object" && ASTAP_CACHE ? ASTAP_CACHE : {})
    .map(e => e && e.result).find(r => r && r.solved && Array.isArray(r.crval));
  if (firstSolve && !(map.shots || []).length) w.domeStart = firstSolve.crval;
  w.domeFullCapture = domeFullCapture;
  // Super targets (owner 12-19): a Capture Mode frame kept for the planner, outlined on the dome (sky_plan.js)
  if (typeof saveSuperTarget === "function") {
    await restoreSuperTargets();
    w.DOME_SUPER = superTargetRegions();
    w.domeSaveSuperTarget = async (job) => {
      const t = await saveSuperTarget(job.region);
      return t.stored && t.stored.ok ? { ok: true, name: t.name } : { ok: false, error: `kept for now, not saved to disk (${(t.stored && t.stored.error) || "?"})` };
    };
    w.domeDeleteSuperTarget = (id) => deleteSuperTarget(id);
  }
  d.getElementById("dome-close").addEventListener("click", domeWantsOut);
  d.addEventListener("skydome:capture", (e) => saveDomeSnapshot(w, e.detail));
  await new Promise((ok, no) => {
    const s = d.createElement("script");
    s.src = "sky_dome.js?v=" + encodeURIComponent(_dome.stamp);
    s.onload = ok;
    s.onerror = () => no(new Error("the dome's code could not be read"));
    d.body.appendChild(s);
  });
  w.SkyDome.setAliases(domeAliases());
  w.SkyDome.setCatalog(domeCatalogue());
  await w.SkyDome.ready();
  // closed by its own ✕ or Esc: the dome hides its overlay
  new MutationObserver(() => { if (_dome.panel.classList.contains("is-ready") && !w.SkyDome.isOpen()) leaveDomeScreen(); })
    .observe(d.getElementById("dome-overlay"), { attributes: true });
  return w;
}

async function openDomeScreen() {
  const el = domePanel(), say = el.querySelector(".dome-wait .inv-sub");
  if (!el.hidden) return;
  _dome.cameFrom = null;
  say.textContent = "Opening the dome…";
  el.classList.remove("is-ready");
  el.hidden = false;
  document.body.classList.add("inv-fullscreen");
  document.addEventListener("keydown", domeScreenKey);
  try {
    const w = await domeFrame();
    if (el.hidden) return;                                   // closed again while it loaded
    await w.SkyDome.open();
    el.classList.add("is-ready");
    _dome.frame.focus();
  } catch (e) {
    say.textContent = `The dome cannot open: ${(e && e.message) || e}`;
  }
}

function domeScreenKey(e) {
  if (e.key !== "Escape") return;
  e.stopPropagation();
  domeWantsOut();
}

// ✕ or Esc: back to the slide it came from, the way it came; opened from the Collection, it just closes.
function domeWantsOut() {
  if (_dome.job) return;
  if (_dome.cameFrom) flyDomeToSlide(_dome.cameFrom);
  else leaveDomeScreen();
}

function leaveDomeScreen() {
  const el = _dome.panel;
  if (!el || el.hidden) return;
  el.hidden = true;
  /* "is-ready" goes too (owner 2026-12-14, the second time: "I have to press "Open in dome" twice"). Left on, the next
   * flight's first change to the dome's overlay looked like "closed by its own ✕" to the watcher in makeDomeFrame (ready,
   * and the dome not open yet), which hid the panel: the flight played unseen and the second press found the dome open. */
  el.classList.remove("is-flight", "is-ready");
  el.style.clipPath = el.style.opacity = "";
  _dome.cameFrom = null;
  document.removeEventListener("keydown", domeScreenKey);
  document.body.classList.remove("inv-fullscreen");
  const sd = _dome.frame && _dome.frame.contentWindow && _dome.frame.contentWindow.SkyDome;
  if (sd && sd.isOpen()) sd.close();
}

// ── The flight between a slide and the sky ──────────────────────────────────────────────────────────────────────────────
const domeFrames = (n) => new Promise(ok => { const f = () => (n-- > 0 ? requestAnimationFrame(f) : ok()); f(); });
const domeStill = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* Where a photo lies: the stack on the dome it was finished from, and its own plate solve. Null: no place on the sky
 * (the Moon, a planet, a photo that was never solved). */
function slideSky(path) {
  const solve = (p) => { const r = (ASTAP_CACHE[p] || {}).result; return r && r.cd && r.crpix && r.image_size ? r : null; };
  const raw = path.replace(/_conditioned(\.\w+)$/, "_raw$1"), wcs = solve(path) || solve(raw);
  let site = null;
  for (const p of [raw, path]) {
    const v = _dome.views[p];
    site = site || (v && _dome.paths.get("photos/" + String(v.objId).replace(/[^A-Za-z0-9]+/g, "") + "_" + v.view)) || null;
  }
  return wcs || site ? { path: site, wcs } : null;
}

// Called for every slide that is painted.
function paintSlideDomeButton(it) {
  const b = document.getElementById("slide-dome");
  if (!b) return;
  if (_dome.has === null) _dome.has = fetch("/dome/sky_dome.js", { method: "HEAD" }).then(r => r.ok).catch(() => false);
  Promise.resolve(_dome.has).then(has => { b.hidden = !has; });
  b.disabled = !slideSky(it.path);
  b.title = b.disabled ? "This photo has no position on the sky" : "Fly to this photo's place on the sky";
}

/* The slide's picture as it stands on the screen: its centre, its size and its turn. */
async function slidePlace() {
  const stage = document.getElementById("slide-stage"), img = stage && stage.querySelector("img.active");
  if (!img || !img.naturalWidth) return null;
  setStageIdle();
  await Promise.all(stage.getAnimations().map(a => a.finished.catch(() => {})));
  const r = img.getBoundingClientRect(), m = new DOMMatrix(getComputedStyle(stage).transform);
  const rotDeg = Math.atan2(m.b, m.a) * 180 / Math.PI, turned = Math.abs(Math.abs(rotDeg % 180) - 90) < 45;
  const W = img.naturalWidth, H = img.naturalHeight, a = stage.parentElement.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const snap = (v) => Math.round(v * dpr) / dpr - v;                           // the browser paints the frame on whole pixels
  return { img, W, H, x: r.left + r.width / 2 + snap(a.left), y: r.top + r.height / 2 + snap(a.top), rotDeg,
           scale: Math.min((turned ? r.height : r.width) / W, (turned ? r.width : r.height) / H) };
}

/* Load all the flight needs. Measured again at the end: a page that was scrolled meanwhile has moved the slide. */
async function loadFlight(w, item, back, say) {
  const at = slideSky(item.path);
  if (!at) throw new Error("this photo has no position on the sky");
  let got = null, was = null;
  for (let i = 0; i < 4; i++) {
    const p = await slidePlace();
    if (!p) throw new Error("the slide has no picture yet");
    if (was && Math.hypot(p.x - was.x, p.y - was.y) < 0.2 && Math.abs(p.scale / was.scale - 1) < 1e-4) return got;
    const fx = getComputedStyle(p.img).filter;
    got = await w.SkyDome.photoFlight.prepare({ key: item.path + fx, path: at.path, wcs: at.wcs, image: p.img, W: p.W, H: p.H, filter: fx,
                                                place: { x: p.x, y: p.y, scale: p.scale, rotDeg: p.rotDeg } }, back, say);
    was = p;
  }
  return got;
}

// Nothing under a flight takes a click. (A class on the page did it, and had the whole album restyled: 0.3 s of stillness.)
function domeShield(on) {
  const el = _dome.shield = _dome.shield || document.documentElement.appendChild(Object.assign(document.createElement("div"), { className: "dome-shield" }));
  el.hidden = !on;
}

function domeClip(c) {
  const el = _dome.panel;
  el.style.clipPath = c && c.e < 1 ? `inset(${c.t}px ${c.r}px ${c.b}px ${c.l}px)` : "";
}

// The bar on the slide (out) or at the foot of the dome (back): how much of the flight is loaded.
function domeLoadBar(host) {
  let el = host.querySelector(":scope > .dome-load");
  if (!el) {
    el = document.createElement("div");
    el.className = "dome-load";
    el.innerHTML = "<span></span><i></i>";
    host.appendChild(el);
  }
  let top = 0;
  const set = (p, text) => {
    top = Math.max(top, p);
    el.hidden = false;
    el.querySelector("span").textContent = text || `Loading the dome… ${Math.round(top * 100)}%`;
    el.querySelector("i").style.width = `${(top * 100).toFixed(1)}%`;
  };
  set.off = () => { el.hidden = true; };
  set.el = el;
  return set;
}

function holdSlides(on) {
  if (on && !slideshowState.paused) { slideshowState.paused = true; stopSlideTimer(); _dome.resume = true; }
  if (!on && _dome.resume) { _dome.resume = false; slideshowState.paused = false; startSlideTimer(); }
}

async function flySlideToDome() {
  if (_dome.job) return;                                                       // pressed again while it loads: it is coming (Esc stops it)
  const item = slideshowState.items[slideshowState.index];
  if (!item || !slideSky(item.path)) return;
  const bar = domeLoadBar(document.getElementById("slide-image-area"));
  const job = _dome.job = { out: true, off: false, stop() { this.off = true; if (this.w) this.w.SkyDome.photoFlight.drop(); } };
  const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); job.stop(); } };
  document.addEventListener("keydown", esc, true);
  holdSlides(true);
  bar(0);
  const el = domePanel();
  el.classList.remove("is-ready");                                             // see leaveDomeScreen
  try {
    const w = job.w = await domeFrame(), over = w.document.getElementById("dome-overlay");
    if (job.off) throw new Error("stopped");
    bar(0.1);
    el.classList.add("is-flight");
    el.style.opacity = "0";
    el.hidden = false;                                                         // laid out at its real size, unseen
    over.classList.add("is-flight");
    // One press is enough (owner 2026-12-14: "It takes two button presses to open the sky dome"): a photo that is still
    // on its way is waited for. It was an error before, and the second press found it loaded.
    const photo = () => { const i = document.querySelector("#slide-stage img.active"); return i && i.complete && i.naturalWidth > 0; };
    for (let t = performance.now(); !photo() && !job.off;) {
      if (performance.now() - t > 60000) throw new Error("this slide's photo did not load");
      bar(0.1, "Loading the photo…");
      await new Promise(r => setTimeout(r, 60));
    }
    if (job.off) throw new Error("stopped");
    await domeFrames(2);
    const got = await loadFlight(w, item, false, (p) => bar(0.1 + 0.9 * p));
    bar(1);
    await new Promise(r => setTimeout(r, 140));
    if (job.off) throw new Error("stopped");
    job.out = false;
    domeShield(true);
    el.classList.add("is-ready");
    const go = (full) => { domeClip(full ? null : got.clip); };
    if (domeStill()) { w.SkyDome.photoFlight.pose(1, 1); go(true); } else go(false);
    await el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 160, fill: "forwards" }).finished;
    el.style.opacity = "";
    el.getAnimations().forEach(a => a.cancel());
    let whole = false;
    await w.SkyDome.photoFlight.go(false, (c) => {
      domeClip(c);
      if (!c && !whole) { whole = true; document.body.classList.add("inv-fullscreen"); }
    });
    bar.off();
    over.classList.remove("is-flight");
    el.classList.remove("is-flight");
    _dome.cameFrom = { path: item.path, objId: item.objId };
    document.addEventListener("keydown", domeScreenKey);
    _dome.frame.focus();
  } catch (e) {
    const off = job.off;
    if (job.w) { job.w.SkyDome.close(); job.w.document.getElementById("dome-overlay").classList.remove("is-flight"); }
    leaveDomeScreen();
    holdSlides(false);
    if (off) bar.off();
    else { bar(0, `The dome cannot open: ${(e && e.message) || e}`); setTimeout(bar.off, 6000); }
  } finally {
    document.removeEventListener("keydown", esc, true);
    domeShield(false);
    _dome.job = null;
  }
}

/* Back to a slide: the one it came from, or the photo chosen in the dome. The slide is put in place behind the dome and
 * everything loaded before the sky starts to move. */
async function flyDomeToSlide(hit) {
  if (_dome.job) return;
  const el = _dome.panel, w = _dome.frame.contentWindow, over = w.document.getElementById("dome-overlay");
  const bar = domeLoadBar(el);
  bar.off();
  const t0 = performance.now(), job = _dome.job = { out: false };
  const say = (p) => { if (performance.now() - t0 > 250) bar(p, `Loading… ${Math.round(p * 100)}%`); };
  try {
    el.classList.add("is-flight");                                             // keeps its size when the scroll bar is back
    document.body.classList.remove("inv-fullscreen");
    const now = slideshowState.items[slideshowState.index];
    if (!now || now.path !== hit.path) {
      _dome.resume = false;
      pinSlideshowToPhoto(hit.path, hit.objId);
      document.getElementById("slideshow").scrollIntoView({ behavior: "instant", block: "start" });
    }
    const item = slideshowState.items[slideshowState.index];
    const shown = () => { const i = document.querySelector("#slide-stage img.active"); return i && i.getAttribute("src") === item.path && i.complete && i.naturalWidth; };
    for (let i = 0; i < 300 && !shown(); i++) await new Promise(r => setTimeout(r, 30));
    if (!slideSky(item.path)) return;                                          // nothing to fly to: it just closes
    await loadFlight(w, item, true, say);
    bar.off();
    domeShield(true);
    over.classList.add("is-flight");
    if (!domeStill()) await w.SkyDome.photoFlight.go(true, domeClip);
    await el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 180, fill: "forwards" }).finished;
  } catch (e) {
    console.warn("[dome] no flight back:", e);
  } finally {
    bar.off();
    leaveDomeScreen();
    el.getAnimations().forEach(a => a.cancel());
    over.classList.remove("is-flight");
    domeShield(false);
    holdSlides(false);
    _dome.job = null;
  }
}

// The second click on a photo in the dome: into it, and it is on the app's own slide.
async function domePhotoInApp(sitePath) {
  const hit = await appPhotoForSite(sitePath);
  if (hit) flyDomeToSlide(hit);
}

/* A snapshot taken in the dome is a file in the app's own snapshots folder, which opens with it selected (owner
 * 2026-12-14). The dome stays open. */
async function saveDomeSnapshot(w, rec) {
  const r = await fetch("/dome-snapshot?name=" + encodeURIComponent(rec.name), { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: rec.blob })
    .then(x => x.json()).catch(e => ({ ok: false, error: String((e && e.message) || e) }));
  w.SkyDome.say(r.ok ? `Saved: ${r.file}` : `Not saved: ${r.error}`, !r.ok);
}

/* A custom frame drawn by the app itself at the telescope's own pixel density (owner 2026-12-16: "a crisp massive
 * image"; tools/dome_capture.py through serve.py /dome-capture). `say` shows the progress in the dome. */
async function domeFullCapture(job, say) {
  const r = await fetch("/dome-capture", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(job) })
    .then(x => x.json()).catch(e => ({ ok: false, error: String((e && e.message) || e) }));
  if (!r.ok) return r;
  for (let miss = 0; miss < 30;) {
    await new Promise(ok => setTimeout(ok, 600));
    const s = await fetch("/dome-capture-status", { cache: "no-store" }).then(x => x.json()).catch(() => null);
    if (!s || s.id !== r.id) { miss++; continue; }
    miss = 0;
    if (s.state === "running") { say(`${s.step || "drawing…"} — ${Math.round(s.pct || 0)}%`); continue; }
    if (s.state === "done") return { ok: true, ...s.result };
    return { ok: false, error: s.error || s.state };
  }
  return { ok: false, error: "the app stopped answering while the capture was drawn" };
}

/* The map names a photo photos/<Object>_<view number>.jpg (publish.build_rename_map, numbers from data/view_index.json).
 * The dome holds the stacks, so the finished photo of the same night is the one to show. */
async function appPhotoForSite(sitePath) {
  const m = /^photos\/(.+)_(\d+)\.\w+$/.exec(String(sitePath || ""));
  if (!m) return null;
  const views = await fetch("/data/view_index.json", { cache: "no-store" }).then(r => r.json()).then(j => j.byPath || {}).catch(() => ({}));
  const raw = Object.keys(views).find(p => Number(views[p].view) === Number(m[2])
    && String(views[p].objId).replace(/[^A-Za-z0-9]+/g, "") === m[1]);
  if (!raw) return null;
  const done = raw.replace(/_raw(\.\w+)$/, "_conditioned$1");
  return { objId: views[raw].objId, path: views[done] ? done : raw };
}

// What the dome's search understands: every name of an object, and a family's title for each of its members.
function domeAliases() {
  const m = {};
  for (const o of CATALOG.objects || []) {
    const a = [o.name !== o.id ? o.name : "", ...(o.aliases || [])].filter(Boolean);
    if (a.length) m[o.id] = a;
  }
  for (const f of Object.values(FAMILIES.families || {})) {
    for (const id of (f && f.title && f.members) || []) (m[id] = m[id] || []).push(f.title);
  }
  return m;
}

/* The circles: the website's rules (gallery.js openDome). Catalogue positions are in hours, the dome wants degrees. A
 * Messier entry takes its size from its NGC twin and stands for both; stars, constellations and regions get none. */
function domeCatalogue() {
  const skipType = /^(star|constellation)/i, ngc = /^(NGC|IC)/i;
  const skipCat = /^(constellation|region|solar system|field|stars?|variable star)$/i;
  const key = (s) => String(s || "").replace(/\s+/g, "").toUpperCase();
  const all = (CATALOG.objects || []).filter(o => !o.computeAtRuntime && typeof o.ra === "number" && typeof o.dec === "number"
    && !skipType.test(String(o.type || "")) && !skipCat.test(String(o.catalog || "")));
  const twins = new Map(all.filter(o => ngc.test(o.id) && Number(o.majAxisArcmin) > 0).map(o => [key(o.id), o]));
  const claimed = new Set(), rows = [];
  const add = (o, maj) => {
    const r = (maj > 0 ? maj / 2 : 1) / 60;
    if (r <= 5) rows.push({ id: o.id, n: o.name || o.id, ra: o.ra * 15, dec: o.dec, r, t: String(o.type || ""),
                            m: typeof o.magnitude === "number" ? o.magnitude : null, sized: maj > 0 });
  };
  for (const o of all.filter(x => !ngc.test(x.id))) {
    let maj = Number(o.size_arcmin || o.majAxisArcmin || 0);
    for (const a of o.aliases || []) {
      const t = twins.get(key(a));
      if (!t) continue;
      claimed.add(key(t.id));
      if (!(maj > 0)) maj = Number(t.majAxisArcmin || 0);
    }
    add(o, maj);
  }
  for (const o of all.filter(x => ngc.test(x.id) && !claimed.has(key(x.id)))) add(o, Number(o.size_arcmin || o.majAxisArcmin || 0));
  return rows;
}
