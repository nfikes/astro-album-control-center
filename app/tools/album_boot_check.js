/* Boot THE APP's app.js headlessly and report anything that throws.
 *
 *   node tools/album_boot_check.js [port]
 *
 * WHY THIS EXISTS
 * ---------------
 * `node --check app.js` proves the file parses. It does not prove the album
 * still runs — a renamed element, a missing id, a typo in a handler or a
 * function called before it is defined all parse perfectly and then fail at
 * boot, leaving a blank page with the error only in a console the native
 * WebView2 window does not have.
 *
 * So this stubs enough DOM and fetch to execute the real file, runs main(),
 * and reports every exception. It is the same idea as
 * public_gallery/tests/gallery_harness.js, which exists for the website for
 * the same reason.
 *
 * It needs serve.py running, because app.js fetches its data over HTTP:
 *   python src/serve.py 8801   (then)   node tools/album_boot_check.js 8801
 */
const fs = require("fs");
const path = require("path");

const PORT = process.argv[2] || "8765";
const BASE = `http://127.0.0.1:${PORT}`;
const ROOT = path.resolve(__dirname, "..");

const errors = [];
const warnings = [];

// ── DOM stub ────────────────────────────────────────────────────────
const store = new Map();
function mk(id) {
  const el = {
    id, tagName: "DIV", className: "", hidden: false, disabled: false,
    checked: false, value: "", textContent: "", innerHTML: "", title: "",
    href: "", src: "", complete: true, naturalWidth: 100, naturalHeight: 100,
    width: 100, height: 100, offsetWidth: 100, offsetHeight: 100,
    clientWidth: 800, clientHeight: 600, scrollTop: 0, scrollHeight: 600,
    children: [], attrs: {}, _h: {}, dataset: {},
    style: { setProperty() {}, removeProperty() {}, cssText: "" },
    classList: {
      _s: new Set(),
      add() {}, remove() {}, toggle() {}, contains() { return false; },
    },
    appendChild(c) { this.children.push(c); return c; },
    insertBefore(c) { this.children.push(c); return c; },
    insertAdjacentHTML() {}, removeChild() {}, remove() {}, replaceWith() {},
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k] ?? null; },
    removeAttribute(k) { delete this.attrs[k]; },
    hasAttribute(k) { return k in this.attrs; },
    addEventListener(t, fn) { (this._h[t] = this._h[t] || []).push(fn); },
    removeEventListener() {},
    querySelector(sel) { return document.querySelector(sel); },
    querySelectorAll() { return []; },
    closest() { return null; },
    getBoundingClientRect() {
      return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
    },
    focus() {}, blur() {}, click() {}, scrollIntoView() {},
    getContext() { return null; },
    animate() { return { finished: Promise.resolve(), cancel() {} }; },
  };
  if (id) store.set(id, el);
  return el;
}

global.document = {
  querySelector: (sel) => {
    const m = /^#([\w-]+)/.exec(String(sel));
    if (m) return store.get(m[1]) || mk(m[1]);
    return mk(null);
  },
  getElementById: (id) => store.get(id) || mk(id),
  querySelectorAll: () => [],
  createElement: (t) => { const e = mk(null); e.tagName = String(t).toUpperCase(); return e; },
  createElementNS: (_ns, t) => { const e = mk(null); e.tagName = String(t); return e; },
  createTextNode: () => mk(null),
  addEventListener(t, fn) { if (t === "DOMContentLoaded") global.__boot = fn; },
  removeEventListener() {},
  body: mk("body"),
  documentElement: mk("html"),
  head: mk("head"),
  activeElement: mk(null),
  hidden: false,
  visibilityState: "visible",
  title: "",
  cookie: "",
};
// Pre-create every id index.html declares, so lookups resolve the way they
// would in the browser rather than silently minting a fresh stub.
{
  const html = fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8");
  for (const m of html.matchAll(/id="([\w-]+)"/g)) mk(m[1]);
}

global.window = {
  addEventListener(t, fn) { if (t === "error") global.__onerror = fn; },
  removeEventListener() {},
  location: { href: BASE + "/", hash: "", search: "", reload() {}, replace() {} },
  navigator: { onLine: true, userAgent: "node", geolocation: null,
               serviceWorker: undefined, clipboard: undefined },
  localStorage: null,
  matchMedia: () => ({ matches: false, addEventListener() {}, addListener() {} }),
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  cancelAnimationFrame: (h) => clearTimeout(h),
  setTimeout, clearTimeout, setInterval, clearInterval,
  innerWidth: 1280, innerHeight: 900, devicePixelRatio: 1,
  scrollTo() {}, scrollY: 0, open() { return null; },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  Notification: undefined,
};
global.navigator = global.window.navigator;
global.location = global.window.location;
global.requestAnimationFrame = global.window.requestAnimationFrame;
global.cancelAnimationFrame = global.window.cancelAnimationFrame;
global.matchMedia = global.window.matchMedia;
global.getComputedStyle = global.window.getComputedStyle;
global.Image = class { constructor() { this.width = 0; this.height = 0; }
  set src(v) { this._src = v; } get src() { return this._src; }
  addEventListener() {} };
global.Notification = undefined;
global.IntersectionObserver = class {
  constructor(fn) { this._fn = fn; } observe() {} unobserve() {}
  disconnect() {} takeRecords() { return []; } };
global.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
global.MutationObserver = class { observe() {} disconnect() {} };
global.alert = () => {};
global.confirm = () => false;
global.prompt = () => null;

// localStorage, in memory. The app reads it at module scope.
{
  const mem = new Map();
  global.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => mem.set(k, String(v)),
    removeItem: (k) => mem.delete(k),
    clear: () => mem.clear(),
    key: (i) => [...mem.keys()][i] ?? null,
    get length() { return mem.size; },
  };
  global.window.localStorage = global.localStorage;
}

// ── fetch: real HTTP to the running serve.py ────────────────────────
const http = require("http");
const FETCHED = [];
global.fetch = (url, opts) => new Promise((resolve) => {
  const raw = String(url);
  FETCHED.push(((opts && opts.method) || "GET") + " " + raw);
  // Anything not on our own server is EXTERNAL — JPL, Open-Meteo, the tile
  // CDN. Those are deliberately failed rather than fetched: this check runs
  // offline, at a dark site, and in CI, and an album that cannot boot
  // without the internet is itself the bug worth catching.
  if (/^https?:\/\//i.test(raw) && !raw.startsWith(BASE)) {
    resolve({ ok: false, status: 0,
              json: async () => { throw new Error("offline (boot check)"); },
              text: async () => "" });
    return;
  }
  const full = raw.startsWith("http") ? raw : BASE + (raw.startsWith("/") ? raw : "/" + raw);
  let req;
  try {
    req = http.request(full, { method: (opts && opts.method) || "GET" }, (res) => {
    const chunks = [];
    res.on("data", (c) => chunks.push(c));
    res.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      resolve({
        ok: res.statusCode >= 200 && res.statusCode < 300,
        status: res.statusCode,
        json: async () => JSON.parse(body),
        text: async () => body,
      });
    });
  });
  } catch (e) {
    // A malformed URL must not take the boot down; report it as a failed
    // fetch, which is what the browser does.
    resolve({ ok: false, status: 0,
              json: async () => { throw e; }, text: async () => "" });
    return;
  }
  req.on("error", (e) => resolve({
    ok: false, status: 0,
    json: async () => { throw e; }, text: async () => "",
  }));
  if (opts && opts.body) req.write(opts.body);
  req.end();
});

// ── Run it ──────────────────────────────────────────────────────────
process.on("uncaughtException", (e) => errors.push(`uncaught: ${e.stack || e}`));
process.on("unhandledRejection", (e) => errors.push(`rejection: ${(e && e.stack) || e}`));
const realWarn = console.warn, realError = console.error;
console.warn = (...a) => warnings.push(a.join(" "));
console.error = (...a) => errors.push("console.error: " + a.join(" "));
console.log = () => {};

const src = fs.readFileSync(path.join(ROOT, "web", "app.js"), "utf8");
let loadFailed = null;
try {
  new Function(src).call(global);
} catch (e) {
  loadFailed = e;
}

(async () => {
  if (!loadFailed && typeof global.__boot === "function") {
    try { await global.__boot(); } catch (e) { errors.push(`main(): ${e.stack || e}`); }
  }
  // Let anything scheduled during boot settle.
  await new Promise((r) => setTimeout(r, 2500));

  console.log = realError.bind(console);
  console.warn = realWarn;
  console.error = realError;

  // --system-actions: open the drawer and report what it rendered. This is
  // the "I don't see anything in System Actions" question, answered without
  // a browser.
  if (process.argv.includes("--system-actions")) {
    const btn = store.get("system-btn");
    const list = store.get("sys-list");
    const handlers = (btn && btn._h.click) || [];
    if (handlers.length) {
      try { handlers[0](); } catch (e) { errors.push("opening the drawer: " + e); }
      await new Promise((r) => setTimeout(r, 2000));
    }
    const html = (list && list.innerHTML) || "";
    const rows = [...html.matchAll(/data-stages="([^"]+)"/g)].map((m) => m[1]);
    const names = [...html.matchAll(/class="sys-name">([^<]{0,60})/g)]
      .map((m) => m[1].replace(/<[^>]*>/g, "").trim());
    console.log = realError.bind(console);
    const say = (line) => process.stdout.write(line + "\n");
    say(`system button handlers : ${handlers.length}`);
    say(`sys-list rendered      : ${html.length} bytes`);
    say(`rows                   : ${rows.length}`);
    rows.forEach((r, i) => say(`   [${r}]  ${names[i] || ""}`));
    if (!rows.length) {
      say("RENDERED NOTHING — raw head:");
      say(html.slice(0, 500) || "(empty)");
      // What did /system-actions actually give the app?
      try {
        const r = await global.fetch("/system-actions");
        const j = await r.json();
        say(`/system-actions -> ok=${j.ok} stages=${(j.stages || []).length}`
            + (j.error ? ` error=${j.error}` : ""));
        if ((j.stages || []).length) {
          say("   keys: " + j.stages.map((x) => x.key).join(", "));
        } else {
          say("   raw: " + JSON.stringify(j).slice(0, 300));
        }
      } catch (e) { say("/system-actions threw: " + e); }
      say("any element whose innerHTML holds a stage row:");
      let found = 0;
      for (const [k, el] of store) {
        if (el && typeof el.innerHTML === "string"
            && el.innerHTML.includes("sys-row")) {
          say(`   #${k}: ${el.innerHTML.length} bytes`);
          found++;
        }
      }
      if (!found) say("   (none — render() produced no rows at all)");
      say("fetches made (last 12):");
      for (const f of FETCHED.slice(-12)) say("   > " + f);
      say("errors captured during boot + open:");
      for (const e of errors) say("   ! " + String(e).split("\n").slice(0, 4).join(" | "));
      for (const w of warnings) say("   ~ " + String(w).slice(0, 200));
    }
    process.exit(rows.length ? 0 : 1);
  }

  const out = [];
  out.push("album boot check");
  out.push(`  module evaluated : ${loadFailed ? "FAILED — " + loadFailed.message : "ok"}`);
  out.push(`  DOMContentLoaded : ${global.__boot ? "registered" : "NOT REGISTERED"}`);
  out.push(`  errors           : ${errors.length}`);
  out.push(`  warnings         : ${warnings.length}`);
  for (const e of errors.slice(0, 12)) out.push("    ! " + String(e).split("\n").slice(0, 3).join(" | "));
  for (const w of warnings.slice(0, 8)) out.push("    ~ " + String(w).slice(0, 160));
  process.stdout.write(out.join("\n") + "\n");
  process.exit(loadFailed || errors.length ? 1 : 0);
})();
