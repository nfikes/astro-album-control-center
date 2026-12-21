/*  Astrophotography Album — service worker.
 *
 *  Strategy:
 *    • Static shell (HTML, CSS, JS, vendored Leaflet, icons, manifest,
 *      data/*.json, photos/*)   →   cache-first
 *        Pre-cached on install so the first home-screen launch works
 *        offline even before the network has had a chance to run.
 *
 *    • Dynamic APIs (/cloud-grid, /horizons-api, /astrometry-solve)
 *      and tile pyramid (/tiles/{z}/{x}/{y}.png)
 *                                  →   stale-while-revalidate
 *        Serve from cache instantly, then refresh the cached entry from
 *        the network in the background. At a dark site, the cached
 *        copy is what you see and there's no failed request to wait on.
 *
 *    • Everything else            →   network-first, fall through to cache
 *
 *  Cache name is versioned. Bumping STATIC_VERSION here forces the next
 *  page load to fetch a fresh shell. Old caches are deleted in activate.
 */
// IMPORTANT: bump STATIC_VERSION whenever app.js / style.css / index.html
// change. The activate handler deletes any cache whose name doesn't match,
// so a bump = fresh shell on next online visit, no kill-and-relaunch.
const STATIC_VERSION  = 'astro-static-v273';   // v273: plan names keep the Seestar's space ("M 81"); v272: SNR planner (owner 12-21)
// v269: Superframes in the sky; no Horizons call before a site is set (owner 12-20)
// v268: plans read the obstruction profile once (owner 12-19)
// v267: the plan books lifetime fields whole (owner 12-19)
// v266: the obstruction dome's stitch list network-first (owner 12-19)
// v263: Settings → Folders (owner 12-18)
// v262: slideshow zooms only after a click, with the wheel (owner 12-18)
// v261: a photographed open cluster is done, never planned (owner 12-18, M 35)
// v260: Customize tab + the day's forecast from the server (12-18)
// v259: Settings -> Location -> Network position (12-18)
// v258: with the baked sky the dome circles only what lies on it, never an album footprint the sky does not show (owner 12-17: circles where no photos are); v257: every object on the dome's own photographed sky gets its circle, not only those inside an album photo (owner 12-17: Monkey Head, Jellyfish); v256: dome frames are picked where the mount's twist keeps them sharp, a frame worth only its sharp part (owner 12-17: smartly choose dome items); v255: a measured transit night plays its video in Science (owner 12-17); v254: each known transit shows its dip, the expected S/N for that night and a sketch of the brightness, noise model calibrated on our own transit nights (owner 12-17); v253: transit times turn published BJD_TDB mid-times into UTC (owner 12-17); v252: alt-az dome frames stay at or under 70 degrees for the whole slot (owner 12-17); v251: plan gaps no target takes (clouds) go to dome frames (owner 12-16); v250: the dome's full-density capture polls the server, never the cache (owner 12-16); v249: every ASIP 3 node has a picture (owner 12-14); v248: a dome frame keeps its slot; v247: dome frames back to back, no holes (owner 12-14); v246: Seestar QR read back from ZWO and listed (owner 12-14); v245: Seestar QR rows on the app's 10-minute grid (owner 12-14); v244: Open in dome needs one press (owner 12-14); v243: the app's dome takes a new bake's sections (owner 12-14); v241: Seestar QR, dome hours in Plan, Collection percentages + Sky dome row, Plan's Sky dome panel; v236: the slide's Open in dome flight, snapshots (owner 12-14)
// v233: saved state missing a field no longer blanks the catalogue (owner 12-13)
// v231: geometric shape defect (owner 12-13)
// v230: colour mottle example is NGC 7293 (owner 12-13)
// v229: glossary gains the star halo defect (owner 12-13)
// v213: every .js/.css network-first -- the editor's own files were
// cache-first, so the owner's browser kept a stale pipeline_nodes.js through every reload (2026-12-12 "I still can't
// attach node pipes"); v212: node movies in the Reference manual + Pipelines (2026-12-12); v207: export draws the editor for the site; v206: Pipelines view shows a user pipeline's own stage images (2026-12-12)
// was   // v204: Inventory IRCUT / LP sub counts, coloured numbers (2026-12-11)
// was   // v202: Collection -> Inventory full screen (2026-12-11)
// was   // v201: Create plan opens full screen, adaptive SNR-gain planner (2026-12-11)
// was   // v185: dual-band HC/OC taps + Tone solve's linear socket (2026-12-10)
const DYNAMIC_VERSION = 'astro-dynamic-v1';

// Match index.html's current cache-buster values. Used for the install-time
// pre-cache list — but the runtime fetch handler is now network-first for
// HTML/CSS/JS so bumps land even without re-installing the SW.
const APP_JS_VER = 241;
const STYLE_CSS_VER = 180;

const STATIC_ASSETS = [
  '/',
  '/index.html',
  `/app.js?v=${APP_JS_VER}`,
  `/style.css?v=${STYLE_CSS_VER}`,
  '/headline.js?v=1',
  '/customize.js?v=6',
  '/transit_planner.js?v=1',
  '/filter_advice.js?v=1',
  '/night_planner.js?v=12',
  '/horizon_trace.js?v=1',
  '/dome_screen.js?v=5',
  '/sky_plan.js?v=8',
  '/seestar_qr.js?v=8',
  '/science_calendar.js?v=2',
  '/science_lab.js?v=1',
  '/pipeline_nodes.js?v=126',
  '/pipeline_nodes.css?v=52',
  '/data/pipeline_recipe.json',
  '/manifest.json',
  '/vendor/leaflet/leaflet.css',
  '/vendor/leaflet/leaflet.js',
  '/vendor/leaflet/images/marker-icon.png',
  '/vendor/leaflet/images/marker-icon-2x.png',
  '/vendor/leaflet/images/marker-shadow.png',
  '/vendor/leaflet/images/layers.png',
  '/vendor/leaflet/images/layers-2x.png',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/icons/icon-maskable-512.png',
  '/icons/apple-touch-icon-180.png',
  '/icons/favicon-32.png',
  '/data/catalog.json',
  '/data/openngc.json',
  '/data/photos.json',
  '/data/photo_callouts.json',
  '/vendor/coastlines.json',
];

// Patterns whose responses go into the rolling dynamic cache (no upper
// limit; the disk is huge, but iOS may evict if storage gets tight).
const DYNAMIC_PATTERNS = [
  /^\/tiles\/\d+\/\d+\/\d+\.png$/,
  /^\/cloud-grid\b/,
  /^\/horizons-api\b/,
  /^\/astrometry-solve\b/,
  /^\/photos\//,
];

// Side-effect endpoints that must go straight to the network — never
// cached, never wrapped in the SW's fetch try/catch. The cache-first
// fallback would otherwise serve a stale 503 ("Offline and no cached
// copy.") on any transient network hiccup and the page would never see
// the real response. Returning early here makes the browser handle the
// request directly with no SW interception.
const NETWORK_ONLY = [
  // The dome's full-density capture: its status poll (owner 2026-12-16). Cached, the first "running" reply came back
  // forever and the dome never said the picture was saved.
  /^\/dome-capture/,
  /^\/rescan\b/,
  /^\/auto-enhance\b/,
  // The headline's storage tile must see the route's live disk_usage and the
  // freshly written cache, never a stale cached response.
  /^\/storage\b/,
  // Recapture flags — read/write from the browser must always hit the
  // server so both the Mac app and the phone PWA see the same set. A
  // cached GET here would show stale ★ badges after a flag toggle.
  /^\/recapture-flags\b/,
  // Stage previews (tools/stage_previews.py) are rewritten by every render: a cached
  // index would hide new targets and new images. Always from the server.
  /^\/data\/stage_previews\//,
  // The on-demand job behind them (start + status poll). Cache-first served the first
  // "running" reply forever: M 31's images were made in 122 s and the recipe book still
  // showed "making stage images… 400 s" (2026-11-26).
  /^\/stage-previews\b/,
  // The Image inspector (2026-12-02): its bin lists change with every Confirm / Deny and every inventory
  // rebuild. Cache-first served the Confirm list from before the album matching existed, so every staged
  // photo read [NEW!] in the app while the server said 41 were [OVERRIDE].
  /^\/renders\b/,
  // Review renders and staged photos are rewritten in place by a re-render (same file name).
  /^\/shipping_review\//,
  // The glossary and the node datasheets are edited as the owner rates.
  /^\/data\/glossary(\.json|_examples\/)/,
  /^\/data\/node_datasheets\.json$/,
  // The Dome screen (dome_screen.js): its code, its map, and thousands of sky sections that a bake replaces.
  /^\/dome\//,
  /^\/data\/\.dome_survey\//,
  // The observed sky (NWS) is the Day Score's live cloud reading; a cached copy freezes it.
  /^\/observed-sky\b/,
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(STATIC_VERSION);
    // addAll is atomic — if any single asset 404s, nothing is cached. The
    // current list is conservative (only paths we know exist). When you add
    // new vendored files, append them here AND bump STATIC_VERSION.
    await cache.addAll(STATIC_ASSETS);
    // Skip the "waiting" phase so the new SW takes over immediately on the
    // next page load (otherwise old SW lingers until all tabs close).
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(
      names
        .filter(n => n !== STATIC_VERSION && n !== DYNAMIC_VERSION)
        .map(n => caches.delete(n))
    );
    // Claim already-open tabs without requiring a reload.
    await self.clients.claim();
  })());
});

function _isDynamic(pathname) {
  return DYNAMIC_PATTERNS.some(r => r.test(pathname));
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  // Skip cross-origin requests entirely. The app itself only talks to its
  // own origin (everything else is proxied through serve.py).
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.method !== 'GET') return;
  // Side-effect endpoints — pass through to the network, no caching,
  // no try/catch wrapping. See NETWORK_ONLY comment for why.
  if (NETWORK_ONLY.some(r => r.test(url.pathname))) return;

  // ── Dynamic: stale-while-revalidate ──────────────────────────────────
  if (_isDynamic(url.pathname)) {
    event.respondWith((async () => {
      const cache = await caches.open(DYNAMIC_VERSION);
      const cached = await cache.match(req);
      // Capture the rejection reason so the 503 body carries an actionable
      // message instead of just "offline". The old `.catch(() => null)` made
      // every SW-side failure look like an offline error, masking quota
      // hits, CORS aborts, TypeError from a transient socket close, etc.
      let netErr = null;
      const networkFetch = fetch(req).then(res => {
        if (res && res.status === 200) cache.put(req, res.clone());
        return res;
      }).catch(err => {
        netErr = err;
        console.warn('[sw] dynamic fetch failed', url.pathname, err && (err.message || err));
        return null;
      });
      // Hand back the cached copy if we have one — much faster than waiting
      // on the network — but kick off a refresh in the background.
      const fresh = cached || (await networkFetch);
      if (fresh) return fresh;
      return new Response(
        JSON.stringify({
          error: netErr ? (netErr.message || String(netErr)) : 'offline',
          path: url.pathname,
          cached: false,
        }),
        { status: 503, headers: { 'Content-Type': 'application/json' } }
      );
    })());
    return;
  }

  // ── HTML / CSS / JS: network-first, cache fallback ───────────────────
  // Versioned assets (?v=N) and the navigation HTML need to refresh as
  // soon as you reload while online — otherwise a CSS bump shipped from
  // the laptop wouldn't reach the phone PWA until you killed and reopened
  // the app. Photos and other binary statics stay cache-first below.
  const isShellAsset =
    req.mode === 'navigate' ||
    url.pathname === '/' ||
    url.pathname === '/index.html' ||
    url.pathname === '/app.js' ||
    url.pathname === '/style.css' ||
    // 2026-12-12: EVERY script and stylesheet of the app (pipeline_nodes.js/.css, renders_browser.js, the planners)
    // -- a cache-first copy outlives every edit until the ?v= is bumped, and nobody remembers to bump it
    (!url.pathname.startsWith('/vendor/') && /\.(js|css)$/.test(url.pathname)) ||
    url.pathname === '/manifest.json' ||
    url.pathname === '/sw.js' ||
    // photos.json is regenerated every time the user runs rescan.py.
    // Cache-first would hide newly added photos until the SW version is
    // bumped AND the page is reloaded twice. Network-first keeps the
    // album in sync with the photos/ folder on every reload, with the
    // cached copy as the offline fallback.
    url.pathname === '/data/photos.json' ||
    // catalog.json changes whenever a new astronomical object is added
    // (e.g. new Sun/Moon subgalleries, curated overrides for miscategorised
    // NGC/IC entries). Same reasoning as photos.json: cache-first would
    // hide those additions until the SW version is bumped AND reloaded
    // twice. Network-first ensures the object list stays fresh.
    url.pathname === '/data/catalog.json' ||
    // photo_options.json and album_inventory.json are the COMMITTED
    // cross-machine capture ledgers. Tonight's Best builds its "already
    // owned" set from photo_options.json, so a cache-first stale copy makes
    // the app keep recommending a target another machine already shot and
    // pushed (e.g. M 11 deposited on the Windows box, pulled here, but the
    // SW still serving the pre-deposit ledger). These change on every
    // deposit — same reasoning as photos.json above — so they must be
    // network-first with the cached copy as the offline fallback.
    url.pathname === '/data/photo_options.json' ||
    url.pathname === '/data/album_inventory.json' ||
    // The headline's captured-hours total is summed from this inventory,
    // rewritten by every deposit. A cache-first copy would freeze the total.
    url.pathname === '/data/filter_inventory.json' ||
    // the crosshair rows are rewritten by run_all.py for each measured
    // target; a cache-first copy would hide a rebuilt overlay until the next
    // shell bump.
    url.pathname.startsWith('/data/science/overlay_') ||
    // the recipe book is regenerated from the code whenever a stage changes
    url.pathname === '/data/pipeline_recipe.json' ||
    // the obstruction dome's stitch list and placements are rebuilt whenever photos are added or placed: a cache-first
    // copy kept the owner on the old 8-photo layout after the 16-photo placement (12-19 "It is not redone it has 8 photos")
    url.pathname.startsWith('/data/horizon_pano/') ||
    // the lifetime fields the night plan books whole (12-19): a cache-first copy would hide a new field
    url.pathname === '/data/lifetime_targets.json';
  if (isShellAsset) {
    event.respondWith((async () => {
      try {
        const res = await fetch(req);
        if (res && res.status === 200) {
          const cache = await caches.open(STATIC_VERSION);
          cache.put(req, res.clone());
        }
        return res;
      } catch (e) {
        const cached = await caches.match(req)
                    || await caches.match('/index.html');
        if (cached) return cached;
        return new Response('Offline and no cached copy.', { status: 503 });
      }
    })());
    return;
  }

  // ── Other statics (icons, photos, vendor, data/*.json): cache-first ──
  event.respondWith((async () => {
    const cached = await caches.match(req);
    if (cached) return cached;
    try {
      const res = await fetch(req);
      if (res && res.status === 200) {
        // Photos go to the rolling dynamic cache so they don't pollute the
        // versioned shell cache; everything else stays in the shell cache.
        const cache = await caches.open(
          url.pathname.startsWith('/photos/') ? DYNAMIC_VERSION : STATIC_VERSION
        );
        cache.put(req, res.clone());
      }
      return res;
    } catch (e) {
      return new Response('Offline and no cached copy.', { status: 503 });
    }
  })());
});

// Allow the page to ask the SW to warm the photo cache after a fresh
// rescan. Browser fires the "photos" event with a list of paths.
self.addEventListener('message', (event) => {
  const data = event.data || {};
  if (data.type === 'precache-photos' && Array.isArray(data.paths)) {
    event.waitUntil((async () => {
      const cache = await caches.open(DYNAMIC_VERSION);
      await Promise.all(data.paths.map(async (p) => {
        try {
          const r = await fetch(p);
          if (r && r.status === 200) await cache.put(p, r.clone());
        } catch (e) { /* ignore */ }
      }));
    })());
  }
});
