/* Planet positions, from THE APP's own ephemeris — not a second copy of it.
 *
 *   node tools/planet_ephem.js Pluto 2026-08-26T04:45:37Z [more pairs…]
 *   node tools/planet_ephem.js --json '[["Pluto","2026-08-26T04:45:37Z"]]'
 *
 * WHY EXTRACT RATHER THAN PORT
 * app.js already carries the JPL low-precision Keplerian elements and the
 * heliocentric-to-geocentric reduction, and the album's Pluto callout was
 * computed with them. A Python re-implementation would be a second source
 * of truth for the same numbers, and the two would drift the first time
 * either was corrected — silently, because nothing compares them.
 *
 * So this pulls the four declarations it needs straight out of app.js and
 * runs them. app.js is a browser script that touches the DOM at load, so it
 * cannot simply be required; what is taken instead is exactly:
 *
 *     DEG, RAD, julianDate, PLANET_ELEMENTS, CERES_ELEMENTS,
 *     heliocentricEcliptic, planetRaDec
 *
 * all of which are pure arithmetic over their arguments. If any of them is
 * renamed or restructured this fails loudly with the name it could not
 * find, which is the right failure: a missing function is obvious, a
 * diverging copy is not.
 */
const fs = require("fs");
const path = require("path");

const APP = path.resolve(__dirname, "..", "web", "app.js");

/* Take one top-level declaration by name, by matching brackets from its
 * opening brace. A regex alone cannot do this: PLANET_ELEMENTS is nested
 * objects and heliocentricEcliptic has braces in its body. */
function declaration(src, kind, name) {
  const head = kind === "function"
    ? new RegExp(`^function\\s+${name}\\s*\\(`, "m")
    : new RegExp(`^const\\s+${name}\\s*=`, "m");
  const m = head.exec(src);
  if (!m) throw new Error(`app.js no longer declares ${name} — `
    + "this helper takes the album's ephemeris from there and must be "
    + "updated with it");
  const start = m.index;
  const open = src.indexOf("{", start);
  if (open < 0) throw new Error(`no body found for ${name}`);
  let depth = 0, inStr = null, esc = false, inLine = false, inBlock = false;
  for (let i = open; i < src.length; i++) {
    const c = src[i], n = src[i + 1];
    if (inLine) { if (c === "\n") inLine = false; continue; }
    if (inBlock) { if (c === "*" && n === "/") { inBlock = false; i++; } continue; }
    if (inStr) {
      if (esc) { esc = false; continue; }
      if (c === "\\") { esc = true; continue; }
      if (c === inStr) inStr = null;
      continue;
    }
    if (c === "/" && n === "/") { inLine = true; i++; continue; }
    if (c === "/" && n === "*") { inBlock = true; i++; continue; }
    if (c === '"' || c === "'" || c === "`") { inStr = c; continue; }
    if (c === "{") depth++;
    else if (c === "}") {
      depth--;
      if (depth === 0) {
        // Include a trailing semicolon for a const declaration.
        const end = src[i + 1] === ";" ? i + 2 : i + 1;
        return src.slice(start, end);
      }
    }
  }
  throw new Error(`unterminated body for ${name}`);
}

function loadEphemeris() {
  const src = fs.readFileSync(APP, "utf8");
  const parts = [
    "const DEG = Math.PI / 180;",
    "const RAD = 180 / Math.PI;",
    declaration(src, "function", "julianDate"),
    declaration(src, "const", "PLANET_ELEMENTS"),
    declaration(src, "const", "CERES_ELEMENTS"),
    declaration(src, "function", "solveKepler"),
    declaration(src, "function", "heliocentricEcliptic"),
    declaration(src, "function", "planetRaDec"),
    "module.exports = { julianDate, planetRaDec, PLANET_ELEMENTS };",
  ];
  const mod = { exports: {} };
  // eslint-disable-next-line no-new-func
  new Function("module", "exports", parts.join("\n\n"))(mod, mod.exports);
  return mod.exports;
}

function main() {
  const eph = loadEphemeris();
  const argv = process.argv.slice(2);
  let pairs;
  if (argv[0] === "--json") {
    pairs = JSON.parse(argv[1] || "[]");
  } else {
    pairs = [];
    for (let i = 0; i + 1 < argv.length; i += 2) pairs.push([argv[i], argv[i + 1]]);
  }
  const out = [];
  for (const [body, when] of pairs) {
    const d = new Date(when);
    if (Number.isNaN(d.getTime())) {
      out.push({ body, when, error: "unreadable time" });
      continue;
    }
    if (!eph.PLANET_ELEMENTS[body] && body !== "Ceres") {
      out.push({ body, when, error: "no elements for this body" });
      continue;
    }
    const jd = eph.julianDate(d);
    const p = eph.planetRaDec(body, jd);
    if (!p) { out.push({ body, when, error: "no position" }); continue; }
    out.push({ body, when, jd, raHours: p.raHours, decDeg: p.decDeg,
               raDeg: p.raHours * 15 });
  }
  process.stdout.write(JSON.stringify(out));
}

main();
