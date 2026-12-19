// Which filter a target needs next (owner 2026-12-08: "recommend which targets
// should get which filters based on data. Galaxy is mostly IRCUT with some
// dualband and Nebula are then opposite.").
//
// Plain functions, no DOM: app.js renders them, node can test them.
// The mix by kind is the owner's rule; the data is what was captured per
// filter (data/filter_inventory.json "captured", from the stash names).  The
// next hour goes to the filter furthest below its share of (captured + 1 h).
// A share of 0 (clusters, reflection nebulae, stars) never asks for LP.
const FilterAdvice = (function () {
  "use strict";

  // share of integration by filter, per kind
  const MIX = {
    galaxy:     { IRCUT: 0.8, LP: 0.2 },
    emission:   { IRCUT: 0.2, LP: 0.8 },   // emission, planetary, supernova remnant, cluster + nebula
    mixed:      { IRCUT: 0.5, LP: 0.5 },   // emission/reflection
    reflection: { IRCUT: 1.0, LP: 0.0 },   // reflected starlight: the dual-band filter blocks it
    broadband:  { IRCUT: 1.0, LP: 0.0 },   // clusters, stars, dark nebulae, everything else
  };
  const LABEL = {
    galaxy: "galaxy", emission: "emission nebula", mixed: "emission + reflection nebula",
    reflection: "reflection nebula", broadband: "broadband target",
  };

  /** Kind from the catalogue type text, else the pipeline preset. */
  function kindOf(type, preset) {
    const t = String(type || "").toLowerCase();
    if (/galax/.test(t)) return "galaxy";
    if (/emission\s*\/\s*reflection|reflection\s*\/\s*emission/.test(t)) return "mixed";
    if (/reflection/.test(t)) return "reflection";
    if (/dark/.test(t)) return "broadband";
    if (/emission|planetary|supernova|remnant|h\s*ii|nebula/.test(t)) return "emission";
    if (t) return "broadband";
    const p = String(preset || "").toLowerCase();
    if (p === "galaxy") return "galaxy";
    if (p === "nebula") return "emission";
    return "broadband";
  }

  /**
   * @param {string} type    catalogue type ("Galaxy", "Emission Nebula", ...)
   * @param {object} captured {IRCUT: {hours}, LP: {hours}} (missing = 0)
   * @param {object} [opts]  {preset, stepHours = 1}
   * @returns {{filter, kind, label, mix, hours, want, short}}
   */
  function adviseFilter(type, captured, opts) {
    const o = opts || {};
    const kind = kindOf(type, o.preset);
    const mix = MIX[kind];
    const step = typeof o.stepHours === "number" ? o.stepHours : 1;
    const hours = {}, want = {}, short = {};
    let total = 0;
    for (const f of ["IRCUT", "LP"]) {
      const h = Number((captured && captured[f] && captured[f].hours) || 0);
      hours[f] = h;
      total += h;
    }
    let best = null;
    for (const f of ["IRCUT", "LP"]) {
      want[f] = Math.round(mix[f] * (total + step) * 100) / 100;
      short[f] = Math.round((want[f] - hours[f]) * 100) / 100;
      if (mix[f] > 0 && (best === null || short[f] > short[best] ||
          (short[f] === short[best] && mix[f] > mix[best]))) best = f;
    }
    return { filter: best, kind, label: LABEL[kind], mix, hours, want, short };
  }

  /** One-line tooltip text with the exact values. */
  function describe(a) {
    const pct = f => Math.round(a.mix[f] * 100);
    return `${a.filter} next · ${a.label}: ${pct("IRCUT")}% IRCUT / ${pct("LP")}% LP\n`
         + `captured IRCUT ${a.hours.IRCUT.toFixed(2)} h · LP ${a.hours.LP.toFixed(2)} h\n`
         + `after 1 more hour the mix wants IRCUT ${a.want.IRCUT.toFixed(2)} h · LP ${a.want.LP.toFixed(2)} h`
         + ` (short ${a.short[a.filter].toFixed(2)} h of ${a.filter})`;
  }

  return { adviseFilter, kindOf, describe, MIX };
})();

if (typeof window !== "undefined") window.FilterAdvice = FilterAdvice;
if (typeof module !== "undefined") module.exports = FilterAdvice;
