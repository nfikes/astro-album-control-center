// Science mini calendar (owner 2026-12-08: "The science section should have a mini calendar section").
// One compact month grid per month that has data. Each night is coloured by the photometric-night gate
// (tools/science/night_gate.py -> data/science/nights.json): green = clear for every target shot that night,
// teal = clear for some, grey = imaged but not clear. The small number is how many targets were shot.
// Hover a night for its targets; click it to list them with their verdicts. Clicking a target calls
// opts.onTarget(id) so the Science window can switch to it.
//
// Owner 2026-12-08, the Day Score brief: beside each day show the forecast Day Score (last snapshot before
// dusk) and, once subs came back, the measured score ("16 -> 85"). Those come from
// data/day_scores/summary.json (tools/day_score_measure.py + day_score_calibrate.py).
(function () {
  const STYLE = `
.sci-cal { display: flex; flex-wrap: wrap; gap: 14px; margin: 4px 0 10px; }
.sci-cal-month { width: 232px; }
.sci-cal-mh { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; opacity: .7; margin-bottom: 3px; }
.sci-cal-grid { display: grid; grid-template-columns: repeat(7, 30px); gap: 2px; }
.sci-cal-dow { font-size: 9px; opacity: .45; text-align: center; }
.sci-cal-d { position: relative; height: 28px; border-radius: 4px; font-size: 10px; line-height: 12px; text-align: center;
  color: var(--ink-dim, #94a3b8); background: transparent; border: 1px solid transparent; padding: 2px 0 0; font-variant-numeric: tabular-nums; }
.sci-cal-d .dnum { display: block; font-size: 10px; line-height: 12px; }
.sci-cal-d .ds { display: block; font-size: 7px; line-height: 10px; white-space: nowrap; opacity: .92; letter-spacing: -.02em; }
.sci-cal-d.has { cursor: pointer; color: #e2e8f0; }
.sci-cal-d.none { background: rgba(148,163,184,.18); }
.sci-cal-d.some { background: rgba(45,212,191,.35); }
.sci-cal-d.all  { background: rgba(74,222,128,.55); color: #052e16; font-weight: 600; }
.sci-cal-d.sel  { border-color: var(--accent, #60a5fa); }
.sci-cal-d .n { position: absolute; right: 1px; top: -3px; font-size: 7px; opacity: .8; }
.sci-cal-legend { display: flex; gap: 12px; font-size: 10px; opacity: .8; margin: 2px 0 8px; flex-wrap: wrap; }
.sci-cal-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: -1px; }
.sci-cal-sum { font-size: 11px; opacity: .85; margin-bottom: 6px; font-variant-numeric: tabular-nums; }
.sci-cal-score { font-size: 11px; opacity: .95; margin: 2px 0 6px; font-variant-numeric: tabular-nums; }
.sci-cal-day table { width: 100%; max-width: 760px; border-collapse: collapse; font-size: 11px; font-variant-numeric: tabular-nums; }
.sci-cal-day th, .sci-cal-day td { text-align: left; padding: 2px 8px 2px 0; border-bottom: 1px solid rgba(255,255,255,.06); }
.sci-cal-day th { font-size: 9px; text-transform: uppercase; letter-spacing: .06em; opacity: .6; font-weight: 500; }
.sci-cal-day .ok { color: #4ade80; } .sci-cal-day .no { color: #94a3b8; }
.sci-cal-day a { color: inherit; text-decoration: underline dotted; cursor: pointer; }
`;
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const pretty = (id) => String(id).replace(/^(ngc|ic|sh2-?|m|c|tr|ocl)(?=\d)/i, (p) => p.toUpperCase() + " ").replace(/^SH2 /, "Sh2-");

  function ensureStyle() {
    if (document.getElementById("sci-cal-style")) return;
    const s = document.createElement("style"); s.id = "sci-cal-style"; s.textContent = STYLE; document.head.appendChild(s);
  }

  // nights.json -> { "YYYY-MM-DD": [{ id, filter, photometric, reason, subs }] }
  function byDate(nights) {
    const out = {};
    for (const [id, rows] of Object.entries((nights && nights.targets) || {})) {
      for (const [key, r] of Object.entries(rows || {})) {
        const m = /^(\d{4})(\d{2})(\d{2})(?:\s+([A-Z]+))?/.exec(key);
        if (!m) continue;
        const d = `${m[1]}-${m[2]}-${m[3]}`;
        (out[d] = out[d] || []).push({ id, filter: m[4] || "", photometric: !!r.photometric, reason: r.reason || "", subs: r.subs });
      }
    }
    return out;
  }

  function scoreLabel(s) {
    if (s == null || !Number.isFinite(Number(s))) return "";
    const n = Number(s);
    if (!Number.isFinite(n)) return "";
    return n >= 80 ? "Excellent" : n >= 60 ? "Good" : n >= 40 ? "Marginal" : n >= 20 ? "Poor" : "No-go";
  }

  window.renderScienceCalendar = function (el, nights, opts = {}) {
    ensureStyle();
    el.innerHTML = "";
    const days = byDate(nights);
    const ds = (opts.dayScores && opts.dayScores.nights) || {};
    const judgedDates = Object.keys(days).sort();
    const dates = [...new Set([...judgedDates, ...Object.keys(ds)])].sort();
    if (!dates.length) { el.textContent = "No nights judged yet: python tools/science/night_gate.py"; return; }
    const cls = (rows) => rows.every((r) => r.photometric) ? "all" : rows.some((r) => r.photometric) ? "some" : "none";
    const nAll = judgedDates.filter((d) => cls(days[d]) === "all").length;
    const nSome = judgedDates.filter((d) => cls(days[d]) === "some").length;
    const tn = judgedDates.reduce((a, d) => a + days[d].length, 0);
    const tok = judgedDates.reduce((a, d) => a + days[d].filter((r) => r.photometric).length, 0);
    const nScore = Object.keys(ds).length;
    const calN = opts.dayScores && opts.dayScores.calibration
      ? Number(opts.dayScores.calibration.nights_used) : null;
    const sum = document.createElement("div"); sum.className = "sci-cal-sum";
    sum.textContent = `${judgedDates.length} nights · ${nAll} clear for every target · ${nSome} clear for some · `
      + `${tok} of ${tn} target-nights photometric`
      + (nScore ? ` · ${nScore} with a Day Score${calN >= 1 ? ` (calibrated on ${calN} nights)` : ""}` : "");
    el.appendChild(sum);
    const leg = document.createElement("div"); leg.className = "sci-cal-legend";
    leg.innerHTML = `<span><i style="background:rgba(74,222,128,.55)"></i>clear, every target</span>`
      + `<span><i style="background:rgba(45,212,191,.35)"></i>clear, some targets</span>`
      + `<span><i style="background:rgba(148,163,184,.18)"></i>imaged, not clear</span>`
      + `<span style="opacity:.8">16 -> 85: forecast -> measured Day Score</span>`;
    el.appendChild(leg);
    const wrap = document.createElement("div"); wrap.className = "sci-cal"; el.appendChild(wrap);
    const detail = document.createElement("div"); detail.className = "sci-cal-day"; el.appendChild(detail);
    let sel = null;
    const show = (d, btn) => {
      if (sel) sel.classList.remove("sel");
      sel = btn; btn.classList.add("sel");
      const rows = (days[d] || []).slice().sort((a, b) => (b.photometric - a.photometric) || a.id.localeCompare(b.id));
      const s = ds[d];
      let scoreLine = "";
      if (s) {
        const fc = s.forecast == null ? null : s.forecast;
        const ms = s.measured == null ? null : s.measured;
        const fcTxt = fc == null ? ""
          : `forecast <b>${fc}</b>${scoreLabel(fc) ? ` (${scoreLabel(fc)})` : ""}`;
        const msTxt = ms == null ? "no subs measured yet"
          : `measured <b>${ms}</b>${scoreLabel(ms) ? ` (${scoreLabel(ms)})` : ""}`;
        const parts = [];
        if (fcTxt) parts.push(fcTxt);
        if (ms != null) parts.push(msTxt);
        else if (fcTxt) parts.push("no subs measured yet");
        scoreLine = `<div class="sci-cal-score">Day Score: ${parts.join(fcTxt && ms != null ? " -> " : " · ")}`
          + (s.n_subs ? ` · ${s.n_subs} subs over ${s.hours || 0} h` : "")
          + `</div>`;
      }
      const table = rows.length
        ? `<table><tr><th>${d}</th><th>filter</th><th>subs</th><th>photometric</th><th>why</th></tr>${rows.map((r) =>
            `<tr><td><a data-id="${r.id}">${pretty(r.id)}</a></td><td>${r.filter || "—"}</td><td>${r.subs ?? "—"}</td>` +
            `<td class="${r.photometric ? "ok" : "no"}">${r.photometric ? "yes" : "no"}</td><td>${r.reason}</td></tr>`).join("")}</table>`
        : `<div class="sci-cal-day-empty">No night-gate verdict for ${d}.</div>`;
      detail.innerHTML = scoreLine + table;
      detail.querySelectorAll("a[data-id]").forEach((a) => a.addEventListener("click", () => opts.onTarget && opts.onTarget(a.dataset.id)));
    };
    const first = new Date(dates[0] + "T00:00:00"), last = new Date(dates[dates.length - 1] + "T00:00:00");
    for (let y = first.getFullYear(), mo = first.getMonth(); y < last.getFullYear() || (y === last.getFullYear() && mo <= last.getMonth()); mo === 11 ? (y++, mo = 0) : mo++) {
      const box = document.createElement("div"); box.className = "sci-cal-month";
      box.innerHTML = `<div class="sci-cal-mh">${MONTHS[mo]} ${y}</div>`;
      const g = document.createElement("div"); g.className = "sci-cal-grid";
      for (const w of ["M", "T", "W", "T", "F", "S", "S"]) { const c = document.createElement("div"); c.className = "sci-cal-dow"; c.textContent = w; g.appendChild(c); }
      const lead = (new Date(y, mo, 1).getDay() + 6) % 7;
      for (let i = 0; i < lead; i++) g.appendChild(document.createElement("div"));
      const n = new Date(y, mo + 1, 0).getDate();
      for (let day = 1; day <= n; day++) {
        const d = `${y}-${String(mo + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
        const b = document.createElement("button"); b.type = "button"; b.className = "sci-cal-d";
        b.innerHTML = `<span class="dnum">${day}</span>`;
        const rows = days[d], s = ds[d];
        if (rows || s) {
          b.classList.add("has");
          if (rows) b.classList.add(cls(rows)); else b.classList.add("none");
          if (rows) {
            const k = document.createElement("span"); k.className = "n"; k.textContent = rows.length; b.appendChild(k);
          }
          let label = "";
          if (s) {
            label = s.measured != null
              ? (s.forecast == null ? `${s.measured}` : `${s.forecast} -> ${s.measured}`)
              : (s.forecast != null ? `${s.forecast}` : "");
          }
          if (label) {
            const sp = document.createElement("span"); sp.className = "ds"; sp.textContent = label; b.appendChild(sp);
          }
          b.title = [`${d}`,
            ...(rows ? rows.map((r) => `${pretty(r.id)} ${r.filter}: ${r.photometric ? "clear" : r.reason}`)
                    : ["no night-gate verdict"]),
            ...(label ? [`Day Score ${label}${s.measured == null ? " (forecast only)" : ""}`] : []),
          ].join("\n");
          b.addEventListener("click", () => show(d, b));
        } else b.disabled = true;
        g.appendChild(b);
      }
      box.appendChild(g); wrap.appendChild(box);
    }
    const best = judgedDates.filter((d) => cls(days[d]) !== "none").pop()
      || judgedDates[judgedDates.length - 1] || dates[dates.length - 1];
    const bb = [...wrap.querySelectorAll(".sci-cal-d.has")].find((b) => b.title.startsWith(best));
    if (bb) show(best, bb);
  };
})();
