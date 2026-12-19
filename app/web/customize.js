/* Customize (owner 2026-12-18): "Both apps public and private should have a customization tab with all sorts of
 * customization properties to make their app feel at home for people who like themes." -- "The customization
 * customized virtually everything." -- "make sure it can reach everything from loading bars, to text format, to cloud
 * color, to the color of photographed card outlines."
 *
 * Every property is a CSS custom property (or an attribute on <html>) that style.css already reads with today's
 * value as its fallback, so an empty theme is exactly the app as it was. Canvas and WebGL parts (the cloud map, the
 * sky dome) read the same properties when they draw. Loaded in <head>, before the page paints, so a saved theme shows
 * from the first frame; app.js calls Customize.init() once its state is loaded and builds the Settings tab.
 * Album UI preferences: dropdowns and exact values, no sliders, no prose. */
(function () {
  "use strict";
  const STATE_KEY = "astro.state.v1";          // app.js STATE_KEY: the theme rides in the saved state

  const FONTS = [
    ["system", "System", '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif'],
    ["segoe", "Segoe UI", '"Segoe UI", Tahoma, sans-serif'],
    ["helvetica", "Helvetica", '"Helvetica Neue", Helvetica, Arial, sans-serif'],
    ["verdana", "Verdana", "Verdana, Geneva, sans-serif"],
    ["trebuchet", "Trebuchet", '"Trebuchet MS", sans-serif'],
    ["rounded", "Rounded", 'ui-rounded, "SF Pro Rounded", "Segoe UI", sans-serif'],
    ["georgia", "Georgia (serif)", 'Georgia, "Times New Roman", serif'],
    ["mono", "Monospace", 'ui-monospace, Consolas, "SF Mono", Menlo, monospace'],
  ];
  const MONO = [
    ["system", "System mono", 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace'],
    ["consolas", "Consolas", "Consolas, monospace"],
    ["courier", "Courier New", '"Courier New", Courier, monospace'],
    ["menlo", "Menlo", "Menlo, Monaco, monospace"],
  ];
  const px = (list) => list.map((n) => [String(n), `${n} px`, `${n}px`]);
  const sel = (list) => list.map((v) => [String(v), String(v), String(v)]);

  // [key, label, type, default, options]. key "--x" = CSS property; "data-x" = attribute on <html>.
  // type: "color" (#rrggbb or #rrggbbaa), "select" (options [value, label, css]).
  const GROUPS = [
    ["Colours", [
      ["--bg", "Background", "color", "#0a0d1a"],
      ["--bg-2", "Panels", "color", "#11162a"],
      ["--bg-3", "Raised panels, inputs", "color", "#1a2140"],
      ["--card", "Cards", "color", "#131830"],
      ["--card-hover", "Cards, hovered", "color", "#182040"],
      ["--line", "Lines, borders", "color", "#232a4a"],
      ["--accent", "Accent", "color", "#7aa2ff"],
      ["--accent-2", "Second accent", "color", "#b794f6"],
      ["--excellent", "Excellent", "color", "#22d3ee"],
      ["--good", "Good", "color", "#4ade80"],
      ["--warn", "Warning", "color", "#facc15"],
      ["--bad", "Bad", "color", "#f87171"],
    ]],
    ["Text", [
      ["--ink", "Text", "color", "#e7ecff"],
      ["--ink-dim", "Secondary text", "color", "#9aa3c7"],
      ["--ink-mute", "Faint text", "color", "#8892bf"],
      ["--font-ui", "Typeface", "select", "system", FONTS],
      ["--font-mono", "Numbers, code", "select", "system", MONO],
      ["--font-weight", "Weight", "select", "400", sel([300, 400, 500, 600])],
      ["--line-height", "Line height", "select", "normal", [["normal", "Normal", "normal"], ...sel([1.2, 1.35, 1.5, 1.7])]],
      ["--letter-spacing", "Letter spacing", "select", "normal",
        [["normal", "Normal", "normal"], ...[-0.3, 0.3, 0.6, 1].map((n) => [String(n), `${n} px`, `${n}px`])]],
      ["data-title-case", "Titles", "select", "", [["", "As designed", ""], ["none", "As written", "none"],
        ["uppercase", "UPPERCASE", "uppercase"], ["capitalize", "Capitalized", "capitalize"]]],
    ]],
    ["Loading bars", [
      ["--bar-run-a", "Running, start", "color", "#22d3eed9"],
      ["--bar-run-b", "Running, end", "color", "#a5e9faf2"],
      ["--bar-done-a", "Done, start", "color", "#4ade80d9"],
      ["--bar-done-b", "Done, end", "color", "#86efacf2"],
      ["--bar-fail-a", "Failed, start", "color", "#f87171e6"],
      ["--bar-fail-b", "Failed, end", "color", "#fca5a5f2"],
      ["--bar-track", "Track", "color", "#ffffff0d"],
      ["--bar-height", "Height", "select", "4", px([2, 3, 4, 6, 8, 10])],
      ["--bar-radius", "Corners", "select", "2", px([0, 2, 4, 6])],
      ["--fetch-bar", "Fetching sweep", "color", ""],
      ["--slide-bar-a", "Slideshow, start", "color", "#22c55e"],
      ["--slide-bar-b", "Slideshow, end", "color", "#4ade80"],
    ]],
    ["Cards", [
      ["--card-photo-outline", "Photographed outline", "color", "#b794f673"],
      ["--card-photo-glow", "Photographed inner glow", "color", "#b794f626"],
      ["--card-visible-outline", "Visible tonight outline", "color", "#4ade8059"],
      ["--card-elsewhere-outline", "Captured elsewhere outline", "color", "#facc154d"],
      ["--card-hover-outline", "Hovered outline", "color", "#7aa2ff66"],
      ["--card-outline-width", "Outline width", "select", "1", px([1, 2, 3])],
      ["--card-radius", "Corners", "select", "12", px([0, 4, 8, 12, 16, 22])],
    ]],
    ["Cloud map", [
      ["--cloud-0", "Clear (0%)", "color", "#4ade80"],
      ["--cloud-25", "25% cloud", "color", "#b4de50"],
      ["--cloud-50", "50% cloud", "color", "#facc15"],
      ["--cloud-75", "75% cloud", "color", "#fb923c"],
      ["--cloud-100", "Overcast (100%)", "color", "#f87171"],
      ["--cloud-opacity", "Strongest wash", "select", "42",
        [20, 30, 42, 55, 70, 85].map((n) => [String(n), `${n}%`, String(n)])],
    ]],
    ["Status dots, weather", [
      ["--status-ok", "OK / fresh", "color", "#4ade80f2"],
      ["--status-warn", "Stale", "color", "#facc15f2"],
      ["--status-bad", "Failed", "color", "#f87171f2"],
      ["--status-mute", "Idle", "color", "#94a3b8b3"],
    ]],
    ["Sky dome", [
      ["--dome-outline", "Your photos' outline", "color", "#ffeb0df2"],
      ["--dome-grid", "Grid lines", "color", "#4d618557"],
    ]],
    ["Whole app", [
      ["--control-radius", "Button and field corners", "select", "", [["", "As designed", ""], ...px([0, 3, 6, 10, 16])]],
      ["--selection", "Selected text", "color", ""],
      ["--focus-ring", "Keyboard focus ring", "color", ""],
      ["--scroll-thumb", "Scrollbar", "color", ""],
      ["--scroll-track", "Scrollbar track", "color", ""],
      ["data-bg-texture", "Background", "select", "", [["", "Plain", ""], ["stars", "Faint stars", "stars"],
        ["glow", "Horizon glow", "glow"]]],
      ["data-photo-tint", "Photos", "select", "", [["", "True colour", ""], ["dim", "Dimmed", "dim"],
        ["red", "Red (night vision)", "red"]]],
      ["data-motion", "Animation", "select", "", [["", "Normal", ""], ["reduced", "Reduced", "reduced"],
        ["off", "Off", "off"]]],
    ]],
  ];
  const PROPS = {};
  GROUPS.forEach(([g, list]) => list.forEach(([key, label, type, def, opts]) => {
    PROPS[key] = { key, label, type, def, opts, group: g };
  }));

  // Presets: overrides of the defaults above. All dark: the app's overlays are drawn for a dark sky.
  const red = (a) => ({ "--bar-run-a": "#ff3b3bd9", "--bar-run-b": "#ff7a7af2", "--bar-done-a": "#c42020d9",
    "--bar-done-b": "#ff5c5cf2", "--bar-fail-a": "#7a0000e6", "--bar-fail-b": "#b31b1bf2", ...a });
  const PRESETS = [
    ["default", "Default", {}],
    ["midnight", "Midnight black", { "--bg": "#000000", "--bg-2": "#07080d", "--bg-3": "#10121a", "--card": "#0a0b12",
      "--card-hover": "#121420", "--line": "#1c1f2b" }],
    ["nightvision", "Night vision (red)", red({ "--bg": "#000000", "--bg-2": "#0a0000", "--bg-3": "#160404",
      "--card": "#0d0101", "--card-hover": "#1a0505", "--line": "#3a0b0b", "--ink": "#ff5050", "--ink-dim": "#cc3d3d",
      "--ink-mute": "#a83232", "--accent": "#ff3b3b", "--accent-2": "#d92b2b", "--excellent": "#ff7070",
      "--good": "#ff5c5c", "--warn": "#e04848", "--bad": "#a31f1f", "--bar-track": "#ff00000f",
      "--fetch-bar": "#ff3b3b", "--slide-bar-a": "#b31b1b", "--slide-bar-b": "#ff4d4d",
      "--card-photo-outline": "#ff3b3b80", "--card-photo-glow": "#ff3b3b26", "--card-visible-outline": "#c4202066",
      "--card-elsewhere-outline": "#8a1a1a66", "--card-hover-outline": "#ff5c5c80",
      "--cloud-0": "#3d0000", "--cloud-25": "#6b0a0a", "--cloud-50": "#a31515", "--cloud-75": "#d62424",
      "--cloud-100": "#ff4040", "--status-ok": "#ff5c5cf2", "--status-warn": "#c43c3cf2", "--status-bad": "#7a1010f2",
      "--status-mute": "#6b2a2ab3", "--dome-outline": "#ff3b3bf2", "--dome-grid": "#a3262657",
      "--selection": "#ff3b3b55", "--focus-ring": "#ff3b3b", "--scroll-thumb": "#5c1010", "--scroll-track": "#0a0000",
      "data-photo-tint": "red" })],
    ["nebula", "Nebula", { "--bg": "#0d0816", "--bg-2": "#160e24", "--bg-3": "#22163a", "--card": "#180f28",
      "--card-hover": "#221538", "--line": "#33224f", "--accent": "#c084fc", "--accent-2": "#f472b6",
      "--ink": "#f3ebff", "--ink-dim": "#bba8d8", "--ink-mute": "#a08cc2", "--bar-run-a": "#c084fcd9",
      "--bar-run-b": "#f0abfcf2", "--card-photo-outline": "#f472b680", "--card-photo-glow": "#f472b626",
      "data-bg-texture": "stars" }],
    ["ocean", "Deep ocean", { "--bg": "#03111a", "--bg-2": "#061a26", "--bg-3": "#0b2a3b", "--card": "#072030",
      "--card-hover": "#0b2c40", "--line": "#12384d", "--accent": "#38bdf8", "--accent-2": "#2dd4bf",
      "--ink": "#e2f5ff", "--ink-dim": "#98c2d8", "--ink-mute": "#7fa9c0", "--card-photo-outline": "#2dd4bf80",
      "--card-photo-glow": "#2dd4bf26", "data-bg-texture": "glow" }],
    ["ember", "Ember", { "--bg": "#140a06", "--bg-2": "#1e110a", "--bg-3": "#2c1a10", "--card": "#20130b",
      "--card-hover": "#2a190e", "--line": "#3d2616", "--accent": "#fb923c", "--accent-2": "#f59e0b",
      "--ink": "#fff2e8", "--ink-dim": "#d8bba3", "--ink-mute": "#c09f86", "--bar-run-a": "#fb923cd9",
      "--bar-run-b": "#fde68af2", "--card-photo-outline": "#f59e0b80", "--card-photo-glow": "#f59e0b26" }],
    ["forest", "Forest", { "--bg": "#07120c", "--bg-2": "#0c1c13", "--bg-3": "#142a1d", "--card": "#0e2016",
      "--card-hover": "#132a1d", "--line": "#1d3a29", "--accent": "#4ade80", "--accent-2": "#a3e635",
      "--ink": "#e9fff1", "--ink-dim": "#a5cbb2", "--ink-mute": "#88af97", "--card-photo-outline": "#a3e63580",
      "--card-photo-glow": "#a3e63526" }],
    ["contrast", "High contrast", { "--bg": "#000000", "--bg-2": "#000000", "--bg-3": "#141414", "--card": "#000000",
      "--card-hover": "#1a1a1a", "--line": "#bfbfbf", "--ink": "#ffffff", "--ink-dim": "#f0f0f0", "--ink-mute": "#d6d6d6",
      "--accent": "#ffff00", "--accent-2": "#00ffff", "--card-outline-width": "2", "--card-photo-outline": "#00ffff",
      "--card-photo-glow": "#00ffff40", "--focus-ring": "#ffff00", "data-motion": "reduced" }],
  ];

  const HEX = /^#[0-9a-f]{6}([0-9a-f]{2})?$/i;
  function valid(key, v) {
    const p = PROPS[key];
    if (!p || typeof v !== "string") return false;
    if (p.type === "color") return v === "" || HEX.test(v);
    return p.opts.some(([val]) => val === v);
  }
  // Only known keys with valid values survive: a pasted theme can never inject CSS.
  function clean(t) {
    const out = { preset: "custom", vars: {} };
    if (t && typeof t === "object") {
      for (const [k, v] of Object.entries(t.vars || {})) if (valid(k, v)) out.vars[k] = v;
      if (PRESETS.some(([k]) => k === t.preset)) out.preset = t.preset;
    }
    if (out.preset === "custom" && !Object.keys(out.vars).length) out.preset = "default";   // nothing set = the design
    return out;
  }
  function cssValue(p, v) {
    if (p.type === "select") { const o = p.opts.find(([val]) => val === v); return o ? o[2] : ""; }
    return v;
  }
  const alpha = (hex, a2) => (HEX.test(hex) ? hex.slice(0, 7) + a2 : hex);

  let current = { preset: "default", vars: {} };
  function apply(theme) {
    current = clean(theme || {});
    const root = document.documentElement;
    for (const p of Object.values(PROPS)) {
      const v = current.vars[p.key];
      const on = v !== undefined && v !== "" && v !== p.def;
      if (p.key.startsWith("--")) {
        if (on) root.style.setProperty(p.key, cssValue(p, v)); else root.style.removeProperty(p.key);
      } else if (on) root.setAttribute(p.key, cssValue(p, v)); else root.removeAttribute(p.key);
    }
    // the status tints follow their dots at 18%; optional parts switch on only when set
    for (const s of ["ok", "warn", "bad"]) {
      const v = current.vars[`--status-${s}`];
      if (v && HEX.test(v)) root.style.setProperty(`--status-${s}-bg`, alpha(v, "2e"));
      else root.style.removeProperty(`--status-${s}-bg`);
    }
    for (const k of ["control-radius", "selection", "focus-ring", "scroll-thumb"]) {
      root.classList.toggle(`cz-${k}`, !!current.vars[`--${k}`]);
    }
    // the scrollbar rule draws thumb AND track: either one set switches it on (a track alone did nothing, found 12-18)
    if (current.vars["--scroll-track"]) root.classList.add("cz-scroll-thumb");
    root.classList.toggle("cz-text", ["--font-weight", "--line-height", "--letter-spacing"]
      .some((k) => current.vars[k] && current.vars[k] !== PROPS[k].def));
    window.dispatchEvent(new CustomEvent("cz-theme-change"));
  }

  // what a canvas or WebGL painter should use now: the live value, or the default
  function value(key) {
    const v = current.vars[key];
    return v !== undefined && v !== "" ? v : (PROPS[key] ? PROPS[key].def : "");
  }
  function rgba(key) {                                   // [r, g, b, a] 0..1
    const v = value(key);
    if (!HEX.test(v)) return null;
    const n = (i) => parseInt(v.slice(i, i + 2), 16) / 255;
    return [n(1), n(3), n(5), v.length === 9 ? n(7) : 1];
  }

  // ---------------------------------------------------------------- Settings tab
  let hooks = { get: () => current, set: () => {} };
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }
  function row(p) {
    const v = current.vars[p.key] ?? p.def;
    if (p.type === "select") {
      return `<label class="settings-row cz-row" data-key="${p.key}"><span class="settings-row-label">${numTag(p.key)}${esc(p.label)}</span>
        <span class="settings-row-control"><select data-cz="${p.key}">${p.opts.map(([val, lab]) =>
          `<option value="${esc(val)}"${val === v ? " selected" : ""}>${esc(lab)}</option>`).join("")}</select></span></label>`;
    }
    const hex = HEX.test(v) ? v.slice(0, 7) : "#000000";
    const a = HEX.test(v) && v.length === 9 ? Math.round(parseInt(v.slice(7), 16) / 2.55) : 100;
    return `<label class="settings-row cz-row" data-key="${p.key}"><span class="settings-row-label">${numTag(p.key)}${esc(p.label)}</span>
      <span class="settings-row-control cz-color">
        <input type="color" data-cz="${p.key}" data-part="rgb" value="${hex}"${v ? "" : " class=\"cz-unset\""} />
        <input type="text" data-cz="${p.key}" data-part="hex" value="${esc(v ? v.slice(0, 7) : "")}"
          placeholder="${v ? "" : "as designed"}" maxlength="7" spellcheck="false" />
        <input type="number" data-cz="${p.key}" data-part="a" value="${a}" min="0" max="100" step="1" title="Opacity %" />%
      </span></label>`;
  }
  function render() {
    const host = document.getElementById("customize-panel");
    if (!host) return;
    if (cp) { cp.el.remove(); cp = null; }
    const pre = PRESETS.find(([k]) => k === current.preset);
    host.innerHTML = `<div class="cz-controls">
      <div class="cz-top">
        <label class="settings-row"><span class="settings-row-label">Theme</span>
          <span class="settings-row-control"><select id="cz-preset">
            ${PRESETS.map(([k, lab]) => `<option value="${k}"${k === current.preset ? " selected" : ""}>${esc(lab)}</option>`).join("")}
            <option value="custom"${pre ? "" : " selected"}>Custom</option></select>
            <button type="button" class="btn" id="cz-reset">Reset all</button>
            <button type="button" class="btn" id="cz-copy">Copy theme</button>
            <button type="button" class="btn" id="cz-paste">Use pasted theme</button></span></label>
        <textarea id="cz-code" class="cz-code" rows="2" spellcheck="false" placeholder="theme code"></textarea>
        <div class="settings-help" id="cz-status"></div>
      </div>
      ${GROUPS.map(([g, list]) => `<div class="cz-group"><div class="cz-group-title">${esc(g)}</div>
        ${list.map(([k]) => row(PROPS[k])).join("")}</div>`).join("")}</div>
      ${previewHTML()}`;
    fillNumbers(host);
    paintPreview();
  }

  // ---------------------------------------------------------------- previews (owner 12-18: "preview images to the
  // right with stand in text so that users can customize what is seen in those boxes"). Built from the app's own
  // classes (.card, .sys-row, [data-fetching], .btn), so they show exactly what the theme does; the cloud map, the dome
  // and the photo are painted with the same values the app paints with. Stand-in text is editable and kept per device.
  const PV_KEY = "astro.czPreviewText";
  const PV_DEFAULT = {
    id: "M 31", name: "Andromeda Galaxy", sub: "Galaxy · photographed", body: "Stand-in text: click and type your own.",
    id2: "M 42", name2: "Orion Nebula", sub2: "Visible tonight",
    id3: "NGC 7000", name3: "North America", sub3: "Captured elsewhere",
    h: "Section title", p: "Body text reads like this across the app.", dim: "Secondary text", mute: "Faint text",
    num: "12.34 h · SNR 24.0", link: "Accent link", btn: "Button", sel: "selected text", foc: "Focused",
    run: "Running", done: "Done", fail: "Failed", fetch: "Fetching…", photo: "Your photos",
    brand: "Astro Album Control Center", callout: "Callout name", chk: "Checkbox", panel: "Panel", field: "Input field",
    id4: "M 13", name4: "Hovered card", slide: "Slideshow", ex: "Excellent", gd: "Good", wn: "Warning", bd: "Bad",
  };
  function pvText() {
    let t = {};
    try { t = JSON.parse(localStorage.getItem(PV_KEY) || "{}") || {}; } catch (_) { t = {}; }
    return { ...PV_DEFAULT, ...t };
  }
  function previewHTML() {
    // Owner 12-18: "we need numbers pointing to where the colors will change." Every numbered row on the left has the
    // same number here, next to each place it lands (hover either one and both light up).
    const t = pvText();
    const e = (k, tag = "span", cls = "") =>
      `<${tag} class="cz-pv-edit ${cls}" data-pv="${k}" contenteditable="plaintext-only" spellcheck="false">${esc(t[k])}</${tag}>`;
    const n = (...keys) => `<span class="cz-ns">${keys.map((k) => `<i class="cz-n" data-for="${k}"></i>`).join("")}</span>`;
    const card = (cls, i, nm, sub, body, keys) => `<div class="card ${cls} cz-pv-card">
        <div class="card-title"><span class="id">${e(i)}</span><span class="name">${e(nm)}</span>${n(...keys)}</div>
        <div class="cz-pv-sub">${e(sub)}</div>${body ? `<div class="cz-pv-body">${e(body)}</div>` : ""}</div>`;
    const bar = (cls, k, w, keys) => `<div class="sys-row ${cls} cz-pv-barrow"><span class="cz-pv-barlab">${e(k)}${n(...keys)}</span>
        <div class="sys-bar"><div class="sys-fill"${w ? ` style="width:${w}"` : ""}></div></div></div>`;
    return `<aside class="cz-preview" aria-label="Preview">
      <div class="cz-pv-box"><div class="cz-pv-head">App ${n("--bg", "--line")}</div>
        <div class="cz-pv-line"><span class="brand-title cz-pv-brand">${e("brand")}</span>${n("--accent", "--accent-2")}</div>
        <div class="cz-pv-line"><span class="cz-pv-panel">${e("panel")}${n("--bg-2")}</span>
          <span class="cz-pv-field">${e("field")}${n("--bg-3")}</span></div>
        <div class="cz-pv-line"><label class="checklist"><input type="checkbox" checked tabindex="-1" />${e("chk")}</label>
          <span class="cz-pv-callout">${e("callout")}</span>${n("--accent-2")}</div>
        <div class="cz-pv-line cz-pv-scores"><span class="score-excellent">${e("ex")}</span>${n("--excellent")}
          <span class="score-good">${e("gd")}</span>${n("--good")} <span class="score-marginal">${e("wn")}</span>${n("--warn")}
          <span class="score-nogo">${e("bd")}</span>${n("--bad")}</div>
        <div class="cz-pv-line"><div class="cz-pv-scroll"><div></div></div>${n("--scroll-thumb", "--scroll-track")}</div>
      </div>
      <div class="cz-pv-box"><div class="cz-pv-head">Cards ${n("--card", "--card-outline-width", "--card-radius")}</div><div class="cz-pv-cards">
        ${card("photographed", "id", "name", "sub", "body", ["--card-photo-outline", "--card-photo-glow"])}
        ${card("visible", "id2", "name2", "sub2", "", ["--card-visible-outline"])}
        ${card("captured-elsewhere", "id3", "name3", "sub3", "", ["--card-elsewhere-outline"])}
        <div class="cz-pv-card cz-pv-hovercard"><div class="card-title"><span class="id">${e("id4")}</span>
          <span class="name">${e("name4")}</span>${n("--card-hover", "--card-hover-outline")}</div></div>
      </div></div>
      <div class="cz-pv-box"><div class="cz-pv-head">Loading bars ${n("--bar-track", "--bar-height", "--bar-radius")}</div>
        ${bar("is-running", "run", "", ["--bar-run-a", "--bar-run-b"])}${bar("is-done has-progress", "done", "100%", ["--bar-done-a", "--bar-done-b"])}
        ${bar("is-failed has-progress", "fail", "62%", ["--bar-fail-a", "--bar-fail-b"])}
        <div class="cz-pv-barrow cz-pv-slide"><span class="cz-pv-barlab">${e("slide")}${n("--slide-bar-a", "--slide-bar-b")}</span>
          <div class="slide-progress"><div class="slide-progress-fill" style="width:58%"></div></div></div>
        <div class="cz-pv-fetch" data-fetching="1">${e("fetch")}${n("--fetch-bar")}</div>
      </div>
      <div class="cz-pv-box"><div class="cz-pv-head">Text</div>
        <div class="cz-pv-line">${e("h", "h3", "settings-group-title cz-pv-h")}${n("data-title-case")}</div>
        <p class="cz-pv-p">${e("p")}${n("--ink", "--font-ui", "--font-weight", "--line-height", "--letter-spacing")}</p>
        <div class="cz-pv-line"><span class="cz-pv-dim">${e("dim")}</span>${n("--ink-dim")} · <span class="cz-pv-mute">${e("mute")}</span>${n("--ink-mute")}
          · <span class="cz-pv-mono">${e("num")}</span>${n("--font-mono")}</div>
        <div class="cz-pv-line"><span class="cz-pv-link">${e("link")}</span>${n("--accent")}
          <button type="button" class="btn cz-pv-btn" tabindex="-1">${e("btn")}</button>${n("--control-radius")}
          <button type="button" class="btn cz-pv-btn cz-pv-focus" tabindex="-1">${e("foc")}</button>${n("--focus-ring")}
          <span class="cz-pv-sel">${e("sel")}</span>${n("--selection")}</div>
      </div>
      <div class="cz-pv-box"><div class="cz-pv-head">Cloud map ${n("--cloud-opacity")} · status · dome · photo</div>
        <canvas class="cz-pv-cloud" width="420" height="54"></canvas>
        <div class="cz-pv-scale"><span>clear${n("--cloud-0")}</span><span>25%${n("--cloud-25")}</span><span>50%${n("--cloud-50")}</span>
          <span>75%${n("--cloud-75")}</span><span>overcast${n("--cloud-100")}</span></div>
        <div class="cz-pv-line cz-pv-dots">
          <span><i style="background:var(--status-ok)"></i>OK${n("--status-ok")}</span><span><i style="background:var(--status-warn)"></i>Stale${n("--status-warn")}</span>
          <span><i style="background:var(--status-bad)"></i>Failed${n("--status-bad")}</span><span><i style="background:var(--status-mute)"></i>Idle${n("--status-mute")}</span></div>
        <div class="cz-pv-pics"><canvas class="cz-pv-dome" width="150" height="150"></canvas>
          <canvas class="cz-pv-photo" width="150" height="150"></canvas></div>
        <div class="cz-pv-scale"><span>${e("photo")}${n("--dome-grid", "--dome-outline")}</span><span>photo tint${n("data-photo-tint")}</span></div>
      </div>
      <button type="button" class="btn" id="cz-pv-reset">Reset stand-in text</button>
    </aside>`;
  }
  // the numbers: every property that has a place in the preview, in the order of the list on the left
  let _num = null;
  function numMap() {
    if (_num) return _num;
    const inPv = new Set([...previewHTML().matchAll(/data-for="([^"]+)"/g)].map((m) => m[1]));
    _num = {};
    let i = 0;
    for (const [, list] of GROUPS) for (const [k] of list) if (inPv.has(k)) _num[k] = ++i;
    return _num;
  }
  const numTag = (k) => {
    const v = numMap()[k];
    return v ? `<i class="cz-n" data-for="${k}">${v}</i>` : `<i class="cz-n cz-n-none" aria-hidden="true"></i>`;
  };
  function fillNumbers(host) {
    const m = numMap();
    host.querySelectorAll(".cz-preview .cz-n[data-for]").forEach((el) => { el.textContent = m[el.dataset.for] || ""; });
  }
  const css = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  function rgbaStr(key, mulA = 1) {
    const c = rgba(key) || [1, 1, 1, 1];
    return `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${(c[3] * mulA).toFixed(3)})`;
  }
  function paintPreview() {
    const host = document.getElementById("customize-panel");
    if (!host) return;
    const bg = css("--bg-3") || "#1a2140", line = css("--line") || "#232a4a";
    // cloud strip: the app's five stops and its strongest wash, over a dark map with a few county lines
    const cl = host.querySelector(".cz-pv-cloud");
    if (cl) {
      const g = cl.getContext("2d"), W = cl.width, H = cl.height;
      g.fillStyle = bg; g.fillRect(0, 0, W, H);
      g.strokeStyle = "rgba(255,255,255,0.14)"; g.lineWidth = 1;
      for (let i = 0; i < 6; i++) { g.beginPath(); g.moveTo(i * 80 - 20, 0); g.lineTo(i * 80 + 30, H); g.stroke(); }
      const stops = [0, 25, 50, 75, 100].map((pc) => [pc, rgba(`--cloud-${pc}`) || [1, 1, 1, 1]]);
      const wash = Math.max(0.05, Math.min(1, (Number(value("--cloud-opacity")) || 42) / 100));
      for (let x = 0; x < W; x++) {
        const c = (x / (W - 1)) * 100;
        let i = 0; while (i < 3 && c > stops[i + 1][0]) i++;
        const [c0, a] = stops[i], [c1, b] = stops[i + 1], t = (c - c0) / (c1 - c0);
        const mix = (k) => Math.round((a[k] + (b[k] - a[k]) * t) * 255);
        g.fillStyle = `rgba(${mix(0)},${mix(1)},${mix(2)},${(c / 100 * wash).toFixed(3)})`;
        g.fillRect(x, 0, 1, H);
      }
    }
    // dome: a patch of sky with the grid and the yellow-by-default outline of "your photos"
    const dm = host.querySelector(".cz-pv-dome");
    if (dm) {
      const g = dm.getContext("2d"), W = dm.width;
      g.fillStyle = "#03050c"; g.fillRect(0, 0, W, W);
      let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      for (let i = 0; i < 70; i++) { g.fillStyle = `rgba(255,255,255,${0.3 + 0.7 * rnd()})`; g.fillRect(rnd() * W, rnd() * W, 1, 1); }
      g.strokeStyle = rgbaStr("--dome-grid"); g.lineWidth = 1;
      for (let i = 1; i < 4; i++) { g.beginPath(); g.ellipse(W / 2, W * 1.4, W * 0.5 * i, W * 0.35 * i, 0, Math.PI * 1.1, Math.PI * 1.9); g.stroke(); }
      for (let i = -2; i <= 2; i++) { g.beginPath(); g.moveTo(W / 2 + i * 34, 0); g.quadraticCurveTo(W / 2 + i * 22, W / 2, W / 2 + i * 30, W); g.stroke(); }
      g.save(); g.translate(W * 0.55, W * 0.45); g.rotate(-0.35);
      g.fillStyle = "rgba(160,170,210,0.18)"; g.fillRect(-34, -22, 68, 44);
      g.strokeStyle = rgbaStr("--dome-outline"); g.lineWidth = 1.5; g.strokeRect(-34, -22, 68, 44); g.restore();
    }
    // photo: a made-up nebula; the Photos tint (dim / night-vision red) applies to it as to every picture
    const ph = host.querySelector(".cz-pv-photo");
    if (ph) {
      const g = ph.getContext("2d"), W = ph.width;
      g.fillStyle = "#05060d"; g.fillRect(0, 0, W, W);
      const blob = (x, y, r, c) => { const gr = g.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, c);
        gr.addColorStop(1, "rgba(0,0,0,0)"); g.fillStyle = gr; g.fillRect(0, 0, W, W); };
      blob(70, 70, 70, "rgba(230,90,150,0.75)"); blob(95, 85, 45, "rgba(90,150,255,0.55)"); blob(60, 95, 30, "rgba(255,210,160,0.6)");
      let seed = 11; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      for (let i = 0; i < 60; i++) { g.fillStyle = `rgba(255,255,255,${0.4 + 0.6 * rnd()})`; g.fillRect(rnd() * W, rnd() * W, 1.2, 1.2); }
    }
  }
  window.addEventListener("cz-theme-change", () => paintPreview());
  // ---------------------------------------------------------------- in-page colour chooser
  // Owner 12-18: "It doesn't update in live time when I edit the colors." The app window (WebView2) answers a colour box
  // with Windows' own Color dialog, which says nothing until OK, so no edit could show while choosing. This panel opens
  // under the row instead: a shade square, a hue strip and swatches. Every drag or click sends the colour box an
  // `input` (the previews and the app follow at once); letting go sends `change` (saved). The hex box stays for exact
  // values. Same on Windows and the Mac.
  let cp = null;                                       // { el, input, h, s, v, dirty }
  const hsvToHex = (h, s, v) => {
    const f = (n) => { const k = (n + h / 60) % 6; return v - v * s * Math.max(0, Math.min(k, 4 - k, 1)); };
    return "#" + [f(5), f(3), f(1)].map((x) => Math.round(x * 255).toString(16).padStart(2, "0")).join("");
  };
  const hexToHsv = (hex) => {
    const n = parseInt(hex.slice(1, 7), 16), r = (n >> 16 & 255) / 255, g = (n >> 8 & 255) / 255, b = (n & 255) / 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    let h = 0;
    if (d) h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [(h * 60 + 360) % 360, mx ? d / mx : 0, mx];
  };
  const SWATCHES = ["#ffffff", "#c8c8c8", "#8c8c8c", "#505050", "#1e1e1e", "#000000"]
    .concat([0, 30, 50, 90, 140, 175, 200, 220, 250, 280, 310, 340].map((h) => hsvToHex(h, 0.8, 0.95)))
    .concat([0, 30, 50, 90, 140, 175, 200, 220, 250, 280, 310, 340].map((h) => hsvToHex(h, 0.85, 0.5)));
  function cpDraw() {
    if (!cp) return;
    const sv = cp.el.querySelector(".cz-cp-sv"), hu = cp.el.querySelector(".cz-cp-h");
    let g = sv.getContext("2d"); const W = sv.width, H = sv.height;
    g.fillStyle = hsvToHex(cp.h, 1, 1); g.fillRect(0, 0, W, H);
    let gr = g.createLinearGradient(0, 0, W, 0); gr.addColorStop(0, "#fff"); gr.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    gr = g.createLinearGradient(0, 0, 0, H); gr.addColorStop(0, "rgba(0,0,0,0)"); gr.addColorStop(1, "#000");
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    g.lineWidth = 2; g.strokeStyle = cp.v > 0.55 ? "#000" : "#fff";
    g.beginPath(); g.arc(cp.s * W, (1 - cp.v) * H, 5, 0, Math.PI * 2); g.stroke();
    g = hu.getContext("2d");
    gr = g.createLinearGradient(0, 0, hu.width, 0);
    for (let i = 0; i <= 6; i++) gr.addColorStop(i / 6, hsvToHex(i * 60, 1, 1));
    g.fillStyle = gr; g.fillRect(0, 0, hu.width, hu.height);
    const x = cp.h / 360 * hu.width;
    g.fillStyle = "#fff"; g.fillRect(x - 2, 0, 4, hu.height); g.strokeStyle = "#000"; g.lineWidth = 1; g.strokeRect(x - 2, 0.5, 4, hu.height - 1);
  }
  function cpPush(final) {
    if (!cp) return;
    cp.input.value = hsvToHex(cp.h, cp.s, cp.v);
    cp.input.dispatchEvent(new Event("input", { bubbles: true }));
    cp.dirty = !final;
    if (final) cp.input.dispatchEvent(new Event("change", { bubbles: true }));
    cpDraw();
  }
  function closeChooser() {
    if (!cp) return;
    if (cp.dirty) cpPush(true);
    cp.el.remove();
    cp.input.setAttribute("aria-expanded", "false");
    cp = null;
  }
  function openChooser(input) {
    const same = cp && cp.input === input;
    closeChooser();
    if (same) return;                                  // a second click on the same box closes it
    const p = PROPS[input.dataset.cz];
    const start = input.classList.contains("cz-unset") && p && HEX.test(p.def) ? p.def.slice(0, 7) : input.value;
    const [h, s, v] = hexToHsv(start);
    const el = document.createElement("div");
    el.className = "cz-cp";
    el.innerHTML = `<canvas class="cz-cp-sv" width="220" height="120" aria-label="shade"></canvas>
      <canvas class="cz-cp-h" width="220" height="14" aria-label="hue"></canvas>
      <div class="cz-cp-sw">${SWATCHES.map((c) => `<button type="button" data-c="${c}" style="background:${c}" title="${c}"></button>`).join("")}</div>
      <div class="cz-cp-foot"><span>${esc(p ? p.label : "")}</span><button type="button" class="btn cz-cp-done">Done</button></div>`;
    input.closest(".cz-row").after(el);                // outside the row's <label>, so its clicks never reopen the dialog
    cp = { el, input, h, s, v, dirty: false };
    input.setAttribute("aria-expanded", "true");
    const drag = (cv, fn) => {
      cv.addEventListener("pointerdown", (e) => {
        e.preventDefault(); cv.setPointerCapture(e.pointerId);
        const at = (ev) => { const r = cv.getBoundingClientRect();
          fn(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height))); };
        at(e); cpPush(false);
        const mv = (ev) => { at(ev); cpPush(false); };
        const up = (ev) => { at(ev); cpPush(true); cv.removeEventListener("pointermove", mv); cv.removeEventListener("pointerup", up); };
        cv.addEventListener("pointermove", mv); cv.addEventListener("pointerup", up);
      });
    };
    drag(el.querySelector(".cz-cp-sv"), (x, y) => { cp.s = x; cp.v = 1 - y; });
    drag(el.querySelector(".cz-cp-h"), (x) => { cp.h = Math.min(359.9, x * 360); });
    el.addEventListener("click", (e) => {
      const sw = e.target.closest("[data-c]");
      if (sw) { [cp.h, cp.s, cp.v] = hexToHsv(sw.dataset.c); cpPush(true); return; }
      if (e.target.closest(".cz-cp-done")) closeChooser();
    });
    cpDraw();
  }
  document.addEventListener("pointerdown", (e) => {
    if (cp && !cp.el.contains(e.target) && e.target !== cp.input) closeChooser();
  }, true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && cp) { e.stopPropagation(); closeChooser(); } }, true);
  // the hex box typed by hand moves the open chooser with it
  window.addEventListener("cz-theme-change", () => {
    if (!cp || cp.dirty) return;
    const box = cp.input.closest(".cz-color"), hx = box && box.querySelector('[data-part="hex"]');
    if (hx && HEX.test(hx.value) && hx.value.length === 7 && hx.value.toLowerCase() !== hsvToHex(cp.h, cp.s, cp.v)) {
      [cp.h, cp.s, cp.v] = hexToHsv(hx.value); cpDraw();
    }
  });

  function commit(next, keepPreset) {
    if (!keepPreset) next.preset = "custom";
    apply(next);
    hooks.set(JSON.parse(JSON.stringify(current)));
  }
  function wire() {
    const host = document.getElementById("customize-panel");
    if (!host || host.dataset.wired) return;
    host.dataset.wired = "1";
    const status = (t) => { const s = document.getElementById("cz-status"); if (s) s.textContent = t; };
    // One control's edit -> the theme it makes. Owner 12-18: "those previews should update their color in live time
    // when you edit the ones on the left": every `input` (a colour picker fires it while dragging; `change` only
    // when it closes) is applied at once with no redraw of the panel, so the picker stays open and the previews and
    // the whole app follow it; `change` then saves. Only presets, Reset and a pasted theme redraw the panel.
    const edited = (t) => {
      const key = t.dataset.cz, p = PROPS[key];
      if (!p) return null;
      const next = JSON.parse(JSON.stringify(current));
      next.preset = "custom";
      if (p.type === "select") { next.vars[key] = t.value; return { next }; }
      const box = t.closest(".cz-color");
      const rgb = box.querySelector('[data-part="rgb"]'), hexBox = box.querySelector('[data-part="hex"]');
      let hex = t.dataset.part === "hex" ? t.value.trim() : rgb.value;
      if (t.dataset.part === "hex" && hex === "") { delete next.vars[key]; return { next, cleared: true }; }
      if (!/^#[0-9a-f]{6}$/i.test(hex)) return { error: `${p.label}: write a colour as #rrggbb` };
      if (t.dataset.part === "hex") rgb.value = hex.toLowerCase(); else if (t.dataset.part === "rgb") hexBox.value = hex.toLowerCase();
      rgb.classList.remove("cz-unset");
      const a = Math.max(0, Math.min(100, Math.round(Number(box.querySelector('[data-part="a"]').value) || 0)));
      next.vars[key] = a >= 100 ? hex.toLowerCase() : hex.toLowerCase() + Math.round(a * 2.55).toString(16).padStart(2, "0");
      return { next };
    };
    const showCustom = () => { const sel = document.getElementById("cz-preset"); if (sel) sel.value = "custom"; };
    host.addEventListener("change", (e) => {
      const t = e.target;
      if (t.id === "cz-preset") {
        if (t.value === "custom") return;
        const pre = PRESETS.find(([k]) => k === t.value);
        commit({ preset: t.value, vars: { ...(pre ? pre[2] : {}) } }, true);
        render(); return;
      }
      const r = edited(t);
      if (!r) return;
      if (r.error) { status(r.error); return; }
      status("");
      commit(r.next, true); showCustom();
      if (r.cleared) render();                 // the cleared row shows its default again
    });
    host.addEventListener("input", (e) => {
      const t = e.target;
      if (!t.dataset || !t.dataset.cz || t.id === "cz-preset") return;
      const r = edited(t);
      if (!r || r.error || r.cleared) return;  // a half-typed hex waits for the rest
      apply(r.next); showCustom();             // live: the previews and the app follow; `change` saves
    });
    host.addEventListener("input", (e) => {
      const k = e.target.closest && e.target.closest("[data-pv]") && e.target.closest("[data-pv]").dataset.pv;
      if (!k) return;
      const t = pvText(); t[k] = e.target.closest("[data-pv]").textContent.slice(0, 80);
      try { localStorage.setItem(PV_KEY, JSON.stringify(t)); } catch (_) { /* storage blocked: the text lasts this visit */ }
    });
    host.addEventListener("click", (e) => {
      const ci = e.target.closest && e.target.closest('input[type="color"][data-cz]');
      if (!ci) return;
      e.preventDefault();                       // no system Color dialog: it reports nothing until OK
      openChooser(ci);
    });
    const hot = (key, on) => {
      if (!key) return;
      const q = (window.CSS && CSS.escape) ? CSS.escape(key) : key;
      host.querySelectorAll(`.cz-n[data-for="${q}"], .cz-row[data-key="${q}"]`).forEach((el) => el.classList.toggle("cz-hot", on));
    };
    const keyAt = (el) => {
      const n = el.closest && el.closest(".cz-n[data-for]");
      if (n) return n.dataset.for;
      const r = el.closest && el.closest(".cz-row[data-key]");
      return r ? r.dataset.key : null;
    };
    host.addEventListener("mouseover", (e) => hot(keyAt(e.target), true));
    host.addEventListener("mouseout", (e) => hot(keyAt(e.target), false));
    host.addEventListener("keydown", (e) => {
      const ci = e.target.matches && e.target.matches('input[type="color"][data-cz]') ? e.target : null;
      if (ci && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openChooser(ci); }
    });
    host.addEventListener("click", async (e) => {
      if (e.target.id === "cz-pv-reset") { try { localStorage.removeItem(PV_KEY); } catch (_) {} render(); return; }
      if (e.target.closest && e.target.closest(".cz-pv-btn")) { e.preventDefault(); return; }
      if (e.target.id === "cz-reset") { commit({ preset: "default", vars: {} }, true); render(); }
      if (e.target.id === "cz-copy") {
        const code = JSON.stringify(current);
        const box = document.getElementById("cz-code"); if (box) box.value = code;
        try { await navigator.clipboard.writeText(code); status("Theme copied."); }
        catch (_) { if (box) box.select(); status("Theme code is in the box: copy it from there."); }
      }
      if (e.target.id === "cz-paste") {
        const box = document.getElementById("cz-code");
        let t = null;
        try { t = JSON.parse(box ? box.value : ""); } catch (_) { status("Paste a theme code into the box first."); return; }
        const c = clean(t);
        commit(c, true); render();
        status(`Theme applied: ${Object.keys(c.vars).length} setting(s).`);
      }
    });
  }

  window.Customize = {
    GROUPS, PRESETS, PROPS, apply, value, rgba,
    current: () => JSON.parse(JSON.stringify(current)),
    init(h) {
      hooks = { ...hooks, ...h };
      apply(hooks.get() || {});
      render(); wire();
    },
    render() { render(); wire(); },
  };

  // Before the first paint: the theme saved with the app's state.
  try {
    const s = JSON.parse(localStorage.getItem(STATE_KEY) || "null");
    if (s && s.theme) apply(s.theme);
  } catch (_) { /* no saved state or storage blocked: the app as designed */ }
})();
