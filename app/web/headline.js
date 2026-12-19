/*  Severe-weather classifier for the headline bar.
 *
 *  Pure: no network, no DOM, no site location. The caller passes the hourly
 *  slices already fetched from the app's existing Open-Meteo request (the
 *  request now asks for weather_code, wind_gusts_10m and precipitation too).
 *
 *  Units: Open-Meteo is asked in its defaults, so wind gusts arrive in km/h
 *  and precipitation in mm. `units` only affects the TEXT the tile shows:
 *      { wind: "kmh" | "mph", precip: "mm" | "in" }
 *
 *  Every threshold lives in THRESHOLDS so the report and the code agree.
 *  Weather codes are WMO:
 *      95-99  thunderstorm (95 thunderstorm, 96/99 with hail)
 *      66,67  freezing rain
 *      75,86  heavy snow / heavy snow showers
 *      65,82  heavy rain / violent rain showers
 *  A Seestar on a balcony shakes in gusts and can tip, hence the lower
 *  caution threshold for wind than for rain.
 */
(function (root) {
  "use strict";

  const THRESHOLDS = Object.freeze({
    // WMO weather codes that are severe on their own.
    thunderstormCodes: Object.freeze([95, 96, 97, 98, 99]),
    freezingRainCodes: Object.freeze([66, 67]),
    heavySnowCodes: Object.freeze([75, 86]),
    heavyRainCodes: Object.freeze([65, 82]),

    // Heavy rain is also diagnosed from the hourly amount: 7.6 mm/h is the
    // meteorological "heavy rain" line (0.30 in/h).
    heavyRainMmH: 7.6,

    // Gusts (km/h): red at 60, amber at 45. A tripod-mounted Seestar on a
    // balcony is already shaky at 45 km/h and can be blown over near 60.
    gustSevereKmh: 60,
    gustCautionKmh: 45,

    // Consecutive hourly slices of one kind merge into one event. A gap of
    // 60 min or more starts a new event: only touching hours are consecutive.
    mergeGapMs: 60 * 60 * 1000,

    // The tile's promise: only the next 48 h matter. The classifier does not
    // read the clock (so its fixtures stay deterministic); the caller passes
    // exactly this window.
    horizonHours: 48,
  });

  const KINDS = Object.freeze({
    thunderstorm: { label: "Thunderstorm likely", severe: true },
    "freezing-rain": { label: "Freezing rain likely", severe: true },
    "heavy-snow": { label: "Heavy snow likely", severe: true },
    "heavy-rain": { label: "Heavy rain likely", severe: false },
    gusts: { label: "Damaging gusts", severe: false },
  });

  const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const HOUR_MS = 60 * 60 * 1000;

  function hhmm(ms) {
    const d = new Date(ms);
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  }

  function whenText(startMs, endMs) {
    const a = new Date(startMs), b = new Date(endMs);
    if (a.toDateString() === b.toDateString()) {
      return `${DAYS[a.getDay()]} ${hhmm(startMs)}–${hhmm(endMs)}`;
    }
    return `${DAYS[a.getDay()]} ${hhmm(startMs)}–${DAYS[b.getDay()]} ${hhmm(endMs)}`;
  }

  function fmtGust(kmh, units) {
    if (typeof kmh !== "number" || !Number.isFinite(kmh)) return "—";
    return units.wind === "mph"
      ? `${Math.round(kmh * 0.621371)} mph`
      : `${Math.round(kmh)} km/h`;
  }

  function fmtPrecip(mm, units) {
    if (typeof mm !== "number" || !Number.isFinite(mm)) return "—";
    return units.precip === "in"
      ? `${(mm / 25.4).toFixed(2)} in/h`
      : `${mm.toFixed(1)} mm/h`;
  }

  function normalizeUnits(units) {
    return {
      wind: units && units.wind === "mph" ? "mph" : "kmh",
      // `rain` is accepted as an alias so a caller can name the setting after
      // the control while the app stores it as `precip`.
      precip: units && (units.precip === "in" || units.rain === "in") ? "in" : "mm",
    };
  }

  /** Which severe/caution kinds does one hourly slice qualify for? */
  function hitsFor(hour) {
    const code = Number(hour.weather_code);
    const gust = Number(hour.wind_gusts_10m);
    const rain = Number(hour.precipitation);
    const hits = [];
    const has = (list) => list.includes(code);

    if (has(THRESHOLDS.thunderstormCodes)) {
      hits.push({ kind: "thunderstorm", level: "severe" });
    }
    if (has(THRESHOLDS.freezingRainCodes)) {
      hits.push({ kind: "freezing-rain", level: "severe" });
    }
    if (has(THRESHOLDS.heavySnowCodes)) {
      hits.push({ kind: "heavy-snow", level: "severe" });
    }
    if (has(THRESHOLDS.heavyRainCodes) ||
        (Number.isFinite(rain) && rain >= THRESHOLDS.heavyRainMmH)) {
      hits.push({
        kind: "heavy-rain",
        level: "caution",
        peakMmH: (Number.isFinite(rain) && rain > 0) ? rain : null,
      });
    }
    if (Number.isFinite(gust) && gust >= THRESHOLDS.gustCautionKmh) {
      hits.push({
        kind: "gusts",
        level: gust >= THRESHOLDS.gustSevereKmh ? "severe" : "caution",
        peakKmh: gust,
      });
    }
    return hits;
  }

  /**
   * severeEvents(hours, units) -> sorted [{start, end, kind, level, text}]
   * `start`/`end` are ISO strings (end is exclusive: the hour after the last
   * forecast hour that qualified). Merges consecutive hours of one kind.
   */
  function severeEvents(hours, units) {
    if (!Array.isArray(hours) || hours.length === 0) return [];
    const u = normalizeUnits(units);

    const byKind = new Map();
    for (const hour of hours) {
      const ms = Date.parse(hour && hour.time);
      if (!Number.isFinite(ms)) continue;
      for (const hit of hitsFor(hour)) {
        if (!byKind.has(hit.kind)) byKind.set(hit.kind, []);
        byKind.get(hit.kind).push({ ms, ...hit });
      }
    }

    const events = [];
    for (const [kind, rows] of byKind) {
      rows.sort((a, b) => a.ms - b.ms);
      let run = null;
      const flush = () => {
        if (!run) return;
        const startMs = run.startMs;
        const endMs = run.endMs;
        const severe = run.level === "severe";
        const meta = KINDS[kind];
        let suffix = "";
        if (run.peakKmh != null) suffix = ` (${fmtGust(run.peakKmh, u)})`;
        else if (run.peakMmH != null) suffix = ` (${fmtPrecip(run.peakMmH, u)})`;
        const event = {
          start: new Date(startMs).toISOString(),
          end: new Date(endMs).toISOString(),
          kind,
          level: severe ? "severe" : "caution",
          text: `⚠ ${meta.label} ${whenText(startMs, endMs)}${suffix}`,
        };
        if (run.peakKmh != null) event.peak_kmh = Math.round(run.peakKmh);
        if (run.peakMmH != null) event.peak_mm_h = Number(run.peakMmH.toFixed(2));
        events.push(event);
        run = null;
      };
      for (const row of rows) {
        if (run && row.ms - run.endMs < THRESHOLDS.mergeGapMs) {
          run.endMs = Math.max(run.endMs, row.ms + HOUR_MS);
          if (row.level === "severe") run.level = "severe";
          if (row.peakKmh != null) run.peakKmh = Math.max(run.peakKmh ?? 0, row.peakKmh);
          if (row.peakMmH != null) run.peakMmH = Math.max(run.peakMmH ?? 0, row.peakMmH);
        } else {
          flush();
          run = {
            startMs: row.ms,
            endMs: row.ms + HOUR_MS,
            level: row.level,
            peakKmh: row.peakKmh ?? null,
            peakMmH: row.peakMmH ?? null,
          };
        }
      }
      flush();
    }

    events.sort((a, b) => {
      const d = Date.parse(a.start) - Date.parse(b.start);
      if (d) return d;
      if (a.level !== b.level) return a.level === "severe" ? -1 : 1;
      return a.kind.localeCompare(b.kind);
    });
    return events;
  }

  const Headline = {
    THRESHOLDS,
    severeEvents,
    whenText,
    fmtGust,
    fmtPrecip,
  };

  root.Headline = Headline;
  if (typeof module !== "undefined" && module.exports) module.exports = Headline;
})(typeof window !== "undefined" ? window : globalThis);
