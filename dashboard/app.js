// Flood Memory dashboard. Reads the two files the pipeline exports:
// flood_memory_gauges.geojson and flood_memory_meta.json.

const PERSONALITIES = {
  "Stable Baseflow": { color: "--stable", shape: d3.symbolCircle, desc: "Groundwater-dominated, low variability, highly predictable." },
  "Flashers": { color: "--flashers", shape: d3.symbolTriangle, desc: "Rapid response and fast recession." },
  "Slow Risers": { color: "--slow", shape: d3.symbolSquare, desc: "Long lag time, gradual rise and fall." },
  "Holders": { color: "--holders", shape: d3.symbolDiamond, desc: "Sustained high flows with long peaks." },
  "Pulse Driven": { color: "--pulse", shape: d3.symbolStar, desc: "High seasonal variability, little response to individual storms." },
};
const UNKNOWN = { color: "--other", shape: d3.symbolCross, desc: "" };

const FEATURES = {
  flashiness_index: { label: "Flashiness index", log: true },
  time_to_peak_hr: { label: "Time to peak", unit: "hr", log: true },
  recession_rate: { label: "Recession rate", unit: "per day" },
  peak_duration_hr: { label: "Peak duration", unit: "hr", log: true },
  cv_discharge: { label: "Flow variability (CV)", log: true },
  seasonal_variability: { label: "Seasonal variability", unit: "cfs", log: true },
  base_flow_index: { label: "Base flow index" },
  mean_discharge: { label: "Mean discharge", unit: "cfs", log: true },
  n_events: { label: "High-flow events", log: true },
};

const byId = id => document.getElementById(id);
const info = name => PERSONALITIES[name] || UNKNOWN;
const colorOf = name => `var(${info(name).color})`;
const symbol = (name, size) => d3.symbol(info(name).shape, size)();
const fmt = v => v == null ? "No data"
  : v === 0 ? "0"
  : Math.abs(v) >= 1000 ? d3.format(",.0f")(v)
  : Math.abs(v) < 0.001 ? d3.format(".1e")(v)
  : d3.format(",.3~r")(v);
const withUnit = (v, f) => fmt(v) + (v != null && FEATURES[f].unit ? " " + FEATURES[f].unit : "");
const plural = n => `${n} gauge${n === 1 ? "" : "s"}`;
const ordinal = n => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");

const state = { hidden: new Set(), us: "", q: "", selected: null, view: 0, sort: "station_nm", desc: false };
let gauges = [], meta = {}, names = [], features = [], views = [], scales = {};

// The pipeline files sit next to this page on Vercel, and one folder up in the repo.
async function load(file) {
  for (const base of ["", "../"]) {
    const r = await fetch(base + file).catch(() => null);
    if (r && r.ok) return r.json();
  }
  throw new Error(`Could not load ${file}. Run the pipeline and commit its output to the repo root, then redeploy.`);
}

const visible = g => !state.hidden.has(g.cluster_name)
  && (!state.us || g.state === state.us)
  && (!state.q || `${g.station_nm} ${g.site_no}`.toLowerCase().includes(state.q));

function makeScale(f) {
  const vals = gauges.map(g => g[f]).filter(Number.isFinite);
  if (!vals.length) return null;
  const pos = vals.filter(v => v > 0);
  const log = FEATURES[f]?.log && pos.length > 0;
  let [lo, hi] = d3.extent(log ? pos : vals);
  if (lo === hi) { lo = log ? lo / 2 : lo - 1; hi = log ? hi * 2 : hi + 1; }
  // Zeros have no place on a log axis, so they sit at its low end.
  return (log ? d3.scaleLog() : d3.scaleLinear()).domain([lo, hi]).clamp(true);
}
const place = (scale, v) => scale(v > 0 || !scale.base ? v : scale.domain()[0]);

function tooltip(sel) {
  const tip = byId("tip");
  const show = (e, g) => {
    tip.replaceChildren();
    d3.select(tip).append("b").text(g.station_nm);
    d3.select(tip).append("span").text(`${g.cluster_name}, mean flow ${withUnit(g.mean_discharge, "mean_discharge")}`);
    tip.hidden = false;
    const box = e.target.getBoundingClientRect(), t = tip.getBoundingClientRect();
    const top = box.top - t.height - 8;
    tip.style.left = Math.max(8, Math.min(innerWidth - t.width - 8, box.left + box.width / 2 - t.width / 2)) + "px";
    tip.style.top = (top < 8 ? box.bottom + 8 : top) + "px";
  };
  const hide = () => { tip.hidden = true; };
  sel.on("pointerenter", show).on("pointerleave", hide)
    .on("click", (e, g) => select(g.site_no));
}

// Rare personalities are drawn last so the big groups never cover them.
function drawMarks(svg, data, xy, size) {
  const counts = d3.rollup(gauges, v => v.length, g => g.cluster_name);
  const sorted = [...data].sort((a, b) => counts.get(b.cluster_name) - counts.get(a.cluster_name));
  tooltip(svg.append("g").selectAll("path").data(sorted).join("path")
    .attr("class", "mark")
    .attr("d", g => symbol(g.cluster_name, counts.get(g.cluster_name) < 10 ? size * 2 : size))
    .attr("fill", g => colorOf(g.cluster_name))
    .attr("transform", g => `translate(${xy(g)})`)
    .attr("aria-label", g => `${g.station_nm}, ${g.cluster_name}`));
}

async function drawMap() {
  const us = await load("vendor/states-10m.json");
  const projection = d3.geoAlbersUsa().scale(1300).translate([487.5, 305]);
  const svg = d3.select("#map");
  svg.append("g").selectAll("path").data(topojson.feature(us, us.objects.states).features).join("path")
    .attr("class", "land").attr("d", d3.geoPath(projection));
  gauges.forEach(g => { g.xy = projection(g.lonlat); });
  const placed = gauges.filter(g => g.xy);
  // Keep marks a readable size when the map shrinks on a phone.
  const zoom = Math.max(1, 560 / byId("map").clientWidth);
  drawMarks(svg, placed, g => g.xy, 75 * zoom * zoom);
  const off = gauges.length - placed.length;
  byId("map-note").textContent = "Select a gauge to see its fingerprint."
    + (off ? ` ${plural(off)} outside the map area, listed in the table below.` : "");
}

function drawScatter() {
  const v = views[state.view];
  const box = byId("scatter").parentElement.clientWidth;
  const W = Math.max(300, box), H = Math.min(430, Math.max(300, W * 0.68));
  const m = { t: 10, r: 12, b: 44, l: 54 };
  const svg = d3.select("#scatter").attr("viewBox", `0 0 ${W} ${H}`);
  svg.selectAll("*").remove();
  const x = makeScale(v.x), y = makeScale(v.y);
  if (!x.base) x.nice(); if (!y.base) y.nice();
  x.range([m.l + 8, W - m.r]); y.range([H - m.b - 8, m.t]);
  const label = f => FEATURES[f] ? FEATURES[f].label + (FEATURES[f].unit ? ` (${FEATURES[f].unit})` : "") : "";
  if (!v.plain) {
    const axis = (a, s) => s.base ? a.ticks(5, "~g") : a.ticks(5);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`)
      .call(axis(d3.axisBottom(x), x).tickSizeOuter(0));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
      .call(axis(d3.axisLeft(y), y).tickSizeOuter(0));
    svg.append("text").attr("class", "axis-title").attr("x", W - m.r).attr("y", H - 4).attr("text-anchor", "end").text(label(v.x));
    svg.append("text").attr("class", "axis-title").attr("transform", "rotate(-90)")
      .attr("x", -m.t).attr("y", 12).attr("text-anchor", "end").text(label(v.y));
  }
  drawMarks(svg, gauges.filter(g => Number.isFinite(g[v.x]) && Number.isFinite(g[v.y])),
    g => [place(x, g[v.x]), place(y, g[v.y])], 60);
  byId("view-note").textContent = v.note;
}

function keySvg(parent, name) {
  parent.append("svg").attr("class", "key").attr("viewBox", "-8 -8 16 16").attr("aria-hidden", "true")
    .append("path").attr("d", symbol(name, 90)).attr("fill", colorOf(name));
}

function drawGauge() {
  const el = d3.select("#gauge");
  el.selectAll("*").remove();
  const g = gauges.find(d => d.site_no === state.selected);
  if (!g) return;
  el.append("h2").text(g.station_nm);
  const who = el.append("p").attr("class", "who");
  keySvg(who, g.cluster_name);
  who.append("span").text(" " + g.cluster_name);
  el.append("p").attr("class", "desc").text(info(g.cluster_name).desc);

  // Fingerprint: one staff-gauge strip per feature, a tick for every gauge.
  for (const f of features) {
    const s = scales[f];
    if (!s) continue;
    const vals = gauges.map(d => d[f]).filter(Number.isFinite);
    const row = el.append("div").attr("class", "staff-row");
    row.append("span").text(FEATURES[f]?.label || f);
    row.append("span").attr("class", "val").text(FEATURES[f] ? withUnit(g[f], f) : fmt(g[f]));
    const has = Number.isFinite(g[f]);
    const pct = has ? Math.round(100 * vals.filter(v => v < g[f]).length / Math.max(1, vals.length - 1)) : null;
    const text = has ? `${ordinal(pct)} percentile of all gauges` : "No data";
    const svg = row.append("svg").attr("viewBox", "0 0 360 20").attr("preserveAspectRatio", "none")
      .attr("role", "img").attr("aria-label", text);
    svg.append("title").text(text);
    const x = s.copy().range([4, 356]);
    svg.append("line").attr("class", "base").attr("x1", 0).attr("x2", 360).attr("y1", 17).attr("y2", 17);
    svg.append("path").attr("class", "strip").attr("d", vals.map(v => `M${place(x, v).toFixed(1)},17V9`).join(""));
    if (has) svg.append("rect").attr("x", place(x, g[f]) - 2.5).attr("width", 5).attr("y", 1).attr("height", 17)
      .attr("fill", colorOf(g.cluster_name));
  }
  const note = el.append("p").attr("class", "note");
  note.append("span").text("Each thin tick is one gauge, low to high. The bold bar is this one. ");
  note.append("a").attr("href", `https://waterdata.usgs.gov/monitoring-location/USGS-${encodeURIComponent(g.site_no)}/`)
    .attr("target", "_blank").attr("rel", "noopener").text(`Current conditions at USGS ${g.site_no}`);
}

function drawLegend() {
  const counts = d3.rollup(gauges, v => v.length, g => g.cluster_name);
  const b = d3.select("#legend").selectAll("button").data(names).join("button")
    .attr("type", "button").attr("aria-pressed", "true")
    .on("click", (e, n) => {
      state.hidden.has(n) ? state.hidden.delete(n) : state.hidden.add(n);
      update();
    });
  b.each(function (n) { keySvg(d3.select(this), n); });
  b.append("span").text(n => n);
  b.append("span").attr("class", "n").text(n => counts.get(n));
}

function drawMedians() {
  const groups = d3.group(gauges, g => g.cluster_name);
  const t = d3.select("#medians");
  const head = t.append("thead").append("tr");
  head.append("th").attr("class", "l").attr("scope", "col").text("Median");
  for (const n of names) {
    const th = head.append("th").attr("scope", "col");
    keySvg(th, n);
    th.append("div").text(n);
  }
  const body = t.append("tbody");
  const row = (label, cell) => {
    const tr = body.append("tr");
    tr.append("th").attr("class", "l").attr("scope", "row").text(label);
    names.forEach(n => tr.append("td").text(cell(groups.get(n))));
  };
  row("Gauges", g => g.length);
  for (const f of features) {
    const d = FEATURES[f];
    row(d ? d.label + (d.unit ? ` (${d.unit})` : "") : f, g => fmt(d3.median(g, x => x[f])));
  }
  const small = names.filter(n => groups.get(n).length < 10);
  const date = meta.generated_at ? new Date(meta.generated_at + (/Z|[+-]\d\d:\d\d$/.test(meta.generated_at) ? "" : "Z")) : null;
  byId("run").textContent = [
    small.length ? `Groups under 10 gauges (${small.join(", ")}) are outliers more than patterns.` : "",
    date && !isNaN(date) ? `Pipeline run ${date.toLocaleDateString("en-US", { dateStyle: "long", timeZone: "UTC" })}` +
      (meta.days_history ? `, using ${meta.days_history} days of discharge.` : ".") : "",
  ].filter(Boolean).join(" ");
}

function rows() {
  const k = state.sort;
  return gauges.filter(visible).sort((a, b) => {
    const c = a[k] == null ? 1 : b[k] == null ? -1 : d3.ascending(a[k], b[k]) * (state.desc ? -1 : 1);
    return c || d3.ascending(a.station_nm, b.station_nm);
  });
}

function drawTable() {
  const cols = [["station_nm", "Gauge"], ["state", "State"], ["cluster_name", "Personality"],
    ...features.map(f => [f, FEATURES[f] ? FEATURES[f].label + (FEATURES[f].unit ? ` (${FEATURES[f].unit})` : "") : f])];
  const data = rows();
  const t = d3.select("#table");
  const focused = document.activeElement?.dataset?.sort;
  t.selectAll("*").remove();
  const th = t.append("thead").append("tr").selectAll("th").data(cols).join("th")
    .attr("scope", "col").attr("class", (c, i) => i < 3 ? "l" : null)
    .attr("aria-sort", c => c[0] === state.sort ? (state.desc ? "descending" : "ascending") : null);
  th.append("button").attr("type", "button").attr("data-sort", c => c[0])
    .text(c => c[1] + (c[0] === state.sort ? (state.desc ? " ▼" : " ▲") : ""))
    .on("click", (e, [k]) => {
      if (state.sort === k) state.desc = !state.desc;
      else { state.sort = k; state.desc = features.includes(k); }
      drawTable();
    });
  const body = t.append("tbody");
  if (!data.length) body.append("tr").append("td").attr("class", "l").attr("colspan", cols.length)
    .text("No gauges match. Clear the search, pick another state, or turn a personality back on.");
  const tr = body.selectAll("tr.g").data(data).join("tr").attr("class", g => g.site_no === state.selected ? "g on" : "g");
  tr.append("td").attr("class", "l").append("button").attr("type", "button").text(g => g.station_nm)
    .on("click", (e, g) => {
      select(g.site_no);
      byId("gauge").scrollIntoView({ block: "nearest" });
    });
  tr.append("td").attr("class", "l").text(g => g.state);
  const p = tr.append("td").attr("class", "l");
  p.each(function (g) { keySvg(d3.select(this), g.cluster_name); });
  p.append("span").text(g => " " + g.cluster_name);
  for (const f of features) tr.append("td").text(g => fmt(g[f]));
  if (focused) t.select(`[data-sort="${focused}"]`).node()?.focus();
  byId("table-title").textContent = data.length === gauges.length ? `All ${plural(data.length)}` : `${data.length} of ${plural(gauges.length)}`;
}

function mark() {
  d3.selectAll(".mark").classed("off", g => !visible(g)).classed("on", g => g.site_no === state.selected)
    .filter(g => g.site_no === state.selected).raise();
}

function update() {
  d3.selectAll("#legend button").attr("aria-pressed", n => String(!state.hidden.has(n)));
  mark();
  drawTable();
}

function select(site) {
  state.selected = site;
  history.replaceState(null, "", "#" + site);
  drawGauge();
  mark();
  d3.selectAll("#table tbody tr.g").classed("on", g => g.site_no === site);
}

function downloadCsv() {
  const cols = ["site_no", "station_nm", "state", "cluster", "cluster_name", "lon", "lat", ...features];
  const data = rows().map(g => ({ ...g, lon: g.lonlat[0], lat: g.lonlat[1] }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([d3.csvFormat(data, cols)], { type: "text/csv" }));
  a.download = "flood_memory_gauges.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function main() {
  const [geo, m] = await Promise.all([load("flood_memory_gauges.geojson"), load("flood_memory_meta.json")]);
  meta = m;
  gauges = geo.features.map(f => ({ ...f.properties, lonlat: f.geometry.coordinates }));
  if (!gauges.length) throw new Error("flood_memory_gauges.geojson has no gauges in it. Re-run the pipeline and commit its output.");
  const counts = d3.rollup(gauges, v => v.length, g => g.cluster_name);
  names = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a) || d3.ascending(a, b));
  features = meta.feature_cols || Object.keys(FEATURES);
  scales = Object.fromEntries(features.map(f => [f, makeScale(f)]));
  views = [
    { name: "Flashiness and base flow", x: "base_flow_index", y: "flashiness_index", note: "Groundwater-fed streams sit to the right. Streams whose flow jumps around sit higher." },
    { name: "Time to peak and recession", x: "time_to_peak_hr", y: "recession_rate", note: "Quick to rise on the left, quick to fall at the top." },
    { name: "Size and flashiness", x: "mean_discharge", y: "flashiness_index", note: "Shows how much flashiness depends on stream size." },
    { name: `Similarity map (${meta.embedding || "2D"})`, x: "umap_x", y: "umap_y", plain: true, note: "Gauges that behave alike sit close together. The axes have no units." },
  ].filter(v => gauges.some(g => Number.isFinite(g[v.x]) && Number.isFinite(g[v.y])));

  byId("intro").textContent = `${gauges.length} USGS stream gauges grouped by how each watershed responds to rain, not by where it is or how big it is.`;
  d3.select("#state").selectAll(null).data([...new Set(gauges.map(g => g.state))].sort()).enter().append("option").text(d => d);
  d3.select("#view").selectAll("option").data(views).join("option").attr("value", (v, i) => i).text(v => v.name);
  byId("state").onchange = e => { state.us = e.target.value; update(); };
  byId("search").oninput = e => { state.q = e.target.value.trim().toLowerCase(); update(); };
  byId("view").onchange = e => { state.view = +e.target.value; drawScatter(); mark(); };
  byId("csv").onclick = downloadCsv;

  const fromHash = () => gauges.find(g => g.site_no === location.hash.slice(1))?.site_no;
  // With no gauge in the link, open on the biggest river.
  state.selected = fromHash() || d3.greatest(gauges, g => g.mean_discharge).site_no;
  addEventListener("hashchange", () => { const s = fromHash(); if (s) select(s); });

  byId("app").hidden = false;
  drawLegend(); drawMedians(); drawGauge(); drawScatter();
  await drawMap();
  update();
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; drawScatter(); mark(); } });
  addEventListener("scroll", () => { byId("tip").hidden = true; }, { passive: true });
}

main().catch(e => {
  const el = byId("error");
  el.textContent = e.message;
  el.hidden = false;
});
