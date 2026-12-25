"use strict";
const $ = (id) => document.getElementById(id);
const esc = (text) => String(text ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = (value) => (value == null ? "–" : String(Math.round(value * 100) / 100));
const state = { sort: "median", ascending: false };
let data;

function label(metric) {
  return metric === "overall" ? "Overall" : metric.replace(/_/g, " ");
}

// Rows for the current benchmark and score, most trusted view first.
function rows() {
  const models = data.models[$("benchmark").value] || {};
  const metric = $("metric").value;
  const query = $("search").value.trim().toLowerCase();
  const minimum = Number($("min-papers").value);
  const out = [];
  for (const [key, model] of Object.entries(models)) {
    const summary = model.metrics[metric];
    if (!summary || summary.papers < minimum) continue;
    if (query && !model.name.toLowerCase().includes(query) && !key.includes(query)) continue;
    out.push({ key, model, summary });
  }
  const sign = state.ascending ? 1 : -1;
  return out.sort((a, b) => sign * (a.summary[state.sort] - b.summary[state.sort]) || b.summary.papers - a.summary.papers);
}

// Every report on a shared score axis; the pile at the most printed value is highlighted.
function strip(summary, domain) {
  const [lo, hi] = domain, width = 240, x = (v) => 6 + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * (width - 12);
  // one bar per 3px bucket; height grows with the log of how many papers land there, so none are dropped
  const piles = new Map(), same = new Set(summary.same);
  for (const [paper, value] of Object.entries(summary.reports)) {
    const slot = Math.round(x(value) / 3), pile = piles.get(slot) || { count: 0, same: false };
    piles.set(slot, { count: pile.count + 1, same: pile.same || same.has(paper) });
  }
  let dots = "";
  for (const [slot, pile] of piles) {
    const height = Math.min(17, 3 + 3 * Math.log2(pile.count));
    dots += `<rect class="${pile.same ? "same" : ""}" x="${slot * 3 - 1.2}" y="${(19.5 - height).toFixed(1)}" width="2.4" height="${height.toFixed(1)}" rx="1.2"/>`;
  }
  const m = x(summary.median).toFixed(1);
  return `<svg class="strip" viewBox="0 0 ${width} 22" role="img" aria-label="${summary.papers} reports from ${fmt(summary.min)} to ${fmt(summary.max)}"><line x1="6" x2="${width - 6}" y1="20" y2="20"/>${dots}<path d="M${m} 1v4"/></svg>`;
}

function render() {
  const benchmark = data.benchmarks[$("benchmark").value];
  const official = typeof benchmark.official === "string" ? { "": benchmark.official } : benchmark.official || {};
  const links = [
    ...Object.entries(official).map(([name, url]) => [`Official ${name} leaderboard`.replace("  ", " "), url, "Kept by the benchmark's authors"]),
    benchmark.paperswithcode && ["Papers with Code", benchmark.paperswithcode, "Each paper's own reported result, kept by Hugging Face"],
    benchmark.paper && ["Benchmark paper", benchmark.paper, ""],
  ];
  $("links").innerHTML = links.filter(Boolean).map(([text, url, title]) => `<a href="${esc(url)}" title="${title}" target="_blank" rel="noopener">${text} ↗</a>`).join(" · ");
  // benchmarks whose authors keep a fixed-protocol leaderboard are linked, not collected here
  $("board").hidden = benchmark.external;
  for (const id of ["metric", "min-papers", "search"]) $(id).disabled = benchmark.external;
  if (benchmark.external) {
    $("summary").textContent = `Results for ${benchmark.name} are kept on its official leaderboard and are not collected here.`;
    history.replaceState(null, "", `?${new URLSearchParams({ b: $("benchmark").value })}`);
    return;
  }
  const list = rows();
  // every strip shares the span of the rows on screen, so dots are comparable down the column
  const lo = Math.min(...list.map((row) => row.summary.min)), hi = Math.max(...list.map((row) => row.summary.max));
  const domain = list.length ? [lo - (hi - lo) * 0.03, hi + (hi - lo) * 0.03 + 1e-9] : [0, 1];
  document.querySelector(".strip-head").textContent = list.length ? `Every report (${fmt(lo)} to ${fmt(hi)})` : "Every report";
  $("rows").innerHTML = list.map(({ key, model, summary }) => {
    // "same" needs at least two papers printing one value; everything else is an "other" report
    const shared = summary.common_papers > 1;
    const rest = Object.entries(summary.reports).filter(([paper]) => !summary.same.includes(paper)).map(([, value]) => value);
    const span = rest.length ? (Math.min(...rest) === Math.max(...rest) ? fmt(rest[0]) : `${fmt(Math.min(...rest))}–${fmt(Math.max(...rest))}`) : "";
    const same = shared ? `<span class="same">${fmt(summary.common)} × ${summary.common_papers}</span>` : `<span class="none">–</span>`;
    const other = rest.length && summary.papers > 1 ? `<span class="other">${rest.length} (${span})</span>` : `<span class="none">–</span>`;
    // where the row comes from: the paper that introduced the model, and the one paper reporting it if only one does
    const title = (id) => esc((data.papers[id] || {}).title || `arXiv:${id}`);
    const link = (id) => `<a href="https://arxiv.org/abs/${esc(id)}" target="_blank" rel="noopener">${title(id)}</a>`;
    const only = summary.papers === 1 ? Object.keys(summary.reports)[0] : null;
    const origin = model.paper ? `From ${link(model.paper)}` : "";
    const source = only && only !== model.paper ? `Reported in ${link(only)}` : "";
    const where = [origin, source].filter(Boolean).join(" · ");
    return `<tr data-key="${esc(key)}" tabindex="0"><td class="model">${esc(model.name)}${where ? `<small>${where}</small>` : ""}</td><td class="num median">${fmt(summary.median)}</td><td class="num">${summary.papers}</td><td>${same}</td><td>${other}</td><td class="num">${fmt(summary.first_party)}</td><td class="strip-cell">${strip(summary, domain)}</td></tr>`;
  }).join("");
  const reports = list.reduce((n, row) => n + row.summary.papers, 0);
  $("summary").textContent = `${list.length} models, ${reports} reports. Click a row for the papers.`;
  for (const button of document.querySelectorAll("th button")) {
    if (button.dataset.sort === state.sort) button.setAttribute("aria-sort", state.ascending ? "ascending" : "descending");
    else button.removeAttribute("aria-sort");
  }
  const params = new URLSearchParams({ b: $("benchmark").value, m: $("metric").value, n: $("min-papers").value });
  if ($("search").value) params.set("q", $("search").value);
  history.replaceState(null, "", `?${params}`);
}

function fillMetrics(preferred) {
  const metrics = data.benchmarks[$("benchmark").value].metrics;
  $("metric").innerHTML = metrics.map((m) => `<option value="${esc(m)}">${esc(label(m))}</option>`).join("");
  if (metrics.includes(preferred)) $("metric").value = preferred;
}

function detail(key) {
  const model = data.models[$("benchmark").value][key], summary = model.metrics[$("metric").value];
  $("detail-title").textContent = `${model.name} · ${data.benchmarks[$("benchmark").value].name} · ${label($("metric").value)}`;
  const body = Object.entries(summary.reports).sort((a, b) => b[1] - a[1]).map(([id, value]) => {
    const paper = data.papers[id] || {};
    const venue = paper.venue && !/arxiv/i.test(paper.venue) ? `<span class="tag">${esc(paper.venue)}</span>` : "";
    const cited = paper.citations != null ? `<span class="tag">${paper.citations} citations</span>` : "";
    const source = summary.sources?.[id];
    const evidence = source ? `<br><a href="${esc(source.url)}" target="_blank" rel="noopener">Reviewed source ↗</a> · ${esc(source.note)}` : "";
    const tags = (id === model.paper ? `<span class="tag">own paper</span>` : "") + venue + cited + evidence;
    const cls = summary.same.includes(id) ? "same" : "other";
    return `<tr><td class="num ${cls}">${fmt(value)}</td><td><a href="https://arxiv.org/abs/${esc(id)}" target="_blank" rel="noopener">${esc(paper.title || id)}</a>${tags}</td><td>${esc((paper.date || "").slice(0, 7))}</td></tr>`;
  }).join("");
  $("detail-body").innerHTML = `<p>${summary.papers} papers; median ${fmt(summary.median)}.</p><table><tbody>${body}</tbody></table>`;
  $("detail").showModal();
}

async function main() {
  try {
    data = await (await fetch("data.json")).json();
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = "Could not load the data.";
    return;
  }
  const params = new URLSearchParams(location.search);
  const group = (label, external) => `<optgroup label="${label}">` + Object.entries(data.benchmarks).filter(([, b]) => b.external === external)
    .map(([key, b]) => `<option value="${esc(key)}">${esc(b.name)}${external ? " ↗" : ""}</option>`).join("") + "</optgroup>";
  $("benchmark").innerHTML = group("Scores collected here", false) + group("Official leaderboard only", true);
  $("benchmark").value = params.get("b") in data.benchmarks ? params.get("b") : "libero" in data.benchmarks ? "libero" : $("benchmark").value;
  fillMetrics(params.get("m"));
  if (params.get("n")) $("min-papers").value = params.get("n");
  $("search").value = params.get("q") || "";
  $("updated").textContent = `${data.papers_read} of ${data.papers_trusted} eligible papers processed so far. Updated ${data.generated}.`;
  $("benchmark").addEventListener("change", () => { fillMetrics(); render(); });
  for (const id of ["metric", "min-papers"]) $(id).addEventListener("change", render);
  $("search").addEventListener("input", render);
  for (const button of document.querySelectorAll("th button")) {
    button.addEventListener("click", () => {
      state.ascending = state.sort === button.dataset.sort ? !state.ascending : false;
      state.sort = button.dataset.sort;
      render();
    });
  }
  $("rows").addEventListener("click", (event) => { const row = event.target.closest("tr"); if (row && !event.target.closest("a")) detail(row.dataset.key); });
  $("rows").addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target.dataset.key) detail(event.target.dataset.key); });
  $("close-detail").addEventListener("click", () => $("detail").close());
  $("detail").addEventListener("click", (event) => { if (event.target === $("detail")) $("detail").close(); });
  render();
}
main();
