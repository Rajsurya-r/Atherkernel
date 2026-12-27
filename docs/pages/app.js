"use strict";

const DEFAULT_LIVE_API = "https://aetherkernel-demo.onrender.com";
let bundle = null;
let liveApiBase = "";

function $(id) { return document.getElementById(id); }
function setText(id, text) { const el = $(id); if (el) el.textContent = text; }

function showError(msg) {
  const b = $("error-banner");
  if (!msg) { b.classList.add("hidden"); b.textContent = ""; }
  else { b.textContent = msg; b.classList.remove("hidden"); }
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
}

function renderSvgGraph(graph) {
  const svg = $("cpg-svg");
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const NS = "http://www.w3.org/2000/svg";
  const nodes = (graph && graph.nodes) || [];
  const edges = (graph && graph.edges) || [];
  if (!nodes.length) return;

  const layers = {
    module: nodes.filter((n) => n.kind === "module"),
    class: nodes.filter((n) => n.kind === "class"),
    function: nodes.filter((n) => n.kind === "function"),
  };
  const yMap = { module: 52, class: 150, function: 268 };
  const positions = {};
  Object.entries(layers).forEach(([kind, items]) => {
    if (!items.length) return;
    items.forEach((n, i) => {
      const x = items.length === 1 ? 320 : 40 + (560 * i) / (items.length - 1);
      const yOff = kind === "function" && items.length > 4 ? (i % 2 === 0 ? -18 : 26) : 0;
      positions[n.id] = { x, y: yMap[kind] + yOff };
    });
  });

  const defs = document.createElementNS(NS, "defs");
  const marker = document.createElementNS(NS, "marker");
  marker.setAttribute("id", "arrow");
  marker.setAttribute("viewBox", "0 0 10 10");
  marker.setAttribute("refX", "9");
  marker.setAttribute("refY", "5");
  marker.setAttribute("markerWidth", "6");
  marker.setAttribute("markerHeight", "6");
  marker.setAttribute("orient", "auto-start-reverse");
  const mp = document.createElementNS(NS, "path");
  mp.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
  mp.setAttribute("fill", "#4b6080");
  marker.appendChild(mp);
  defs.appendChild(marker);
  svg.appendChild(defs);

  edges.forEach((e) => {
    const a = positions[e.source]; const b = positions[e.target];
    if (!a || !b) return;
    const line = document.createElementNS(NS, "line");
    line.setAttribute("x1", String(a.x)); line.setAttribute("y1", String(a.y));
    line.setAttribute("x2", String(b.x)); line.setAttribute("y2", String(b.y));
    const isCall = e.kind === "CALLS";
    line.setAttribute("stroke", isCall ? "#56d364" : "#3a4a63");
    line.setAttribute("stroke-width", isCall ? "2.2" : "1.2");
    if (!isCall) line.setAttribute("stroke-dasharray", "4,3");
    line.setAttribute("marker-end", "url(#arrow)");
    svg.appendChild(line);
  });

  const colorMap = { module: "#d29922", class: "#a371f7", function: "#58a6ff" };
  nodes.forEach((n) => {
    const p = positions[n.id]; if (!p) return;
    const g = document.createElementNS(NS, "g"); g.style.cursor = "pointer";
    const c = document.createElementNS(NS, "circle");
    c.setAttribute("cx", String(p.x)); c.setAttribute("cy", String(p.y));
    c.setAttribute("r", n.is_target ? "18" : n.kind === "function" ? "14" : "12");
    c.setAttribute("fill", n.is_target ? "#ff7b72" : n.highlighted ? "#56d364" : colorMap[n.kind] || "#58a6ff");
    c.setAttribute("stroke", "#0b0f17"); c.setAttribute("stroke-width", "2.5");
    g.appendChild(c);

    const t = document.createElementNS(NS, "text");
    t.setAttribute("x", String(p.x)); t.setAttribute("y", String(p.y + (n.kind === "function" ? 28 : -18)));
    t.setAttribute("text-anchor", "middle"); t.setAttribute("fill", "#e6edf7");
    t.setAttribute("font-size", "10.5"); t.setAttribute("font-family", "ui-monospace, monospace");
    t.textContent = n.label.length > 22 ? n.label.slice(0, 20) + ".." : n.label;
    g.appendChild(t);
    g.addEventListener("click", () => {
      setText("node-inspector", `[${n.kind.toUpperCase()}] ${n.signature}${n.body_preview ? "\n" + n.body_preview : ""}`);
    });
    svg.appendChild(g);
  });
}

function renderSample(data) {
  $("code-editor").value = data.code_content;
  setText("sample-desc", data.description || "Live backend analysis result");
  setText("target-line", `Target: ${data.target_function}`);
  const gs = data.cpg_stats;
  setText("cpg-stats-line", `Modules: ${gs.modules} · Classes: ${gs.classes} · Functions: ${gs.functions} · CALLS: ${gs.calls_edges} · INHERITS: ${gs.inherits_edges}`);
  renderSvgGraph(data.graph);

  const p = data.cag_prefix;
  setText("kpi-cpg-latency", `${p.cold_latency_ms.toFixed(2)} / ${p.warm_latency_ms.toFixed(3)} ms`);
  const sec = data.security_report;
  setText("kpi-security", sec.valid ? "CLEAN" : `BLOCKED (${sec.finding_count})`);
  $("kpi-security").style.color = sec.valid ? "#56d364" : "#ff7b72";
  setText("kpi-kv", `${(data.radix_simulation.second_request_hit_ratio * 100).toFixed(1)}% (sim)`);
  const gov = data.governance;
  setText("kpi-hitl", `${gov.confidence_score.toFixed(2)} · ${gov.requires_human_approval ? "HITL" : "AUTO"}`);

  setText("sec-summary", `${sec.valid ? "PASS" : "BLOCKED"} — ${sec.summary} (${sec.latency_ms.toFixed(3)} ms)`);
  const tbody = $("sec-tbody");
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
  const findings = sec.findings || [];
  if (!findings.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td"); td.colSpan = 5; td.className = "muted";
    td.textContent = "Zero security violations detected by Tree-sitter AST gate.";
    tr.appendChild(td); tbody.appendChild(tr);
  } else {
    findings.forEach((f) => {
      const tr = document.createElement("tr");
      const rTd = document.createElement("td"); const rc = document.createElement("code"); rc.textContent = f.rule_id; rTd.appendChild(rc);
      const sTd = document.createElement("td"); const sp = document.createElement("span");
      sp.className = f.severity === "CRITICAL" || f.severity === "HIGH" ? "pill pill-crit" : "pill pill-sim";
      sp.textContent = f.severity; sTd.appendChild(sp);
      const posTd = document.createElement("td"); posTd.textContent = `${f.line}:${f.column}`;
      const mTd = document.createElement("td"); mTd.textContent = f.message;
      const snTd = document.createElement("td"); const sc = document.createElement("code"); sc.textContent = f.snippet || ""; snTd.appendChild(sc);
      tr.append(rTd, sTd, posTd, mTd, snTd); tbody.appendChild(tr);
    });
  }

  setText("prefix-sha", p.prefix_sha256.slice(0, 16) + "...");
  setText("prefix-symbols", (p.symbols || []).join(", "));
  setText("prefix-output", p.prefix || "# (none)");
  setText("infill-badge", gov.is_fallback ? `SIMULATED: ${gov.backend_used}` : `LIVE: ${gov.backend_used}`);
  setText("verdict-strip", `Sandbox: ${gov.sandbox_valid ? "PASS" : "FAIL"} | Security: ${gov.security_valid ? "PASS" : "BLOCKED"} | Latency: ${gov.latency_ms.toFixed(3)} ms | HITL: ${gov.requires_human_approval}`);
  setText("infill-output", gov.infill_code || "");
}

function renderEvalTables(ev) {
  if (!ev || !ev.axis_a) return;
  setText("eval-meta", `Run UTC: ${ev.timestamp_utc} · Python ${ev.environment.python} · ${ev.environment.platform} · ${ev.environment.cpu_count} CPUs · ${ev.environment.ram_gb} GB RAM`);
  const wrap = $("eval-tables");
  while (wrap.firstChild) wrap.removeChild(wrap.firstChild);

  const sections = [
    ["Axis A — CPG & Deterministic CAG Prefix Reuse (Simulated 16-Tok Block KV Hit)", ev.axis_a.results, ["system", "mean_latency_ms", "p95_latency_ms", "peak_mem_kb", "dep_recall_2hop", "prefix_determinism_rate", "simulated_kv_block_hit_ratio"]],
    ["Axis B — Tree-sitter AST Security Gate (44 Snippets)", ev.axis_b.results, ["system", "precision", "recall", "f1", "accuracy", "fpr", "mean_latency_ms", "peak_mem_kb"]],
    ["Axis C — HumanEval-FIM (164 MIT Tasks, Real Unit Tests)", ev.axis_c.results, ["system", "pass_at_1", "ast_valid_rate", "security_clean_rate", "cfr_syntax_pct", "mean_gen_latency_ms", "peak_mem_kb"]],
    ["Axis D — DoRA vs LoRA Smoke Ablation (Tiny Qwen2Config, CPU)", ev.axis_d.results, ["method", "trainable_params", "magnitude_params", "initial_train_loss", "final_train_loss", "initial_val_loss", "final_val_loss", "duration_s", "adapter_size_kb"]],
  ];
  sections.forEach(([title, rows, cols]) => {
    const h = document.createElement("h3"); h.textContent = title; h.style.fontSize = "13px"; h.style.margin = "14px 0 6px";
    const tw = document.createElement("div"); tw.className = "table-wrap";
    const tbl = document.createElement("table");
    const thead = document.createElement("thead"); const htr = document.createElement("tr");
    cols.forEach((c) => { const th = document.createElement("th"); th.textContent = c; htr.appendChild(th); });
    thead.appendChild(htr); tbl.appendChild(thead);
    const tb = document.createElement("tbody");
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      cols.forEach((c) => { const td = document.createElement("td"); td.textContent = String(r[c]); tr.appendChild(td); });
      tb.appendChild(tr);
    });
    tbl.appendChild(tb); tw.appendChild(tbl); wrap.append(h, tw);
  });
}

async function connectLive(silent = false) {
  if (!silent) showError("");
  const raw = $("api-url-input").value.trim().replace(/\/+$/, "");
  if (!raw) return;
  try {
    const resp = await fetch(`${raw}/health`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    liveApiBase = raw;
    $("source-badge").textContent = `LIVE API v${data.version}`;
    $("source-badge").className = "badge badge-real";
    $("code-editor").readOnly = false;
    $("run-live-btn").classList.remove("hidden");
  } catch (err) {
    if (!silent) showError(`Could not reach live API (${raw}/health): ${err.message}`);
  }
}

async function runLive() {
  if (!liveApiBase) return;
  showError("");
  try {
    const resp = await fetch(`${liveApiBase}/api/demo/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code_content: $("code-editor").value }),
    });
    const data = await resp.json();
    if (!resp.ok) { showError(data.detail || `Live API error ${resp.status}`); return; }
    data.code_content = $("code-editor").value;
    renderSample(data);
  } catch (err) {
    showError(`Live API call failed: ${err.message}`);
  }
}

async function init() {
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => activateTab(b.dataset.tab)));
  $("connect-btn").addEventListener("click", () => connectLive(false));
  $("run-live-btn").addEventListener("click", runLive);
  if (!$("api-url-input").value) $("api-url-input").value = DEFAULT_LIVE_API;
  try {
    const resp = await fetch("demo_data.json");
    bundle = await resp.json();
    const sel = $("sample-select");
    bundle.samples.forEach((s) => {
      const o = document.createElement("option"); o.value = s.id; o.textContent = s.title; sel.appendChild(o);
    });
    sel.addEventListener("change", () => {
      const found = bundle.samples.find((s) => s.id === sel.value);
      if (found) renderSample(found);
    });
    renderSample(bundle.samples[0]);
    renderEvalTables(bundle.evaluation);
    // Auto-connect to the live Render backend silently (falls back to snapshot while waking)
    connectLive(true);
  } catch (err) {
    showError(`Failed to load demo_data.json: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
