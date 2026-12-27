"use strict";

const state = {
  samples: [],
  maxChars: 12000,
  demoEnabled: false,
};

function $(id) {
  return document.getElementById(id);
}

function setText(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}

function showError(msg) {
  const banner = $("error-banner");
  if (!banner) return;
  if (!msg) {
    banner.classList.add("hidden");
    banner.textContent = "";
  } else {
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === name);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  });
}

function renderSvgGraph(graph) {
  const svg = $("cpg-svg");
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const NS = "http://www.w3.org/2000/svg";
  const nodes = (graph && graph.nodes) || [];
  const edges = (graph && graph.edges) || [];

  if (!nodes.length) {
    const empty = document.createElementNS(NS, "text");
    empty.setAttribute("x", "320");
    empty.setAttribute("y", "180");
    empty.setAttribute("text-anchor", "middle");
    empty.setAttribute("fill", "#8b9bb4");
    empty.setAttribute("font-size", "13");
    empty.textContent = "No symbols parsed into CPG.";
    svg.appendChild(empty);
    return;
  }

  // Deterministic 3-row layered layout: modules -> classes -> functions
  const layers = {
    module: nodes.filter((n) => n.kind === "module"),
    class: nodes.filter((n) => n.kind === "class"),
    function: nodes.filter((n) => n.kind === "function"),
  };
  const yMap = { module: 52, class: 150, function: 268 };
  const positions = {};

  Object.entries(layers).forEach(([kind, items]) => {
    if (!items.length) return;
    const width = 560;
    const startX = 40;
    items.forEach((node, idx) => {
      const x = items.length === 1 ? 320 : startX + (width * idx) / (items.length - 1);
      const yOffset = kind === "function" && items.length > 4 ? (idx % 2 === 0 ? -18 : 26) : 0;
      positions[node.id] = { x, y: yMap[kind] + yOffset };
    });
  });

  // Arrow marker
  const defs = document.createElementNS(NS, "defs");
  const marker = document.createElementNS(NS, "marker");
  marker.setAttribute("id", "arrow");
  marker.setAttribute("viewBox", "0 0 10 10");
  marker.setAttribute("refX", "9");
  marker.setAttribute("refY", "5");
  marker.setAttribute("markerWidth", "6");
  marker.setAttribute("markerHeight", "6");
  marker.setAttribute("orient", "auto-start-reverse");
  const mPath = document.createElementNS(NS, "path");
  mPath.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
  mPath.setAttribute("fill", "#4b6080");
  marker.appendChild(mPath);
  defs.appendChild(marker);
  svg.appendChild(defs);

  // Draw edges
  edges.forEach((e) => {
    const a = positions[e.source];
    const b = positions[e.target];
    if (!a || !b) return;
    const line = document.createElementNS(NS, "line");
    line.setAttribute("x1", String(a.x));
    line.setAttribute("y1", String(a.y));
    line.setAttribute("x2", String(b.x));
    line.setAttribute("y2", String(b.y));
    const isCall = e.kind === "CALLS";
    line.setAttribute("stroke", isCall ? "#56d364" : "#3a4a63");
    line.setAttribute("stroke-width", isCall ? "2.2" : "1.2");
    if (!isCall) line.setAttribute("stroke-dasharray", "4,3");
    line.setAttribute("marker-end", "url(#arrow)");
    svg.appendChild(line);
  });

  // Draw nodes
  const colorMap = { module: "#d29922", class: "#a371f7", function: "#58a6ff" };
  nodes.forEach((n) => {
    const p = positions[n.id];
    if (!p) return;
    const g = document.createElementNS(NS, "g");
    g.style.cursor = "pointer";
    const fill = n.is_target ? "#ff7b72" : n.highlighted ? "#56d364" : colorMap[n.kind] || "#58a6ff";

    const circle = document.createElementNS(NS, "circle");
    circle.setAttribute("cx", String(p.x));
    circle.setAttribute("cy", String(p.y));
    circle.setAttribute("r", n.is_target ? "18" : n.kind === "function" ? "14" : "12");
    circle.setAttribute("fill", fill);
    circle.setAttribute("stroke", "#0b0f17");
    circle.setAttribute("stroke-width", "2.5");
    g.appendChild(circle);

    const txt = document.createElementNS(NS, "text");
    txt.setAttribute("x", String(p.x));
    txt.setAttribute("y", String(p.y + (n.kind === "function" ? 28 : -18)));
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", "#e6edf7");
    txt.setAttribute("font-size", "10.5");
    txt.setAttribute("font-family", "ui-monospace, monospace");
    const lbl = n.label.length > 22 ? n.label.slice(0, 20) + ".." : n.label;
    txt.textContent = lbl;
    g.appendChild(txt);

    g.addEventListener("click", () => {
      const preview = n.body_preview ? `\n${n.body_preview}` : "";
      setText("node-inspector", `[${n.kind.toUpperCase()}] ${n.signature}${preview}`);
      if (n.kind === "function") {
        $("target-input").value = n.label;
      }
    });
    svg.appendChild(g);
  });
}

function renderSecurityTable(secReport) {
  const tbody = $("sec-tbody");
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
  const findings = (secReport && secReport.findings) || [];
  setText(
    "sec-summary",
    `${secReport.valid ? "PASS" : "BLOCKED"} — ${secReport.summary} (${secReport.latency_ms.toFixed(3)} ms, parser: ${secReport.parser_backend})`
  );

  if (!findings.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted";
    td.textContent = "Zero security violations detected by Tree-sitter AST gate.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  findings.forEach((f) => {
    const tr = document.createElement("tr");
    const cRule = document.createElement("td");
    const ruleCode = document.createElement("code");
    ruleCode.textContent = f.rule_id;
    cRule.appendChild(ruleCode);

    const cSev = document.createElement("td");
    const sevPill = document.createElement("span");
    sevPill.className =
      f.severity === "CRITICAL" || f.severity === "HIGH" ? "pill pill-crit" : "pill pill-sim";
    sevPill.textContent = f.severity;
    cSev.appendChild(sevPill);

    const cPos = document.createElement("td");
    cPos.textContent = `${f.line}:${f.column}`;

    const cMsg = document.createElement("td");
    cMsg.textContent = f.message;

    const cSnip = document.createElement("td");
    const snipCode = document.createElement("code");
    snipCode.textContent = f.snippet || "";
    cSnip.appendChild(snipCode);

    tr.append(cRule, cSev, cPos, cMsg, cSnip);
    tbody.appendChild(tr);
  });
}

function renderKeyValues(containerId, obj) {
  const el = $(containerId);
  while (el.firstChild) el.removeChild(el.firstChild);
  Object.entries(obj).forEach(([k, v]) => {
    const dk = document.createElement("div");
    dk.className = "kv-key";
    dk.textContent = k;
    const dv = document.createElement("div");
    dv.className = "kv-val";
    dv.textContent = typeof v === "object" ? JSON.stringify(v) : String(v);
    el.append(dk, dv);
  });
}

async function refreshHealthAndMetrics() {
  try {
    const [hResp, rResp] = await Promise.all([fetch("/health"), fetch("/readyz")]);
    const hData = await hResp.json();
    const rData = await rResp.json();
    const badge = $("health-badge");
    badge.textContent = hResp.ok && rData.ready ? "HEALTH: OK" : "HEALTH: DEGRADED";
    badge.className = hResp.ok && rData.ready ? "badge badge-real" : "badge badge-err";
    renderKeyValues("health-details", {
      status: hData.status,
      version: hData.version,
      demo_mode: hData.demo_mode,
      uptime_seconds: hData.uptime_seconds,
      kuzudb_cpg: rData.checks.kuzudb_cpg,
      tree_sitter_security_gate: rData.checks.tree_sitter_security_gate,
      inference_backend_ready: rData.checks.inference_backend_ready,
    });
  } catch (err) {
    setText("health-badge", "HEALTH: ERROR");
  }

  if (state.demoEnabled) {
    try {
      const mResp = await fetch("/api/demo/metrics");
      if (mResp.ok) {
        const mData = await mResp.json();
        renderKeyValues("metrics-details", mData.metrics || {});
      }
    } catch (_) {
      /* ignore transient fetch errors */
    }
  }
}

async function runAnalysis() {
  showError("");
  const btn = $("run-btn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  try {
    const payload = {
      code_content: $("code-editor").value,
      target_function: $("target-input").value.trim() || null,
      max_hops: Number($("hops-select").value) || 2,
      prefix_code: $("prefix-input").value,
      suffix_code: $("suffix-input").value,
    };
    const resp = await fetch("/api/demo/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.detail || `Request failed (${resp.status})`);
      return;
    }

    renderSvgGraph(data.graph);
    const gs = data.cpg_stats;
    setText(
      "cpg-stats-line",
      `Modules: ${gs.modules} · Classes: ${gs.classes} · Functions: ${gs.functions} · CALLS: ${gs.calls_edges} · INHERITS: ${gs.inherits_edges}`
    );

    const p = data.cag_prefix;
    setText("kpi-cpg-latency", `${p.cold_latency_ms.toFixed(2)} / ${p.warm_latency_ms.toFixed(3)} ms`);
    const sec = data.security_report;
    setText("kpi-security", sec.valid ? "CLEAN" : `BLOCKED (${sec.finding_count})`);
    $("kpi-security").style.color = sec.valid ? "#56d364" : "#ff7b72";

    const simHit = (data.radix_simulation.second_request_hit_ratio * 100).toFixed(1);
    setText("kpi-kv", `${simHit}% (sim)`);

    const gov = data.governance;
    setText(
      "kpi-hitl",
      `${gov.confidence_score.toFixed(2)} · ${gov.requires_human_approval ? "HITL" : "AUTO"}`
    );

    renderSecurityTable(sec);
    setText("prefix-sha", p.prefix_sha256.slice(0, 16) + "...");
    setText("prefix-symbols", (p.symbols || []).join(", ") || "none");
    setText("prefix-output", p.prefix || "# (no matching function found in CPG)");

    const infBadge = $("infill-badge");
    infBadge.textContent = gov.is_fallback
      ? `SIMULATED: ${gov.backend_used}`
      : `LIVE: ${gov.backend_used}`;
    infBadge.className = gov.is_fallback ? "pill pill-sim" : "pill pill-real";

    setText(
      "verdict-strip",
      `Sandbox: ${gov.sandbox_valid ? "PASS" : "FAIL"} | Security: ${gov.security_valid ? "PASS" : "BLOCKED"} | Latency: ${gov.latency_ms.toFixed(3)} ms | HITL: ${gov.requires_human_approval}`
    );
    setText("infill-output", gov.infill_code || "");
    setText("backend-warning", gov.warning || "");

    await refreshHealthAndMetrics();
  } catch (err) {
    showError(`Network error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze & Run Pipeline";
  }
}

function loadSampleById(id) {
  const sample = state.samples.find((s) => s.id === id) || state.samples[0];
  if (!sample) return;
  $("code-editor").value = sample.code_content;
  $("target-input").value = sample.target_function || "";
  $("prefix-input").value = sample.prefix_code || "";
  $("suffix-input").value = sample.suffix_code || "";
  setText("char-count", `${sample.code_content.length} / ${state.maxChars} chars`);
}

async function init() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  const urlTab = new URLSearchParams(window.location.search).get("tab");
  if (urlTab) activateTab(urlTab);

  $("code-editor").addEventListener("input", () => {
    setText("char-count", `${$("code-editor").value.length} / ${state.maxChars} chars`);
  });
  $("sample-select").addEventListener("change", (e) => {
    loadSampleById(e.target.value);
    runAnalysis();
  });
  $("run-btn").addEventListener("click", runAnalysis);
  $("refresh-metrics-btn").addEventListener("click", refreshHealthAndMetrics);

  const demoMeta = document.querySelector('meta[name="aether-demo-mode"]');
  state.demoEnabled = demoMeta && demoMeta.content === "true";

  if (!state.demoEnabled) {
    showError("Demo mode is disabled on this server (set AETHER_DEMO_MODE=true to enable public interactive sandbox).");
    $("run-btn").disabled = true;
    await refreshHealthAndMetrics();
    return;
  }

  try {
    const infoResp = await fetch("/api/demo/info");
    const info = await infoResp.json();
    state.samples = info.samples || [];
    state.maxChars = info.max_code_chars || 12000;
    const sel = $("sample-select");
    state.samples.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.title;
      sel.appendChild(opt);
    });
    if (info.is_vllm_connected) {
      $("mode-badge").textContent = "MODE: LIVE vLLM";
      $("mode-badge").className = "badge badge-real";
    } else {
      $("mode-badge").textContent = "MODE: DEMO (NO GPU)";
      $("mode-badge").className = "badge badge-sim";
    }
    const urlSample = new URLSearchParams(window.location.search).get("sample");
    if (urlSample && state.samples.some((s) => s.id === urlSample)) {
      sel.value = urlSample;
      loadSampleById(urlSample);
    } else {
      loadSampleById(state.samples[0] && state.samples[0].id);
    }
    await runAnalysis();
  } catch (err) {
    showError(`Failed to initialize demo: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
