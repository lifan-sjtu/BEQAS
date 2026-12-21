"use strict";

const $ = (id) => document.getElementById(id);
const GATES = ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "swap"];
const TWO = new Set(["cx", "cz", "swap"]);
const NAMES = {
  maxcut: "最大割",
  cover: "最小顶点覆盖",
  mis: "最大独立集",
  binary: "对角 Ising",
  state: "目标态",
  distribution: "目标分布",
  hamiltonian: "Hamiltonian",
};

let task = null;
let current = null;
let request = 0;

const num = (id) => Number($(id).value);
const write = (id, value) => { $(id).textContent = value; };
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
));
const fmt = (value, digits = 5) => {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return Number(number.toFixed(digits)).toString();
};
const pct = (value, digits = 2) => {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return (100 * number).toFixed(digits) + "%";
};
const clock = (seconds) => (Number.isFinite(Number(seconds)) ? fmt(seconds, 2) + " s" : "—");

function kindOf(t) {
  const o = t?.objective || {};
  if (t?.version === 1 || o.type === "diagonal_ising") return t?.decoder?.type || "graph";
  return o.type || "graph";
}

function title(t) {
  const kind = kindOf(t);
  return (NAMES[kind] || "量子任务") + " · " + t.n_qubits + " 比特";
}

function summaryText(t) {
  const o = t.objective || {};
  if (o.terms) {
    return title(t) + " · " + (o.direction || "min") + " H / " + o.terms.length + " 个 Pauli 项";
  }
  if (o.type === "state") return title(t) + " · 投影保真度";
  if (o.type === "distribution") return title(t) + " · 1 − TV 距离";
  return title(t);
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail;
    try {
      detail = await response.json();
    } catch {
      detail = await response.text();
    }
    throw Error(typeof detail === "string" ? detail : (detail.error || JSON.stringify(detail)));
  }
  return response.json();
}

function statusMsg(error) {
  write("status", error?.message || String(error));
}

function downloadLink(id, text, name) {
  const link = $(id);
  if (link.dataset.url) URL.revokeObjectURL(link.dataset.url);
  const url = URL.createObjectURL(new Blob([text], { type: "application/octet-stream" }));
  link.href = url;
  link.download = name;
  link.dataset.url = url;
}

function toggle(containerId, label, value, active) {
  const button = document.createElement("button");
  button.type = "button";
  button.value = value;
  button.title = label;
  button.setAttribute("aria-label", label);
  const set = (on) => {
    button.setAttribute("aria-pressed", String(on));
    button.textContent = containerId === "matrix" ? (on ? "●" : "·") : label;
  };
  set(active);
  button.onclick = () => {
    set(button.getAttribute("aria-pressed") !== "true");
    if (containerId === "matrix") $("top").selectedIndex = 4;
  };
  $(containerId).append(button);
}

function currentEdges() {
  return [...$("matrix").querySelectorAll("button[aria-pressed='true']")]
    .map((button) => button.value.split(",").map(Number));
}

function topologyIndex(n, edges) {
  if (!edges.length) return 3;
  const line = edges.length === 2 * (n - 1) && edges.every(([a, b]) => Math.abs(a - b) === 1);
  if (line) return 0;
  const full = n * (n - 1);
  if (edges.length === full) return 2;
  const ring = edges.length === 2 * n
    && edges.every(([a, b]) => Math.abs(a - b) === 1 || Math.abs(a - b) === n - 1);
  if (ring) return 1;
  return 4;
}

function grid(edges = null) {
  if (!task?.n_qubits) return;
  const n = task.n_qubits;
  const matrix = $("matrix");
  const preset = $("top").selectedIndex;
  const chosen = edges ? new Set(edges.map(([a, b]) => a + "," + b)) : null;
  matrix.style.gridTemplateColumns = "repeat(" + (n + 1) + ", minmax(0, 1fr))";
  matrix.replaceChildren();
  const label = (text) => {
    const small = document.createElement("small");
    small.textContent = text;
    matrix.append(small);
  };
  label("→");
  for (let j = 0; j < n; j++) label(String(j));
  for (let i = 0; i < n; i++) {
    label(String(i));
    for (let j = 0; j < n; j++) {
      if (i === j) {
        const empty = document.createElement("span");
        empty.textContent = "—";
        matrix.append(empty);
        continue;
      }
      const on = chosen
        ? chosen.has(i + "," + j)
        : preset === 2
          || (preset === 0 && Math.abs(i - j) === 1)
          || (preset === 1 && (Math.abs(i - j) === 1 || Math.abs(i - j) === n - 1));
      toggle("matrix", i + " → " + j, i + "," + j, on);
    }
  }
}

function fields(t) {
  const o = t.objective || {};
  let kind = kindOf(t);
  if (!["graph", "hamiltonian", "state", "distribution"].includes(kind)) kind = "graph";
  $("kind").value = kind;
  const isGraph = kind === "graph";
  $("json").hidden = !isGraph;
  $("jsonLabel").hidden = !isGraph;
  $("params").hidden = isGraph;
  $("json").value = JSON.stringify(t, null, 2);
  $("n").value = t.n_qubits;
  $("direction").hidden = $("constant").hidden = kind !== "hamiltonian";
  $("dir").value = o.direction || "min";
  $("offset").value = o.offset ?? 0;
  write(
    "help",
    isGraph
      ? "直接编辑下方任务 JSON。图问题可使用 version 1 任务，或 version 2 的 diagonal_ising 目标。"
      : kind === "state"
        ? "填 zero、plus、ghz、w、基态串，或空格分隔 2ⁿ 个复振幅，例如 1 0 0 1j。"
        : kind === "distribution"
          ? "按计算基顺序填 2ⁿ 个非负权重，逗号或空格分隔，提交时自动归一化。"
          : "每行写“系数 Pauli串”，例如 -1 XX。支持 I X Y Z；恒等项请合并到常数偏移。"
  );
  if (isGraph) {
    $("values").value = "";
  } else if (o.terms) {
    $("values").value = o.terms.map(([coefficient, pauli]) => coefficient + " " + pauli).join("\n");
  } else if (Array.isArray(o.target)) {
    $("values").value = o.target.join(" ");
  } else {
    $("values").value = o.target ?? "";
  }
  write("notice", "");
}

function load(t, c = null) {
  const previous = task;
  task = t;
  const n = t.n_qubits;
  write("summary", summaryText(t));
  downloadLink("save", JSON.stringify(t, null, 2), "task.json");
  if (c) {
    $("initial").value = c.initial ?? "0".repeat(n);
    $("seed").value = c.seed ?? 42;
    $("budget").value = c.budget ?? 30000;
    $("steps").value = c.steps ?? 1;
    $("depth").value = c.depth ?? 20;
    $("limit").value = c.limit ?? 16;
    const gates = Array.isArray(c.gates) ? c.gates : [];
    $("gates").replaceChildren();
    for (const gate of GATES) toggle("gates", gate.toUpperCase(), gate, gates.includes(gate));
    const edges = Array.isArray(c.edges) ? c.edges : [];
    $("top").selectedIndex = topologyIndex(n, edges);
    grid(edges);
  } else if (previous?.n_qubits !== n) {
    $("initial").value = "0".repeat(n);
    $("top").selectedIndex = 0;
    grid();
  } else {
    grid(currentEdges());
  }
}

function openEdit(agent = false) {
  if (!task) return;
  fields(task);
  $("agentBox").open = agent;
  $("editor").showModal();
}

async function applyTask(t) {
  await api("/validate", { task: t });
  load(t);
  $("preset").value = "";
  $("editor").close();
  write("status", "任务已更新，请核对资源；右侧保留上一次结果。");
}

function draw(d) {
  const n = d.config.n;
  const gates = d.gates || [];
  const layers = Array(n).fill(0);
  const placed = [];
  let maxLayer = 0;
  for (const [gate, a, b] of gates) {
    const wires = TWO.has(gate) ? [a, b] : [a];
    const layer = 1 + Math.max(...wires.map((q) => layers[q]));
    for (const q of wires) layers[q] = layer;
    placed.push({ gate, a, b, layer });
    maxLayer = Math.max(maxLayer, layer);
  }

  const lane = 46;
  const top = 28;
  const left = 58;
  const gateWidth = 56;
  const gap = 18;
  const width = Math.max(560, left + Math.max(1, maxLayer) * (gateWidth + gap) + 92);
  const height = top + n * lane + 24;
  const y = (q) => top + q * lane;
  const x = (layer) => left + (layer - 1) * (gateWidth + gap) + gateWidth / 2;
  const font = "Segoe UI, PingFang SC, Microsoft YaHei, sans-serif";
  const mono = "Consolas, ui-monospace, monospace";

  let svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="' + height
    + '" viewBox="0 0 ' + width + " " + height
    + '" role="img" aria-label="冻结后的量子线路">';
  for (let q = 0; q < n; q++) {
    svg += '<text x="10" y="' + (y(q) + 4) + '" fill="#62716a" font-family="' + mono
      + '" font-size="11">q' + q + "</text>";
    svg += '<line x1="42" y1="' + y(q) + '" x2="' + (width - 16) + '" y2="' + y(q)
      + '" stroke="#cad5ce" stroke-width="1"/>';
  }

  for (const { gate, a, b, layer } of placed) {
    const cx = x(layer);
    const label = gate + " q" + a + (TWO.has(gate) ? " q" + b : "");
    if (TWO.has(gate)) {
      svg += '<g><title>' + esc(label) + "</title>";
      svg += '<line x1="' + cx + '" y1="' + y(a) + '" x2="' + cx + '" y2="' + y(b)
        + '" stroke="#577a6c" stroke-width="1.6"/>';
      if (gate === "cx") {
        svg += '<circle cx="' + cx + '" cy="' + y(a) + '" r="4" fill="#0e6656"/>';
        svg += '<circle cx="' + cx + '" cy="' + y(b)
          + '" r="9" fill="#fff" stroke="#0e6656" stroke-width="1.6"/>';
        svg += '<path d="M' + (cx - 6) + " " + y(b) + "H" + (cx + 6) + "M" + cx + " "
          + (y(b) - 6) + "V" + (y(b) + 6) + '" stroke="#0e6656" stroke-width="1.6"/>';
      } else if (gate === "cz") {
        svg += '<circle cx="' + cx + '" cy="' + y(a) + '" r="4" fill="#0e6656"/>';
        svg += '<circle cx="' + cx + '" cy="' + y(b)
          + '" r="9" fill="#fff" stroke="#0e6656" stroke-width="1.6"/>';
        svg += '<text x="' + cx + '" y="' + (y(b) + 4)
          + '" text-anchor="middle" fill="#0e6656" font-family="' + mono
          + '" font-size="11" font-weight="700">Z</text>';
      } else {
        for (const q of [a, b]) {
          svg += '<text x="' + cx + '" y="' + (y(q) + 5)
            + '" text-anchor="middle" fill="#0e6656" font-family="' + font
            + '" font-size="20" font-weight="700">×</text>';
        }
      }
      svg += "</g>";
      continue;
    }
    const angle = typeof b === "number" ? fmt(b, 4) : null;
    svg += '<g><title>' + esc(label + (angle ? " (" + angle + ")" : "")) + "</title>";
    svg += '<rect x="' + (cx - gateWidth / 2) + '" y="' + (y(a) - 19) + '" width="' + gateWidth
      + '" height="38" rx="6" fill="#0e6656"/>';
    svg += '<text x="' + cx + '" y="' + (y(a) + (angle ? -1 : 4))
      + '" text-anchor="middle" fill="#fff" font-family="' + mono
      + '" font-size="11" font-weight="700">' + esc(gate.toUpperCase());
    if (angle) {
      svg += '<tspan x="' + cx + '" dy="12" font-size="9" font-weight="400">' + esc(angle) + "</tspan>";
    }
    svg += "</text></g>";
  }
  svg += "</svg>";
  $("circuit").innerHTML = svg;
}

function network(d) {
  const n = d.config.n;
  const bits = d.bits;
  const kind = d.config.kind;
  if (!bits) return;
  const points = Array.from({ length: n }, (_, i) => [
    210 + 145 * Math.cos((i * 2 * Math.PI) / n),
    124 + 95 * Math.sin((i * 2 * Math.PI) / n),
  ]);
  let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 250" role="img" aria-label="问题图与解码结果">';
  for (const [i, j, weight] of d.edges || []) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[j];
    const crossing = bits[i] !== bits[j];
    const stroke = crossing && kind === "maxcut" ? "#0e6656" : "#c4d0c8";
    svg += '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2
      + '" stroke="' + stroke + '" stroke-width="' + (crossing ? "2.6" : "2") + '">'
      + "<title>" + esc(i) + " — " + esc(j) + " · " + esc(weight) + "</title></line>";
  }
  points.forEach(([x, y], i) => {
    const fill = bits[i] === "1" ? "#0e6656" : "#3c6f9c";
    svg += '<circle cx="' + x + '" cy="' + y + '" r="16" fill="' + fill + '" stroke="#fff" stroke-width="2"/>';
    svg += '<text x="' + x + '" y="' + (y + 5)
      + '" text-anchor="middle" fill="#fff" font-family="Segoe UI, sans-serif" font-size="12" font-weight="700">'
      + i + "</text>";
  });
  svg += "</svg>";
  svg += '<small>问题图 · 蓝色 0，绿色 1。最大割中绿色连线为跨组边。</small>';
  $("graph").innerHTML = svg;
}

function drawChart(d, sign, kind) {
  const trace = Array.isArray(d.trace) ? d.trace : [];
  if (!trace.length) {
    $("chart").innerHTML = '<p class="empty-state">这份记录没有搜索轨迹。</p>';
    return;
  }
  const xMax = Math.max(1, d.spent - d.final);
  const values = trace.map(([, y]) => sign * y);
  let low = Math.min(...values);
  let high = Math.max(...values);
  if (!Number.isFinite(low) || !Number.isFinite(high)) {
    $("chart").innerHTML = '<p class="empty-state">轨迹数据无法绘制。</p>';
    return;
  }
  if (low === high) {
    const pad = Math.max(0.1, Math.abs(low) * 0.05);
    low -= pad;
    high += pad;
  }
  const width = 480;
  const height = 200;
  const ml = 62;
  const mr = 12;
  const mt = 14;
  const mb = 30;
  const sx = (x) => ml + (width - ml - mr) * Math.min(1, Math.max(0, x / xMax));
  const sy = (y) => height - mb - (height - mt - mb) * ((y - low) / (high - low));
  const path = trace.map(([x, y], i) => (i ? "L" : "M") + sx(x).toFixed(1) + " " + sy(sign * y).toFixed(1)).join(" ");
  let marks = "";
  for (let i = 0; i < 3; i++) {
    const fraction = i / 2;
    const value = low + (high - low) * fraction;
    const py = sy(value);
    marks += '<line x1="' + ml + '" y1="' + py + '" x2="' + (width - mr) + '" y2="' + py
      + '" stroke="#e4ebe6" stroke-width="1"/>';
    marks += '<text x="' + (ml - 8) + '" y="' + (py + 4)
      + '" text-anchor="end" fill="#62716a" font-family="Consolas, monospace" font-size="10">'
      + fmt(value, 3) + "</text>";
  }
  const last = trace[trace.length - 1];
  const lastX = sx(last[0]);
  const lastY = sy(sign * last[1]);
  const metric = ({ state: "投影保真度 ↑", distribution: "分布相似度 ↑" }[kind])
    || ((d.config?.task?.objective?.direction === "min") ? "能量 ↓" : "能量 ↑");
  write("metric", metric);
  $("chart").innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + width + " " + height
    + '" role="img" aria-label="搜索收敛曲线">' + marks
    + '<line x1="' + ml + '" y1="' + (height - mb) + '" x2="' + (width - mr) + '" y2="' + (height - mb)
    + '" stroke="#cad5ce" stroke-width="1"/>'
    + '<text x="' + ml + '" y="' + (height - 10)
    + '" fill="#62716a" font-family="Consolas, monospace" font-size="10">0</text>'
    + '<text x="' + (width - mr) + '" y="' + (height - 10)
    + '" text-anchor="end" fill="#62716a" font-family="Consolas, monospace" font-size="10">'
    + xMax.toLocaleString() + " shots</text>"
    + '<path d="' + path + '" fill="none" stroke="#0e6656" stroke-width="2.4" stroke-linejoin="round"/>'
    + '<circle cx="' + lastX + '" cy="' + lastY + '" r="3.5" fill="#0e6656" stroke="#fff" stroke-width="1.5"/>'
    + "</svg>";
}

function render(d) {
  current = d;
  const c = d.config;
  const t = c.task;
  const kind = c.kind || kindOf(t);
  const isGraph = !["state", "distribution", "hamiltonian"].includes(kind);
  const sign = t.objective?.direction === "min" ? -1 : 1;
  const events = Array.isArray(d.events) ? d.events : [];
  const costs = d.costs || {};
  const confirmed = d.confirmed;
  const result = confirmed ?? (d.mean != null ? d.mean * sign : d.value ?? 0);
  const budget = c.budget || 1;

  write("heading", title(t));
  write("meta", (d.engine || "历史版本") + " · Seed " + c.seed);
  draw(d);
  const resourceBits = [
    d.bits ? "|" + d.bits + "⟩" : null,
    "初态 " + c.initial,
    (d.gates?.length || 0) + " 个门",
    "深度 " + d.depth + " / " + c.depth,
    "双比特 " + d.two + " / " + c.limit,
    clock(d.seconds),
  ].filter(Boolean);
  write("resources", resourceBits.join(" · "));

  let primaryLabel;
  let primaryValue;
  let primaryNote;
  if (kind === "state") {
    primaryLabel = "独立复测保真度";
    primaryValue = pct(result);
    primaryNote = "冻结后 10% 预留预算";
  } else if (kind === "distribution") {
    primaryLabel = "独立复测相似度";
    primaryValue = pct(result);
    primaryNote = "1 − 总变差距离";
  } else if (kind === "hamiltonian") {
    primaryLabel = "独立复测能量";
    primaryValue = fmt(result);
    primaryNote = "冻结后 10% 预留预算";
  } else {
    primaryLabel = "复测期望值";
    primaryValue = fmt(result);
    primaryNote = "最小化目标已换算为能量";
  }

  let secondLabel;
  let secondValue;
  let secondNote;
  if (isGraph) {
    secondLabel = "最优命中率";
    secondValue = pct(d.probability);
    secondNote = d.bits ? "最佳比特串 " + d.bits : "未采到可行解";
  } else if (kind === "state") {
    secondLabel = "离线理想保真度";
    secondValue = d.ideal != null ? pct(d.ideal) : "—";
    secondNote = "仅在冻结后计算";
  } else if (kind === "distribution") {
    secondLabel = "离线理想相似度";
    secondValue = d.ideal != null ? pct(d.ideal) : "—";
    secondNote = "仅在冻结后计算";
  } else {
    secondLabel = "离线理想能量";
    secondValue = d.ideal != null ? fmt(d.ideal) : "—";
    secondNote = d.optimum != null ? "本征下界/上界 " + fmt(d.optimum) : "仅在冻结后计算";
  }

  const stats = [
    [primaryLabel, primaryValue, primaryNote],
    [secondLabel, secondValue, secondNote],
    ["实际 shots", d.spent.toLocaleString(), "预算 " + budget.toLocaleString() + " shots"],
    ["预算利用率", pct(d.spent / budget), "独立确认 " + d.final.toLocaleString() + " shots"],
  ];
  $("stats").innerHTML = stats.map(([label, value, note]) => (
    '<div class="metric"><small>' + esc(label) + "</small><b>" + esc(value) + "</b><span>"
    + esc(note) + "</span></div>"
  )).join("");

  downloadLink("download", JSON.stringify(d, null, 2), "design.json");
  downloadLink("qasm", d.qasm || "", "design.qasm");
  write("code", JSON.stringify({ task: c.task, resources: c }, null, 2) + "\n\n" + (d.qasm || ""));

  drawChart(d, sign, kind);
  const spsaSteps = events.filter((event) => event.purpose === "spsa+").length;
  const refineSteps = events.filter((event) => event.purpose === "refine").length;
  const starts = events.filter((event) => event.purpose === "initial").length;
  write(
    "legend",
    (d.trace?.length || 0) + " 次选优记录 · " + spsaSteps + " 步 SPSA · "
    + refineSteps + " 次 M2 复评 · " + starts + " 个初始候选"
  );

  let budgetParts;
  if (d.costs) {
    budgetParts = [
      { label: "初始与筛选", value: (costs.initial || 0) + (costs.screen || 0), color: "#0e6656" },
      { label: "SPSA 扰动", value: (costs["spsa+"] || 0) + (costs["spsa-"] || 0), color: "#3c6f9c" },
      { label: "M2 复评", value: costs.refine || 0, color: "#5a8a7a" },
      { label: "最终确认", value: d.final, color: "#a96518" },
      { label: "未使用", value: Math.max(0, c.budget - d.spent), color: "#d9e0db" },
    ];
  } else {
    budgetParts = [
      { label: "旧版搜索", value: Math.max(0, d.spent - d.final), color: "#0e6656" },
      { label: "最终确认", value: d.final, color: "#a96518" },
      { label: "未使用", value: Math.max(0, c.budget - d.spent), color: "#d9e0db" },
    ];
  }
  $("bars").innerHTML = budgetParts.map((part) => (
    '<span style="background:' + part.color + ";width:" + Math.max(0, 100 * part.value / budget)
    + '%" title="' + esc(part.label + " " + part.value + " shots") + '"></span>'
  )).join("");
  $("cost").innerHTML = budgetParts.map((part) => (
    '<div class="budget-row"><i style="background:' + part.color + '"></i><span>' + esc(part.label)
    + "</span><code>" + part.value.toLocaleString() + "</code><span>"
    + pct(part.value / budget, 1) + "</span></div>"
  )).join("");
  write("used", "预算上限 " + budget.toLocaleString() + " shots · 独立确认 " + d.final.toLocaleString() + " shots");

  $("graph").replaceChildren();
  $("histogram").replaceChildren();
  let note = "独立确认 " + d.final.toLocaleString() + " shots";
  if (isGraph) {
    if (d.bits) {
      network(d);
      const members = (value) => [...d.bits].flatMap((bit, i) => (bit === value ? [i] : [])).join(", ");
      const ratio = kind === "cover" ? d.optimum / d.value : d.value / d.optimum;
      note = d.bits + " · ";
      if (kind === "maxcut") note += "A {" + members("0") + "} B {" + members("1") + "}";
      else if (kind === "binary") note += "对角 Ising 解码";
      else note += "选中 {" + members("1") + "}";
      note += " · 最好值 " + fmt(d.value * (kind === "binary" ? sign : 1))
        + " / 经典最优 " + fmt(d.optimum * (kind === "binary" ? sign : 1));
      if (kind !== "binary" && Number.isFinite(ratio)) note += " · 近似比 " + pct(ratio);
      note += " · 独立确认 " + d.final.toLocaleString() + " shots";
    } else {
      note += " · 未采到可行解";
    }
  } else if (kind === "hamiltonian") {
    note = "复测能量 " + fmt(result);
    if (d.ideal != null) {
      note += " · 离线理想 " + fmt(d.ideal);
      if (d.optimum != null) note += " · 经典最优 " + fmt(d.optimum);
      if (d.distance != null) note += " · 距离 " + fmt(d.distance);
    } else {
      note += " · 精确诊断仅在冻结后报告";
    }
    note += " · 独立确认 " + d.final.toLocaleString() + " shots";
  } else if (kind === "state") {
    note = "投影保真度 " + pct(result);
    if (d.ideal != null) note += " · 离线理想 " + pct(d.ideal);
    note += " · 独立确认 " + d.final.toLocaleString() + " shots";
  } else {
    note = "相似度 1 − TV = " + pct(result);
    if (d.ideal != null) note += " · 离线理想 " + pct(d.ideal);
    note += " · 独立确认 " + d.final.toLocaleString() + " shots";
  }
  write("answer", note);

  const counts = d.group_counts || (d.counts ? { g0: d.counts } : {});
  const countEntries = Object.entries(counts);
  if (!countEntries.length) {
    $("histogram").innerHTML = '<p class="empty-state">没有最终测量数据。</p>';
  } else {
    for (let index = 0; index < countEntries.length; index++) {
      const [groupId, histogram] = countEntries[index];
      const total = Object.values(histogram).reduce((sum, value) => sum + value, 0);
      const basis = d.groups?.[index] || (kind === "state" ? "projection" : "Z".repeat(c.n));
      const head = document.createElement("p");
      head.className = "hist-heading";
      head.textContent = kind === "state"
        ? "投影测量 · 命中 / 未命中 · " + total.toLocaleString() + " shots"
        : "测量组 " + groupId + " · " + basis + " · " + total.toLocaleString() + " shots";
      $("histogram").append(head);
      const bins = new Map(Object.entries(histogram));
      if (Array.isArray(d.target)) {
        d.target.forEach((value, i) => {
          if (value) bins.set(i.toString(2).padStart(c.n, "0"), bins.get(i.toString(2).padStart(c.n, "0")) || 0);
        });
      }
      const sorted = [...bins.entries()].sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]));
      const maxRows = 32;
      for (const [bits, count] of sorted.slice(0, maxRows)) {
        const target = Array.isArray(d.target) && /^[01]+$/.test(bits)
          ? d.target[parseInt(bits, 2)]
          : null;
        const row = document.createElement("div");
        row.className = "hist-row";
        row.title = count + " / " + total + " shots" + (target != null ? " · 目标 " + pct(target) : "");
        row.innerHTML = "<code>" + esc(bits + (target != null ? " / " + pct(target) : "")) + "</code>"
          + '<span class="hist-track"><i style="width:'
          + (total ? Math.max(0, 100 * count / total) : 0) + '%"></i>'
          + (target != null
            ? '<em style="left:' + Math.max(0, Math.min(100, 100 * target)) + '%"></em>'
            : "")
          + '</span><span class="hist-values">' + pct(total ? count / total : 0, 1) + " · "
          + count.toLocaleString() + "</span>";
        $("histogram").append(row);
      }
      if (sorted.length > maxRows) {
        const more = document.createElement("p");
        more.className = "panel-note";
        more.textContent = "仅显示频数最高的 " + maxRows + " 个结果，共 " + sorted.length + " 个。";
        $("histogram").append(more);
      }
    }
    if (Array.isArray(d.target)) {
      const legend = document.createElement("p");
      legend.className = "panel-note";
      legend.textContent = "橙色刻度为目标分布的概率；只列出目标非零的基态。";
      $("histogram").append(legend);
    }
  }

  const groupIds = countEntries.map(([id]) => id);
  if (!groupIds.length) {
    $("groups").innerHTML = '<p class="empty-state">没有测量组记录。</p>';
  } else {
    const purposes = ["initial", "screen", "spsa+", "spsa-", "refine", "final"];
    const totals = { initial: 0, screen: 0, spsa: 0, refine: 0, final: 0 };
    const rows = groupIds.map((id, index) => {
      const sums = { initial: 0, screen: 0, spsa: 0, refine: 0, final: 0 };
      for (const event of events) {
        const shots = event.allocation?.[id];
        if (shots == null) continue;
        const key = event.purpose === "spsa+" || event.purpose === "spsa-"
          ? "spsa"
          : (purposes.includes(event.purpose) ? event.purpose : null);
        if (key) {
          sums[key] += shots;
          totals[key] += shots;
        }
      }
      const final = Object.values(counts[id]).reduce((sum, value) => sum + value, 0);
      if (!events.length) {
        sums.final = final;
        totals.final += final;
      }
      const base = d.groups?.[index] || (kind === "state" ? "projection" : "Z".repeat(c.n));
      return { id, base, sums, final, total: Object.values(sums).reduce((sum, value) => sum + value, 0) };
    });
    // 初始与筛选合并显示。
    const tableRows = rows.map((row) => (
      "<tr><td>" + esc(row.id) + "</td><td>" + esc(row.base) + "</td>"
      + [row.sums.initial + row.sums.screen, row.sums.spsa, row.sums.refine, row.sums.final]
        .map((value) => '<td class="num">' + (events.length || value ? value.toLocaleString() : "—") + "</td>").join("")
      + '<td class="num">' + row.total.toLocaleString() + "</td></tr>"
    )).join("");
    const totalRow = "<tr><td><strong>合计</strong></td><td>—</td>"
      + [totals.initial + totals.screen, totals.spsa, totals.refine, totals.final]
        .map((value) => '<td class="num"><strong>' + value.toLocaleString() + "</strong></td>").join("")
      + '<td class="num"><strong>'
      + (totals.initial + totals.screen + totals.spsa + totals.refine + totals.final).toLocaleString()
      + "</strong></td></tr>";
    $("groups").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
      + "<th>测量组</th><th>基组</th><th>初始与筛选</th><th>SPSA</th><th>M2 复评</th><th>最终确认</th><th>合计</th>"
      + "</tr></thead><tbody>" + tableRows + totalRow + "</tbody></table></div>"
      + '<p class="panel-note">'
      + (groupIds.length === 1
        ? "单组任务只在候选之间动态分配追加 shots；多组任务才会触发按组内样本标准差分配的 M2 阶段。"
        : "M2 复评按组内样本标准差分配追加 shots；区间仍重叠时继续复评，直到候选可区分或用完搜索预算。")
      + "</p>";
  }

  const plusEvents = events.filter((event) => event.purpose === "spsa+");
  const minusEvents = events.filter((event) => event.purpose === "spsa-");
  const pairs = Math.min(plusEvents.length, minusEvents.length);
  if (!pairs) {
    $("spsa").innerHTML = '<p class="empty-state">本次线路没有旋转门，或旧版记录未保存扰动信号。</p>';
  } else {
    const recentPairs = Math.min(pairs, 18);
    let rows = "";
    for (let i = pairs - 1; i >= pairs - recentPairs; i--) {
      const plus = plusEvents[i];
      const minus = minusEvents[i];
      const step = plus.spsa_step ?? i + 1;
      const difference = plus.spsa_difference ?? (plus.score - minus.score);
      const shots = Object.values(plus.allocation || {}).reduce((a, b) => a + b, 0)
        + Object.values(minus.allocation || {}).reduce((a, b) => a + b, 0);
      const rates = plus.spsa_perturbation != null || plus.spsa_gain != null
        ? "c=" + fmt(plus.spsa_perturbation, 4) + " / a=" + fmt(plus.spsa_gain, 4)
        : "—";
      rows += "<tr><td>" + esc(plus.stream ?? "—") + "</td><td>" + step + '</td><td class="num">' + fmt(plus.score)
        + '</td><td class="num">' + fmt(minus.score)
        + '</td><td class="num ' + (difference >= 0 ? "signal-positive" : "signal-negative") + '">'
        + (difference >= 0 ? "+" : "") + fmt(difference)
        + '</td><td class="mono">' + rates
        + '</td><td class="num">' + shots.toLocaleString() + "</td></tr>";
    }
    $("spsa").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
      + "<th>流</th><th>步</th><th>score +</th><th>score −</th><th>Δscore</th><th>扰动 / 增益</th><th>shots</th>"
      + "</tr></thead><tbody>" + rows + "</tbody></table></div>"
      + '<p class="panel-note">最近 ' + recentPairs + " 步"
      + (pairs > recentPairs ? "（共 " + pairs + " 步）" : "")
      + "，倒序显示。完整逐事件数据可下载结果 JSON。</p>";
  }

  const recent = events.slice(-18).reverse();
  if (!recent.length) {
    $("events").innerHTML = '<p class="empty-state">这份记录没有逐事件预算数据。</p>';
  } else {
    const stage = {
      initial: ["初始", "stage-search"],
      "spsa+": ["SPSA +", "stage-spsa"],
      "spsa-": ["SPSA −", "stage-spsa"],
      screen: ["筛选", "stage-search"],
      refine: ["M2 复评", "stage-refine"],
      final: ["最终确认", "stage-final"],
    };
    const decision = { eliminated: "淘汰", ranking: "保留" };
    const rows = recent.map((event) => {
      const [label, className] = stage[event.purpose] || [event.purpose, ""];
      const allocation = Object.entries(event.allocation || {})
        .map(([key, value]) => key + ": " + value)
        .join(" · ");
      const shots = Object.values(event.allocation || {}).reduce((sum, value) => sum + value, 0);
      return "<tr><td>" + esc(event.stream ?? "—") + "</td><td>"
        + '<span class="stage-label ' + className + '">' + esc(label) + "</span>"
        + '</td><td class="num" title="统一最大化目标得分">' + (event.score != null ? fmt(event.score) : "—")
        + '</td><td class="num">' + (event.radius != null ? fmt(event.radius) : "—")
        + '</td><td class="num" title="' + esc(allocation) + '">' + shots.toLocaleString()
        + '</td><td class="num">' + esc(event.spent?.toLocaleString?.() ?? "—")
        + '</td><td>' + esc(decision[event.decision] || "—") + "</td></tr>";
    }).join("");
    $("events").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
      + "<th>流</th><th>阶段</th><th>得分</th><th>半径</th><th>本组 shots</th><th>累计</th><th>决策</th>"
      + "</tr></thead><tbody>" + rows + "</tbody></table></div>"
      + '<p class="panel-note">最近 ' + recent.length + ' 条，倒序显示。得分是统一最大化目标；能量类主指标见上方曲线。</p>';
  }
}

function populateHistory(rows) {
  const select = $("history");
  select.replaceChildren();
  if (!rows.length) {
    select.append(new Option("暂无记录", ""));
    write("history-table", "");
    write("run-count", "暂无记录");
    return;
  }
  for (const row of rows) {
    const label = (row.demo ? "样例 · " : "") + (row.title || row.id)
      + (!row.demo && row.engine ? " · " + row.engine : "");
    select.append(new Option(label, row.id));
  }
  const shown = rows.slice(0, 30);
  write("run-count", "共 " + rows.length + " 条记录" + (rows.length > shown.length
    ? " · 表格显示最近 " + shown.length + " 条"
    : ""));
  const rowsHtml = shown.map((row) => {
    const value = row.confirmed == null
      ? "—"
      : (["state", "distribution"].includes(row.kind) ? pct(row.confirmed) : fmt(row.confirmed));
    return "<tr><td><strong>" + esc(row.title || row.id) + "</strong><br><span class=\"meta\">"
      + esc(row.id) + (row.demo ? ' · <span class="tag tag-muted history-demo">样例</span>' : "")
      + '</span></td><td>' + esc(row.engine || "—") + '</td><td class="num">'
      + (row.spent != null ? row.spent.toLocaleString() : "—")
      + (row.budget != null ? " / " + row.budget.toLocaleString() : "")
      + '</td><td class="num">' + esc(value) + '</td><td class="num">' + clock(row.seconds)
      + '</td><td><button type="button" class="button" data-id="' + esc(row.id) + '">查看</button></td></tr>';
  }).join("");
  $("history-table").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
    + "<th>记录</th><th>方法</th><th>shots</th><th>确认值</th><th>用时</th><th></th>"
    + "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>";
}

async function select(id, reuse = false) {
  const serial = ++request;
  const d = await api("/tasks/" + encodeURIComponent(id));
  if (serial !== request) return;
  $("history").value = id;
  render(d);
  if (reuse) load(d.config.task, d.config);
  const demo = id.startsWith("demo-") ? id.slice(5) : "";
  const preset = [...$("preset").options].some((option) => option.value === demo) ? demo : "";
  $("preset").value = preset;
}

async function refresh(id, reuse = false) {
  const rows = await api("/api/history");
  populateHistory(rows);
  const fallback = rows.find((row) => row.id === "demo-maxcut6")?.id || rows[0]?.id;
  const chosen = id || fallback;
  if (chosen) await select(chosen, reuse);
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!task) {
    write("status", "请先等待任务记录加载完成。");
    return;
  }
  const resources = {
    initial: $("initial").value.trim(),
    gates: [...$("gates").querySelectorAll("button[aria-pressed='true']")].map((button) => button.value),
    edges: currentEdges(),
  };
  for (const key of ["depth", "limit", "seed", "steps", "budget"]) resources[key] = num(key);
  $("run").disabled = true;
  $("progress").hidden = false;
  write("status", "本地独立求解中，不调用 Agent。");
  const started = Date.now();
  const timer = setInterval(() => {
    write("status", "本地搜索中 · " + Math.round((Date.now() - started) / 1000) + " s · 右侧保留上一次结果");
  }, 500);
  try {
    const id = await api("/tasks", { task, resources });
    await refresh(id);
    write("status", "已保存本次独立求解结果 · " + id);
  } catch (error) {
    statusMsg(error);
  } finally {
    clearInterval(timer);
    $("run").disabled = false;
    $("progress").hidden = true;
  }
});

$("history").addEventListener("change", () => {
  if ($("history").value) select($("history").value).catch(statusMsg);
});
$("preset").addEventListener("change", () => {
  select("demo-" + $("preset").value, true).catch(statusMsg);
});
$("top").addEventListener("change", () => {
  if ($("top").selectedIndex === 4) {
    const edges = currentEdges();
    grid(edges.length ? edges : null);
  } else {
    grid();
  }
});
$("restore").addEventListener("click", () => {
  if (!current) return;
  load(current.config.task, current.config);
  $("preset").value = "";
  write("status", "已复用这次配置，尚未重新运行。");
});
$("edit").addEventListener("click", () => openEdit(false));
$("agent").addEventListener("click", () => openEdit(true));
$("close").addEventListener("click", () => $("editor").close());
$("provider").addEventListener("change", () => {
  $("credentials").hidden = $("provider").value === "codex";
  $("key").value = "";
});
$("kind").addEventListener("change", async () => {
  const demo = { graph: "maxcut6", hamiltonian: "pauli", state: "bell", distribution: "distribution" }[$("kind").value];
  try {
    const d = await api("/tasks/demo-" + demo);
    fields(d.config.task);
  } catch (error) {
    write("notice", error.message);
  }
});
$("ask").addEventListener("click", async () => {
  const payload = { problem: $("problem").value, provider: $("provider").value };
  if (payload.provider === "custom") {
    for (const key of ["base", "key", "model"]) payload[key] = $(key).value.trim();
  }
  $("key").value = "";
  $("ask").disabled = true;
  write("reason", "正在建模…");
  try {
    const d = await api("/model", payload);
    fields(d.task);
    write("reason", d.explanation || "已生成任务，请核对后再应用。");
  } catch (error) {
    write("reason", error.message);
  } finally {
    $("ask").disabled = false;
  }
});
$("apply").addEventListener("click", async () => {
  write("notice", "");
  try {
    const type = $("kind").value;
    let next;
    if (type === "graph") {
      next = JSON.parse($("json").value);
    } else if (type === "hamiltonian") {
      const lines = $("values").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
      if (!lines.length) throw Error("请至少写一行 Pauli 项，例如 -1 XX。");
      const terms = lines.map((line) => {
        const parts = line.split(/\s+/);
        if (parts.length < 2) throw Error("Pauli 项格式：系数 Pauli串，例如 -1 XX。");
        const coefficient = Number(parts[0]);
        if (!Number.isFinite(coefficient)) throw Error("系数必须是有限数字。");
        return [coefficient, parts.slice(1).join("")];
      });
      next = {
        version: 2,
        n_qubits: num("n"),
        objective: { type, terms, direction: $("dir").value, offset: num("offset") },
      };
    } else if (type === "distribution") {
      const raw = $("values").value.trim();
      if (!raw) throw Error("请填写 2ⁿ 个非负权重。");
      next = {
        version: 2,
        n_qubits: num("n"),
        objective: { type, target: raw.split(/[\s,]+/).map(Number) },
      };
    } else {
      const target = $("values").value.trim();
      if (!target) throw Error("请填写目标态。");
      next = { version: 2, n_qubits: num("n"), objective: { type, target } };
    }
    await applyTask(next);
  } catch (error) {
    write("notice", error.message);
  }
});
$("upload").addEventListener("change", async () => {
  try {
    const file = $("upload").files[0];
    if (file) await applyTask(JSON.parse(await file.text()));
  } catch (error) {
    statusMsg(error);
  } finally {
    $("upload").value = "";
  }
});
$("history-table").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-id]");
  if (button) select(button.dataset.id).catch(statusMsg);
});

refresh("demo-maxcut6", true).catch(statusMsg);
