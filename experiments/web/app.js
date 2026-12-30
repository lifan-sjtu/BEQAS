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
const PURPOSE = {
  initial: "初始筛选",
  screen: "筛选",
  "spsa+": "SPSA +",
  "spsa-": "SPSA −",
  refine: "复评",
  hardware: "带噪搜索",
  final: "最终确认",
};
const GATE_HINTS = {
  h: "Hadamard 门 · 生成叠加",
  x: "Pauli X 门 · 翻转",
  y: "Pauli Y 门",
  z: "Pauli Z 门",
  s: "相位门 S",
  t: "π/8 相位门 T",
  rx: "X 轴旋转角 · 会参与 SPSA 优化",
  ry: "Y 轴旋转角 · 会参与 SPSA 优化",
  rz: "Z 轴旋转角 · 会参与 SPSA 优化",
  cx: "CNOT · 双比特受控翻转",
  cz: "CZ · 双比特受控相位",
  swap: "SWAP · 交换两个比特",
};

let task = null;
let current = null;
let request = 0;
let historyRows = [];
let showAllSpsa = false;
let showAllEvents = false;
let showAllHistory = false;
let spsaPairRows = [];
let inspectorPayload = "";
let toastTimer = null;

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

function toast(message) {
  const node = $("toast");
  write("toast", message);
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 2200);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.append(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    if (!ok) throw Error("复制失败，请手动选择文本");
  }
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
  button.setAttribute("aria-label", label);
  button.dataset.tip = containerId === "matrix"
    ? "有向连接 " + label + "；点击切换"
    : (GATE_HINTS[value] || label);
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

function deviceFields() {
  const on = $("searchMethod").value === "V5";
  $("devicePanel").hidden = $("devicePanel").disabled = !on;
  const calibrated = $("vProfile").value === "guadalupe";
  $("calNote").hidden = !calibrated;
  for(const k of ["p1","p2","readout","coherence"]) {
    const field = $("v_"+k);
    field.disabled = calibrated;
    field.closest("label").hidden = calibrated;
  }
  document.querySelector(".run-note").textContent = on ? "V5 · 理想与带噪采样共用预算，预留 10% 带噪复测" : "本地模拟 · M2 动态分配与 SPSA 参数优化";
}
$("searchMethod").onchange = deviceFields;
$("vProfile").onchange = deviceFields;
function load(t, c = null) {
  $("searchMethod").value = c?.method ?? "M2";
  $("vPolicy").value = c?.method==="V5" && !c.adaptive ? "original" : "adaptive";
  $("vProfile").value = c?.profile ?? "manual";
  deviceFields();
  for(const el of $("devicePanel").querySelectorAll("input"))
    el.value = (el.id==="v_slack" ? c?.slack : c?.device?.[el.id.slice(2)]) ?? el.defaultValue;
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

  $("editor").showModal();
}

async function applyTask(t) {
  await api("/validate", { task: t });
  load(t);

  $("editor").close();
  write("status", "任务已更新，请核对资源。");
}

const canvasView = $("circuit");
let zoomFactor = 1, offsetX = 0, offsetY = 0, panStart;
function paintCircuit() {
  const svg = canvasView.firstElementChild;
  if (!svg) return;
  svg.style.transform = "translate(" + offsetX + "px," + offsetY + "px) scale(" + zoomFactor + ")";
  write("scale", Math.round(zoomFactor * 100) + "%");
}
function fitCircuit() {
  const box = canvasView.firstElementChild?.viewBox.baseVal;
  if (!box) return;
  zoomFactor = Math.min(2, canvasView.clientWidth / box.width, canvasView.clientHeight / box.height);
  offsetX = (canvasView.clientWidth - box.width * zoomFactor) / 2;
  offsetY = (canvasView.clientHeight - box.height * zoomFactor) / 2;
  paintCircuit();
}
function zoomCircuit(ratio, x = canvasView.clientWidth / 2, y = canvasView.clientHeight / 2) {
  const next = Math.min(6, Math.max(.05, zoomFactor * ratio));
  offsetX = x + (offsetX - x) * next / zoomFactor;
  offsetY = y + (offsetY - y) * next / zoomFactor;
  zoomFactor = next;
  paintCircuit();
}
new ResizeObserver(fitCircuit).observe(canvasView);
$("fit").onclick = fitCircuit;
$("larger").onclick = () => zoomCircuit(1.25);
$("smaller").onclick = () => zoomCircuit(.8);
$("expand").onclick = () => {
  const expanded = $("circuit-section").classList.toggle("expanded");
  $("expand").setAttribute("aria-pressed", expanded);
  write("expand", expanded ? "收起画布" : "展开画布");
};
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && pendingGate) { chooseGate(null); return; }
  if (e.key === "Escape" && !document.querySelector("dialog[open]") && $("circuit-section").classList.contains("expanded")) $("expand").click();
});
canvasView.onkeydown = e => {
  const steps = {ArrowLeft:[-32,0],ArrowRight:[32,0],ArrowUp:[0,-32],ArrowDown:[0,32]};
  if (editing && e.key === "Delete" && e.target.closest(".gate")) {
    removeGate(Number(e.target.closest(".gate").dataset.gate));
    canvasView.focus();
  } else if (Object.hasOwn(steps,e.key)) {
    offsetX += steps[e.key][0];
    offsetY += steps[e.key][1];
    paintCircuit();
  } else if (e.key === "0") fitCircuit();
  else if (["+", "=", "-"].includes(e.key)) zoomCircuit(e.key === "-" ? .8 : 1.25);
  else return;
  e.preventDefault();
};
canvasView.addEventListener("wheel", e => {
  if (!e.deltaY) return;
  e.preventDefault();
  const rect = canvasView.getBoundingClientRect();
  zoomCircuit(e.deltaY < 0 ? 1.12 : 1/1.12, e.clientX - rect.left, e.clientY - rect.top);
}, {passive:false});
canvasView.onpointerdown = e => {
  if (!e.isPrimary || e.button !== 0 || e.target.closest(".gate,.insert-point")) return;
  canvasView.setPointerCapture(e.pointerId);
  panStart = [e.clientX - offsetX, e.clientY - offsetY];
};
canvasView.onpointermove = e => {
  if (!panStart || !canvasView.hasPointerCapture(e.pointerId)) return;
  offsetX = e.clientX - panStart[0];
  offsetY = e.clientY - panStart[1];
  paintCircuit();
};
canvasView.onlostpointercapture = () => { panStart = null; };

function draw(d) {
  const n = d.config.n;
  const gates = d.gates || [];
  const layers = Array(n).fill(0);
  const placed = [];
  let maxLayer = 0;
  for (const [index, [gate, a, b]] of gates.entries()) {
    const wires = TWO.has(gate) ? [a, b] : [a];
    const layer = 1 + Math.max(...wires.map((q) => layers[q]));
    for (const q of wires) layers[q] = layer;
    placed.push({ gate, a, b, layer, index });
    maxLayer = Math.max(maxLayer, layer);
  }

  const lane = 46;
  const top = 28;
  const left = 80;
  const gateWidth = 56;
  const gap = 24;
  const width = Math.max(440, left + Math.max(1, maxLayer) * (gateWidth + gap) + 92);
  const height = top + (n - 1) * lane + top;
  const y = (q) => top + q * lane;
  const x = (layer) => left + (layer - 1) * (gateWidth + gap) + gateWidth / 2;

  let svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="' + height
    + '" viewBox="0 0 ' + width + " " + height
    + '" role="group" aria-label="冻结后的量子线路">';
  for (let q = 0; q < n; q++) {
    svg += '<text class="qubit-label" x="10" y="' + (y(q) + 4) + '">q' + q + "</text>";
    svg += '<line class="wire" x1="42" y1="' + y(q) + '" x2="' + (width - 16) + '" y2="' + y(q) + '"/>';
  }

  for (const { gate, a, b, layer, index } of placed) {
    const cx = x(layer);
    const name = gate.toUpperCase();
    const angle = !TWO.has(gate) && typeof b === "number" ? fmt(b, 4) : null;
    const label = gate + " q" + a + (TWO.has(gate) ? " q" + b : "");
    const tip = "门 " + name + " · " + label.slice(name.length + 1)
      + (angle ? " · 角度 " + angle + " rad" : "")
      + " · 点击查看详情";
    if (TWO.has(gate)) {
      svg += '<g class="gate gate-two" data-gate="' + index + '" tabindex="0" role="button" aria-label="'
        + esc(label) + '" data-tip="' + esc(tip) + '">';
      svg += '<line x1="' + cx + '" y1="' + y(a) + '" x2="' + cx + '" y2="' + y(b) + '"/>';
      if (gate === "cx") {
        svg += '<circle class="control" cx="' + cx + '" cy="' + y(a) + '" r="4"/>';
        svg += '<circle class="target" cx="' + cx + '" cy="' + y(b) + '" r="9"/>';
        svg += '<path class="cross-line" d="M' + (cx - 6) + " " + y(b) + "H" + (cx + 6) + "M" + cx + " "
          + (y(b) - 6) + "V" + (y(b) + 6) + '"/>';
      } else if (gate === "cz") {
        svg += '<circle class="control" cx="' + cx + '" cy="' + y(a) + '" r="4"/>';
        svg += '<circle class="target" cx="' + cx + '" cy="' + y(b) + '" r="9"/>';
        svg += '<text class="target-text" x="' + cx + '" y="' + (y(b) + 4)
          + '" text-anchor="middle">Z</text>';
      } else {
        for (const q of [a, b]) {
          svg += '<text class="swap-mark" x="' + cx + '" y="' + (y(q) + 7)
            + '" text-anchor="middle">×</text>';
        }
      }
      svg += "</g>";
      continue;
    }
    svg += '<g class="gate" data-gate="' + index + '" tabindex="0" role="button" aria-label="'
      + esc(label + (angle ? " (" + angle + ")" : "")) + '" data-tip="' + esc(tip) + '">';
    svg += '<rect x="' + (cx - gateWidth / 2) + '" y="' + (y(a) - 19) + '" width="' + gateWidth
      + '" height="38"/>';
    svg += '<text x="' + cx + '" y="' + (y(a) + (angle ? -1 : 4))
      + '" text-anchor="middle">' + esc(name);
    if (angle) {
      svg += '<tspan class="gate-angle" x="' + cx + '" dy="12">' + esc(angle) + "</tspan>";
    }
    svg += "</text></g>";
  }
  svg += "</svg>";
  $("circuit").innerHTML = svg;
  placement = placed;
  drawing = {top, lane, left, pitch: gateWidth + gap};
  if (editing) canvasView.querySelectorAll(".gate").forEach(g => g.setAttribute("aria-label",g.getAttribute("aria-label")+"，点击编辑"));
  fitCircuit();
}

function network(d) {
  const n = d.config.n;
  const bits = d.bits;
  const kind = d.config.kind;
  if (!bits) return;
  const points = Array.from({ length: n }, (_, i) => [
    220 + 155 * Math.cos((i * 2 * Math.PI) / n),
    132 + 92 * Math.sin((i * 2 * Math.PI) / n),
  ]);
  let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 270" role="img" aria-label="问题图与解码结果">';
  for (const [i, j, weight] of d.edges || []) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[j];
    const crossing = bits[i] !== bits[j];
    const tip = "边 " + i + " — " + j + " · 权重 " + weight + " · " + (crossing ? "跨组" : "同组");
    svg += '<line class="graph-edge' + (crossing ? " cut" : "") + '" x1="' + x1 + '" y1="' + y1
      + '" x2="' + x2 + '" y2="' + y2 + '" data-tip="' + esc(tip) + '"/>';
  }
  points.forEach(([x, y], i) => {
    const one = bits[i] === "1";
    const fill = one ? "#b83118" : "#fbfaf6";
    const color = one ? "#fbfaf6" : "#1e1e1b";
    const tip = "比特 " + i + " · 当前值 " + bits[i] + " · 点击查看邻接关系";
    svg += '<g class="graph-node" data-node="' + i + '" tabindex="0" role="button" data-tip="'
      + esc(tip) + '" aria-label="' + esc(tip) + '">';
    svg += '<circle cx="' + x + '" cy="' + y + '" r="16" fill="' + fill + '"/>';
    svg += '<text x="' + x + '" y="' + (y + 5) + '" text-anchor="middle" fill="' + color + '">' + i + "</text></g>";
  });
  svg += "</svg>";
  svg += '<small>节点数字为比特编号 · 锈红 = 1，纸白 = 0 · 锈红边表示两端比特不同（最大割跨组边）。</small>';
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
  const width = 520;
  const height = 210;
  const ml = 60;
  const mr = 14;
  const mt = 14;
  const mb = 30;
  const sx = (x) => ml + (width - ml - mr) * Math.min(1, Math.max(0, x / xMax));
  const sy = (y) => height - mb - (height - mt - mb) * ((y - low) / (high - low));
  const coords = trace.map(([x, y]) => [sx(x), sy(sign * y)]);
  const path = coords.map(([x, y], i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join(" ");
  const baseline = height - mb;
  const area = path + "L" + coords[coords.length - 1][0].toFixed(1) + " " + baseline
    + "L" + coords[0][0].toFixed(1) + " " + baseline + "Z";
  let marks = "";
  for (let i = 0; i < 3; i++) {
    const fraction = i / 2;
    const value = low + (high - low) * fraction;
    const py = sy(value);
    marks += '<line class="grid-line" x1="' + ml + '" y1="' + py + '" x2="' + (width - mr) + '" y2="' + py + '"/>';
    marks += '<text class="tick" x="' + (ml - 8) + '" y="' + (py + 4)
      + '" text-anchor="end">' + fmt(value, 3) + "</text>";
  }
  const metric = ({ state: "投影保真度 ↑", distribution: "分布相似度 ↑" }[kind])
    || ((d.config?.task?.objective?.direction === "min") ? "能量 ↓" : "能量 ↑");
  write("metric", metric);
  $("chart").innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + width + " " + height
    + '" role="img" aria-label="搜索收敛曲线">' + marks
    + '<line class="axis-line" x1="' + ml + '" y1="' + baseline + '" x2="' + (width - mr)
    + '" y2="' + baseline + '"/>'
    + '<text class="tick" x="' + ml + '" y="' + (height - 10) + '">0</text>'
    + '<text class="tick" x="' + (width - mr) + '" y="' + (height - 10)
    + '" text-anchor="end">' + xMax.toLocaleString() + " shots</text>"
    + '<path class="trace-area" d="' + area + '"/>'
    + '<path class="trace-path" d="' + path + '"/>'
    + '<line class="cursor-line" y1="' + mt + '" y2="' + baseline + '"/>'
    + '<circle class="last-dot" r="4"/></svg>'
    + '<div class="probe"><output></output><a href="#search-traces">查看测量明细</a></div>'
    + '<input type="range" min="1" max="' + trace.length + '" aria-label="选优记录">'
    + '<small>悬停预览，点击固定读数。拖动滑块或按左右键逐条查看。</small>';
  const chart = $("chart");
  const svg = chart.querySelector("svg");
  const slider = chart.querySelector("input");
  const cursor = svg.querySelector(".cursor-line");
  const dot = svg.querySelector(".last-dot");
  function show(i) {
    const [x, y] = coords[i];
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    const label = (i + 1) + "/" + trace.length + " · " + trace[i][0].toLocaleString()
      + " shots · " + metric + " " + fmt(values[i], 5);
    chart.querySelector("output").textContent = label;
    return label;
  }
  function selectPoint(i) {
    slider.value = i + 1;
    slider.setAttribute("aria-valuetext", show(i));
  }
  function nearest(event) {
    const x = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
    return coords.reduce((best, point, i) =>
      Math.abs(point[0] - x) < Math.abs(coords[best][0] - x) ? i : best, 0);
  }
  svg.onpointermove = event => show(nearest(event));
  svg.onpointerleave = () => show(slider.value - 1);
  svg.onclick = event => selectPoint(nearest(event));
  slider.oninput = () => selectPoint(slider.value - 1);
  selectPoint(trace.length - 1);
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
  startDraft(d);
  $("pareto").hidden = !d.archive;
  if (d.archive) {
    $("pareto").innerHTML = '<h3>Pareto 候选 · 搜索估计</h3><p class="panel-note">首行已冻结。仅首行有独立带噪复测。可将任一候选载入可撤销的编辑副本。</p>'+
      '<div class="table-scroll"><table class="data-table"><thead><tr><th>线路</th><th>理想</th><th>带噪</th><th>门数</th><th>深度</th><th>双门</th><th>ZZ 段</th><th>耦合 μs</th><th title="门数 + 深度 + 2×双门 + 脉冲数 + 耦合微秒数">成本</th></tr></thead><tbody>'+
      d.archive.map((r,i)=>'<tr><td><button class="text-button" data-candidate="'+i+'">'+(i?"副本 "+(i+1):"已选")+' ↗</button></td>'+
        [sign*r.score,sign*r.robust,r.size,r.depth,r.two,r.blocks,r.zz_us,r.cost].map(v=>'<td class="num">'+fmt(v,5)+'</td>').join("")+'</tr>').join("")+
      '</tbody></table></div><p class="panel-note">可调 ZZ 提案 '+d.analog_trials+' 次 · MPS 检查 '+d.mps_trials+' 次 · 累计删门 '+d.removed+' 个（含未入选候选） · <a id="pulseFile">下载已选脉冲序列</a></p>';
    if(d.route) {
      const info=document.createElement("p");
      info.className="panel-note";
      info.textContent=(d.route==="digital"?"数字门优先":"混合演化")+" · 离散提案 "+d.local_trials+" 次 · 仅相位提案 "+d.phase_only+" 次 · "+(d.calibration?"Guadalupe 历史校准模拟":"手动噪声参数");
      $("pareto").prepend(info);
    }
    downloadLink("pulseFile",JSON.stringify({device:d.device,calibration:d.calibration,n:c.n,initial:c.initial,operations:d.pulses},null,2),"v5-pulses.json");
    $("pareto").onclick = e => {
      const idx=e.target.closest("[data-candidate]")?.dataset.candidate;
      if(idx==null) return;
      phase(4);
      commitDraft(d.archive[idx].gates.slice());
    };
  }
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
    { label: primaryLabel, value: primaryValue, note: primaryNote, jump: "#decode", tip: "点击查看独立复测与解码。" },
    { label: secondLabel, value: secondValue, note: secondNote, jump: "#decode", tip: "点击查看冻结后诊断与测量直方图。" },
    { label: "实际 shots", value: d.spent.toLocaleString(), note: "预算 " + budget.toLocaleString() + " shots", jump: "#ledger", tip: "点击查看逐阶段预算账本。" },
    { label: "预算利用率", value: pct(d.spent / budget), note: "独立确认 " + d.final.toLocaleString() + " shots", jump: "#ledger", tip: "点击查看最终确认与未使用预算。" },
  ];
  $("stats").innerHTML = stats.map((item) => (
    '<a class="metric" href="' + item.jump + '" data-tip="' + esc(item.tip) + '"><small>'
    + esc(item.label) + "</small><b>" + esc(item.value) + "</b><span>" + esc(item.note) + "</span></a>"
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
    + refineSteps + " 次复评 · " + starts + " 个初始候选"
  );

  let budgetParts;
  if (d.costs) {
    budgetParts = [
      { label: "初始与筛选", value: (costs.initial || 0) + (costs.screen || 0), color: "#1e1e1b" },
      { label: "SPSA 扰动", value: (costs["spsa+"] || 0) + (costs["spsa-"] || 0), color: "#b83118" },
      { label: "复评", value: costs.refine || 0, color: "#9b6f1d" },
      ...(d.archive ? [{label:"带噪搜索",value:costs.hardware||0,color:"#526987"}] : []),
      { label: "最终确认", value: d.final, color: "#4a626d" },
      { label: "未使用", value: Math.max(0, c.budget - d.spent), color: "#cfccc1" },
    ];
  } else {
    budgetParts = [
      { label: "旧版搜索", value: Math.max(0, d.spent - d.final), color: "#1e1e1b" },
      { label: "最终确认", value: d.final, color: "#4a626d" },
      { label: "未使用", value: Math.max(0, c.budget - d.spent), color: "#cfccc1" },
    ];
  }
  $("bars").innerHTML = budgetParts.map((part) => {
    const tip = part.label + " · " + part.value.toLocaleString() + " shots · " + pct(part.value / budget, 1);
    return '<span class="bar-seg" style="background:' + part.color + ";width:"
      + Math.max(0, 100 * part.value / budget) + '%" data-tip="' + esc(tip) + '"></span>';
  }).join("");
  $("cost").innerHTML = budgetParts.map((part) => {
    const tip = "点击查看搜索轨迹 · " + part.label + " · " + part.value.toLocaleString()
      + " shots · " + pct(part.value / budget, 1);
    return '<a class="budget-row" href="#search-traces" data-tip="' + esc(tip)
      + '"><i style="background:' + part.color + '"></i><span>' + esc(part.label)
      + "</span><code>" + part.value.toLocaleString() + "</code><span>"
      + pct(part.value / budget, 1) + "</span></a>";
  }).join("");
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
  write("answer", (d.archive?"带噪模拟 · ":"")+note);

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
        row.dataset.tip = count + " / " + total + " shots" + (target != null ? " · 目标 " + pct(target) : "")
          + (/^[01]+$/.test(bits) ? " · 点击复制比特串" : "");
        if (/^[01]+$/.test(bits)) row.dataset.copyBits = bits;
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
      legend.textContent = "锈红短竖线为目标分布的概率；只列出目标非零的基态。";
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
        const key = event.purpose === "hardware" ? "hardware" : event.purpose === "spsa+" || event.purpose === "spsa-"
          ? "spsa"
          : (purposes.includes(event.purpose) ? event.purpose : null);
        if (key) {
          sums[key] = (sums[key]||0)+shots;
          totals[key] = (totals[key]||0)+shots;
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
    const tableRows = rows.map((row) => {
      const tip = "测量组 " + row.id + " · 基组 " + row.base + " · 合计 " + row.total.toLocaleString()
        + " shots · 最终确认 " + row.final.toLocaleString();
      return '<tr data-tip="' + esc(tip) + '"><td>' + esc(row.id) + "</td><td>" + esc(row.base) + "</td>"
        + [row.sums.initial + row.sums.screen, row.sums.spsa, row.sums.refine, row.sums.hardware||0, row.sums.final]
          .map((value) => '<td class="num">' + (events.length || value ? value.toLocaleString() : "—") + "</td>").join("")
        + '<td class="num">' + row.total.toLocaleString() + "</td></tr>";
    }).join("");
    const totalRow = "<tr><td><strong>合计</strong></td><td>—</td>"
      + [totals.initial + totals.screen, totals.spsa, totals.refine, totals.hardware||0, totals.final]
        .map((value) => '<td class="num"><strong>' + value.toLocaleString() + "</strong></td>").join("")
      + '<td class="num"><strong>'
      + Object.values(totals).reduce((a,b)=>a+b,0).toLocaleString()
      + "</strong></td></tr>";
    $("groups").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
      + "<th>测量组</th><th>基组</th><th>初始与筛选</th><th>SPSA</th><th>复评</th><th>带噪搜索</th><th>最终确认</th><th>合计</th>"
      + "</tr></thead><tbody>" + tableRows + totalRow + "</tbody></table></div>"
      + '<p class="panel-note">'
      + (d.archive ? "V5 对各组均分采样，带噪搜索含扰动评估，最终确认为独立带噪采样。" : groupIds.length === 1
        ? "单组任务只在候选之间动态分配追加 shots；多组任务才会触发按组内样本标准差分配的 M2 阶段。"
        : "M2 复评按组内样本标准差分配追加 shots；区间仍重叠时继续复评，直到候选可区分或用完搜索预算。")
      + "</p>";
  }

  const plusEvents = events.filter((event) => event.purpose === "spsa+");
  const minusEvents = events.filter((event) => event.purpose === "spsa-");
  const pairs = Math.min(plusEvents.length, minusEvents.length);
  spsaPairRows = Array.from({ length: pairs }, (_, i) => ({ plus: plusEvents[i], minus: minusEvents[i] }));
  const spsaToggle = $("spsa-toggle");
  if (!pairs) {
    $("spsa").innerHTML = '<p class="empty-state">本次线路没有旋转门，或旧版记录未保存扰动信号。</p>';
    write("spsa-count", "无旋转门");
    spsaToggle.hidden = true;
  } else {
    const recentPairs = showAllSpsa ? pairs : Math.min(pairs, 18);
    let rows = "";
    for (let i = pairs - 1; i >= pairs - recentPairs; i--) {
      const { plus, minus } = spsaPairRows[i];
      const step = plus.spsa_step ?? i + 1;
      const difference = plus.spsa_difference ?? (plus.score - minus.score);
      const shots = (d.archive ? 2 : 1) * (Object.values(plus.allocation || {}).reduce((a, b) => a + b, 0)
        + Object.values(minus.allocation || {}).reduce((a, b) => a + b, 0));
      const rates = plus.spsa_perturbation != null || plus.spsa_gain != null
        ? "c=" + fmt(plus.spsa_perturbation, 4) + " / a=" + fmt(plus.spsa_gain, 4)
        : "—";
      const tip = "点击查看 SPSA 步 " + step + " 的正负扰动详情 · 得分差 " + fmt(difference)
        + " · 合计 " + shots.toLocaleString() + " shots";
      rows += '<tr class="inspect-row" tabindex="0" data-pair="' + i + '" data-tip="' + esc(tip)
        + '"><td>' + esc(plus.stream ?? "—") + "</td><td>" + step + '</td><td class="num">' + fmt(plus.score)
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
      + "，倒序显示。"+(d.archive?"正负分数为理想采样，差值及开销包含带噪采样。":"")+"完整逐事件数据可下载结果 JSON。</p>";
    write("spsa-count", recentPairs + " / " + pairs + " 步");
    spsaToggle.hidden = pairs <= 18;
    spsaToggle.textContent = showAllSpsa ? "收起" : "显示全部";
  }

  const eventCount = events.length;
  const eventsToggle = $("events-toggle");
  if (!eventCount) {
    $("events").innerHTML = '<p class="empty-state">这份记录没有逐事件预算数据。</p>';
    write("events-count", "无事件");
    eventsToggle.hidden = true;
  } else {
    const recentCount = showAllEvents ? eventCount : Math.min(eventCount, 18);
    const recent = events.map((event, index) => ({ event, index }))
      .slice(eventCount - recentCount).reverse();
    const stage = {
      initial: ["初始", "stage-search"],
      "spsa+": ["SPSA +", "stage-spsa"],
      "spsa-": ["SPSA −", "stage-spsa"],
      screen: ["筛选", "stage-search"],
      refine: ["复评", "stage-refine"],
      hardware: ["带噪搜索", "stage-search"],
      final: ["最终确认", "stage-final"],
    };
    const decision = { eliminated: "淘汰", ranking: "保留" };
    const rows = recent.map(({ event, index }) => {
      const [label, className] = stage[event.purpose] || [event.purpose, ""];
      const allocation = Object.entries(event.allocation || {})
        .map(([key, value]) => key + ": " + value)
        .join(" · ");
      const shots = Object.values(event.allocation || {}).reduce((sum, value) => sum + value, 0);
      const tip = "点击查看事件 #" + index + " 的完整 JSON · 分配 " + (allocation || "—");
      return '<tr class="inspect-row" tabindex="0" data-event="' + index + '" data-tip="' + esc(tip)
        + '"><td>' + esc(event.stream ?? "—") + "</td><td>"
        + '<span class="stage-label ' + className + '">' + esc(label) + "</span>"
        + '</td><td class="num">' + (event.score != null ? fmt(event.score) : "—")
        + '</td><td class="num">' + (event.radius != null ? fmt(event.radius) : "—")
        + '</td><td class="num">' + shots.toLocaleString()
        + '</td><td class="num">' + esc(event.spent?.toLocaleString?.() ?? "—")
        + '</td><td>' + esc(decision[event.decision] || "—") + "</td></tr>";
    }).join("");
    $("events").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
      + "<th>流</th><th>阶段</th><th>得分</th><th>半径</th><th>本组 shots</th><th>累计</th><th>决策</th>"
      + "</tr></thead><tbody>" + rows + "</tbody></table></div>"
      + '<p class="panel-note">最近 ' + recentCount + ' 条，倒序显示。得分是统一最大化目标；能量类主指标见上方曲线。</p>';
    write("events-count", recentCount + " / " + eventCount + " 条");
    eventsToggle.hidden = eventCount <= 18;
    eventsToggle.textContent = showAllEvents ? "收起" : "显示全部";
  }
}

function renderHistory() {
  const filter = $("history-filter").value.trim().toLowerCase();
  const filtered = historyRows.filter((row) => {
    if (!filter) return true;
    return [row.title, row.id, row.engine, row.demo ? "demo" : null]
      .filter(Boolean).join(" ").toLowerCase().includes(filter);
  });
  const shown = showAllHistory ? filtered : filtered.slice(0, 30);
  const toggle = $("history-toggle");
  toggle.hidden = filtered.length <= 30;
  toggle.textContent = showAllHistory ? "收起" : "显示全部";
  const suffix = filter
    ? " · 筛选后 " + filtered.length + " 条"
    : "";
  write(
    "run-count",
    "共 " + historyRows.length + " 条记录" + suffix
    + (filtered.length > shown.length ? " · 表格显示最近 " + shown.length + " 条" : "")
  );
  if (!historyRows.length) {
    $("history-table").innerHTML = '<p class="empty-state">暂无记录。</p>';
    return;
  }
  if (!shown.length) {
    $("history-table").innerHTML = '<p class="empty-state">没有符合过滤条件的记录。</p>';
    return;
  }
  const rowsHtml = shown.map((row) => {
    const value = row.confirmed == null
      ? "—"
      : (["state", "distribution"].includes(row.kind) ? pct(row.confirmed) : fmt(row.confirmed));
    return '<tr class="inspect-row" tabindex="0" data-history-id="' + esc(row.id) + '" data-tip="'
      + esc("点击查看记录 " + row.id + " · " + (row.title || "")) + '"><td><strong>'
      + esc(row.title || row.id) + '</strong><br><span class="meta">' + esc(row.id)
      + (row.demo ? ' · <span class="tag tag-muted history-demo">样例</span>' : "")
      + '</span></td><td>' + esc(row.engine || "—") + '</td><td class="num">'
      + (row.spent != null ? row.spent.toLocaleString() : "—")
      + (row.budget != null ? " / " + row.budget.toLocaleString() : "")
      + '</td><td class="num">' + esc(value) + '</td><td class="num">' + clock(row.seconds)
      + '</td><td><button type="button" class="text-button row-link" data-id="' + esc(row.id)
      + '">查看</button></td></tr>';
  }).join("");
  $("history-table").innerHTML = '<div class="table-scroll"><table class="data-table"><thead><tr>'
    + "<th>记录</th><th>方法</th><th>shots</th><th>确认值</th><th>用时</th><th></th>"
    + "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>";
}

function populateHistory(rows) {
  const select = $("history");
  select.replaceChildren();
  historyRows = Array.isArray(rows) ? rows : [];
  select.append(new Option("查看历史与示例",""));
  if (!historyRows.length) {
    select.append(new Option("暂无记录", ""));
    renderHistory();
    return;
  }
  for (const row of historyRows) {
    const label = (row.demo ? "样例 · " : "") + (row.title || row.id)
      + (!row.demo && row.engine ? " · " + row.engine : "");
    select.append(new Option(label, row.id));
  }
  renderHistory();
}

function setHistoryUrl(id) {
  try {
    const url = new URL(location.href);
    url.searchParams.set("task", id);
    window.history.replaceState(null, "", url);
  } catch {
    /* file:// 或受限上下文下保持 URL 不变 */
  }
}

async function select(id, reuse = false) {
  const serial = ++request;
  const d = await api("/tasks/" + encodeURIComponent(id));
  if (serial !== request) return;
  $("history").value = id;
  if (!reuse) { invalidate(); $("problem").value = ""; }
  load(d.config.task, d.config);
  phase(3);
  render(d);
  setHistoryUrl(id);
}

async function refresh(id, reuse = false) {
  const rows = await api("/api/history");
  populateHistory(rows);
  const fallback = rows.find((row) => row.id === "demo-maxcut6")?.id || rows[0]?.id;
  const chosen = rows.some((row) => row.id === id) ? id : fallback;
  if (chosen) await select(chosen, reuse);
}

function kv(rows) {
  return '<dl class="kv">' + rows.map(([label, value]) => (
    "<dt>" + esc(label) + "</dt><dd>" + esc(value) + "</dd>"
  )).join("") + "</dl>";
}

function openInspector(titleText, body, payload) {
  write("inspector-title", titleText);
  $("inspector-body").innerHTML = body;
  inspectorPayload = JSON.stringify(payload, null, 2);
  $("inspector").showModal();
}

function openEventInspector(index) {
  const event = current?.events?.[index];
  if (!event) return;
  const allocation = Object.entries(event.allocation || {}).map(([key, value]) => key + ": " + value).join(" · ");
  const rows = [
    ["流", event.stream ?? "—"],
    ["阶段", PURPOSE[event.purpose] || event.purpose || "—"],
    ["得分", event.score != null ? fmt(event.score) : "—"],
    ["半径", event.radius != null ? fmt(event.radius) : "—"],
    ["本组 shots", Object.values(event.allocation || {}).reduce((sum, value) => sum + value, 0).toLocaleString()],
    ["累计", event.spent?.toLocaleString?.() ?? "—"],
    ["分配", allocation || "—"],
    ["决策", event.decision || "—"],
  ];
  if (event.spsa_step != null) {
    rows.push(["SPSA 步", event.spsa_step]);
    rows.push(["扰动 / 增益", "c=" + fmt(event.spsa_perturbation, 4) + " / a=" + fmt(event.spsa_gain, 4)]);
    rows.push(["梯度范数", event.gradient_norm != null ? fmt(event.gradient_norm) : "—"]);
  }
  const body = kv(rows) + '<pre class="inspector-json">' + esc(JSON.stringify(event, null, 2)) + "</pre>";
  openInspector(
    "事件 #" + index + " · " + (PURPOSE[event.purpose] || event.purpose || "记录"),
    body,
    event
  );
}

function openPairInspector(index) {
  const pair = spsaPairRows[index];
  if (!pair) return;
  const { plus, minus } = pair;
  const step = plus.spsa_step ?? index + 1;
  const difference = plus.spsa_difference ?? (plus.score - minus.score);
  const body = kv([
    ["SPSA 步", step],
    ["score +", fmt(plus.score)],
    ["score −", fmt(minus.score)],
    ["Δscore", (difference >= 0 ? "+" : "") + fmt(difference)],
    ["扰动 / 增益", "c=" + fmt(plus.spsa_perturbation, 4) + " / a=" + fmt(plus.spsa_gain, 4)],
  ]) + '<pre class="inspector-json">' + esc(JSON.stringify({ plus, minus }, null, 2)) + "</pre>";
  openInspector("SPSA 步 " + step + " · 正负扰动", body, { plus, minus });
}

function openGateInspector(index) {
  const gate = (editing ? draft : current?.gates)?.[index];
  if (!gate) return;
  const [name, a, b] = gate;
  const two = TWO.has(name);
  canvasView.querySelectorAll(".gate").forEach(g => g.classList.toggle("selected", Number(g.dataset.gate) === index));
  const rows = [
    ["门", name.toUpperCase()],
    ["作用比特", two && name !== "swap" ? "控制 q" + a + " → 目标 q" + b : "q" + a + (two ? " + q" + b : "")],
    ["说明", GATE_HINTS[name] || "单比特变换"],
    ["结果中的编号", "#" + index],
  ];
  if (!two && typeof b === "number") rows.push(["旋转角", fmt(b, 6) + " rad · " + fmt(b * 180 / Math.PI, 3) + "°"]);
  const body = kv(rows) + (editing ? gateForm(index) : "");
  openInspector("门 " + name.toUpperCase() + " · q" + a + (two ? "+q" + b : ""), body, gate);
}

function openNodeInspector(index) {
  const bits = current?.bits;
  if (!bits || index < 0 || index >= bits.length) return;
  const incident = (current.edges || []).filter(([a, b]) => a === index || b === index);
  const crossing = incident.filter(([a, b]) => bits[a] !== bits[b]).length;
  const neighbors = incident.map(([a, b, weight]) => {
    const other = a === index ? b : a;
    return other + " (权重 " + weight + ")";
  }).join(" · ");
  const body = kv([
    ["比特", "q" + index],
    ["当前值", bits[index]],
    ["邻接比特", neighbors || "—"],
    ["跨组边数", crossing],
  ]) + '<pre class="inspector-json">' + esc(JSON.stringify({
    qubit: index, bit: bits[index], neighbors: incident,
  }, null, 2)) + "</pre>";
  openInspector("比特 q" + index + " · 当前值 " + bits[index], body, { qubit: index, bit: bits[index], neighbors: incident });
}

function initTooltip() {
  const tooltip = $("tooltip");
  let target = null;
  const place = (x, y) => {
    const pad = 12;
    const w = tooltip.offsetWidth;
    const h = tooltip.offsetHeight;
    let left = x + 16;
    let top = y + 18;
    if (left + w > window.innerWidth - pad) left = x - w - 16;
    if (top + h > window.innerHeight - pad) top = y - h - 16;
    tooltip.style.left = Math.max(pad, left) + "px";
    tooltip.style.top = Math.max(pad, top) + "px";
  };
  const show = (node, x, y) => {
    const text = node?.dataset?.tip;
    if (!text) { hide(); return; }
    target = node;
    tooltip.textContent = text;
    tooltip.hidden = false;
    place(x, y);
  };
  const hide = () => {
    target = null;
    tooltip.hidden = true;
  };
  document.addEventListener("pointermove", (event) => {
    const node = event.target instanceof Element ? event.target.closest("[data-tip]") : null;
    if (node) show(node, event.clientX, event.clientY);
    else if (target) hide();
  });
  document.addEventListener("pointerleave", hide);
  document.addEventListener("focusin", (event) => {
    const node = event.target instanceof Element ? event.target.closest("[data-tip]") : null;
    if (!node) return;
    const rect = node.getBoundingClientRect();
    show(node, rect.left + Math.min(rect.width / 2, 160), rect.bottom + 3);
  });
  document.addEventListener("focusout", hide);
  window.addEventListener("scroll", hide, { passive: true });
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!task) {
    write("status", "请先等待任务记录加载完成。");
    return;
  }
  const resources = {
    method: $("searchMethod").value,
    initial: $("initial").value.trim(),
    gates: [...$("gates").querySelectorAll("button[aria-pressed='true']")].map((button) => button.value),
    edges: currentEdges(),
  };
  for (const key of ["depth", "limit", "seed", "steps", "budget"]) resources[key] = num(key);
  if(resources.method==="V5") {
    resources.adaptive=$("vPolicy").value==="adaptive";
    resources.profile=$("vProfile").value;
    resources.device=Object.fromEntries(["mhz","bias","p1","p2","readout","coherence"].filter(k=>!$("v_"+k).disabled).map(k=>[k,num("v_"+k)]));
    resources.slack=num("v_slack");
  }
  lockFlow(true);
  $("progress").hidden = false;
  write("status", "本地独立求解中，不调用 Agent。");
  const started = Date.now();
  const timer = setInterval(() => {
    write("status", "本地搜索中 · " + Math.round((Date.now() - started) / 1000) + " s · 请等待搜索完成");
  }, 500);
  try {
    const id = await api("/tasks", { task, resources });
    await refresh(id,true);
    write("status", "已保存本次独立求解结果 · " + id);
  } catch (error) {
    statusMsg(error);
  } finally {
    clearInterval(timer);
    lockFlow(false);
    $("progress").hidden = true;
  }
});

$("history").addEventListener("change", () => {
  if ($("history").value) select($("history").value).catch(statusMsg);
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

  phase(2);
  write("status", "已载入原版配置。");
});
$("copy-link").addEventListener("click", () => {
  copyText(location.href).then(() => toast("已复制当前记录链接")).catch((error) => toast(error.message));
});
$("edit").addEventListener("click", () => openEdit(false));
$("agent").onclick = () => {
  $("problem").value = "";
  invalidate();
  phase(1);
  $("problem").focus();
};
$("close").addEventListener("click", () => $("editor").close());
$("inspector-close").addEventListener("click", () => $("inspector").close());
$("inspector-copy").addEventListener("click", () => {
  if (!inspectorPayload) return;
  copyText(inspectorPayload).then(() => toast("已复制完整事件 JSON")).catch((error) => toast(error.message));
});
$("inspector").addEventListener("click", (event) => {
  if (event.target === $("inspector")) $("inspector").close();
});
$("spsa-toggle").addEventListener("click", () => {
  showAllSpsa = !showAllSpsa;
  if (current) render(current);
});
$("events-toggle").addEventListener("click", () => {
  showAllEvents = !showAllEvents;
  if (current) render(current);
});
$("history-toggle").addEventListener("click", () => {
  showAllHistory = !showAllHistory;
  renderHistory();
});
$("history-filter").addEventListener("input", renderHistory);
$("provider").addEventListener("change", () => {
  write("providerName", $("provider").selectedOptions[0].textContent);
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
  invalidate();
  if (!$("problem").value.trim()) return write("reason","请先输入题目，或选择一个示例。");
  const revision = inputRevision;
  const payload = { problem: $("problem").value, provider: $("provider").value };
  if (payload.provider === "custom") {
    for (const key of ["base", "key", "model"]) payload[key] = $(key).value.trim();
  }
  $("key").value = "";
  $("ask").disabled = true;
  write("reason", "正在建模…");
  try {
    const d = await api("/model", payload);
    if (revision !== inputRevision) return;
    await api("/validate",{task:d.task});
    if (revision !== inputRevision) return;
    proposed = d.task;
    write("reason","建模完成，请核对目标和输入数据。");
    write("modelTitle",summaryText(d.task));
    write("explanation",d.explanation || "");
    write("spec",JSON.stringify(d.task,null,2));
    $("review").hidden = false;
    $("confirmModel").focus();
  } catch (error) {
    if (revision === inputRevision) write("reason",error.message);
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

document.addEventListener("click", (event) => {
  const target = event.target instanceof Element ? event.target : null;
  if (!target) return;

  const copyButton = target.closest("[data-copy='qasm']");
  if (copyButton) {
    copyText(current?.qasm || "").then(() => toast("已复制 QASM")).catch((error) => toast(error.message));
    return;
  }
  const bitsRow = target.closest("[data-copy-bits]");
  if (bitsRow) {
    copyText(bitsRow.dataset.copyBits).then(() => toast("已复制比特串 " + bitsRow.dataset.copyBits))
      .catch((error) => toast(error.message));
    return;
  }
  const eventRow = target.closest("[data-event]");
  if (eventRow) {
    openEventInspector(Number(eventRow.dataset.event));
    return;
  }
  const pairRow = target.closest("[data-pair]");
  if (pairRow) {
    openPairInspector(Number(pairRow.dataset.pair));
    return;
  }
  const gate = target.closest("[data-gate]");
  if (gate) {
    openGateInspector(Number(gate.dataset.gate));
    return;
  }
  const node = target.closest("[data-node]");
  if (node) {
    openNodeInspector(Number(node.dataset.node));
    return;
  }
  const historyRow = target.closest("[data-history-id]");
  if (historyRow) {
    select(historyRow.dataset.historyId).catch(statusMsg);
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const target = event.target instanceof Element ? event.target : null;
  const actionable = target?.closest("[data-event],[data-pair],[data-gate],[data-node],[data-history-id]");
  if (!actionable) return;
  if (target.closest("button, a, input, select, textarea")) return;
  event.preventDefault();
  actionable.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
});

// The frozen record remains the sole source of search and measurement data.
let editing = false, draft = [], placement = [], drawing, original, undoStack = [];
let previewQueue = Promise.resolve(), serial = 0, baseline, drag;
const edits = new Map();
let recordKey, pendingGate;
function startDraft(record) {
  if (original !== record) {
    if (original) edits.set(recordKey, {draft, undoStack});
    original = record;
    recordKey = $("history").value;
    draft = edits.get(recordKey)?.draft ?? record.gates.slice();
    undoStack = edits.get(recordKey)?.undoStack ?? [];
    editing = false;
    baseline = null;
  }
  displayDraft();
}

function displayDraft() {
  clearHybrid();
  pendingGate = null;
  const c = original.config;
  $("circuit-section").classList.toggle("editing", editing);
  write("mode", editing ? "返回求解结果" : "手动编辑 →");
  $("mode").setAttribute("aria-pressed", editing);
  write("circuit-title", editing ? "手动编辑" : "原始线路 · 只读");
  $("undo").disabled = $("resetDraft").disabled = !undoStack.length;
  $("palette").innerHTML = c.gates.map(g => '<button data-add="'+esc(g)+'" aria-pressed="false" title="点击选择位置，或直接拖入线路">'+esc(g.toUpperCase())+'</button>').join("");
  draw({...original, gates: editing ? draft : original.gates});
  write("feedback", editing ? editHint() : "点击量子门可查看参数。进入手动编辑后，修改只作用于副本。");
  const ticket = ++serial;
  if (!editing) return;
  const gates = draft;
  const resources = Object.fromEntries(["initial","budget","steps","seed","depth","limit","edges","gates"].map(k=>[k,c[k]]));
  const preview = gates => api("/preview", {task:c.task, resources, gates});
  const lines = original.qasm.split("\n").slice(0,4);
  for (const [name,a,b] of gates) {
    lines.push(name + (name.startsWith("r") ? "("+b+")" : "")+" q["+a+"]"+(TWO.has(name)?",q["+b+"]":"")+";");
  }
  downloadLink("draftFile",lines.join("\n"),"draft.qasm");
  write("compare","正在模拟 · "+gates.length+" 个门");
  previewQueue = previewQueue.then(async () => {
    if (ticket !== serial) return;
    const base = baseline || await preview(original.gates);
    if (ticket !== serial) return;
    baseline = base;
    const next = JSON.stringify(gates) === JSON.stringify(original.gates) ? base : await preview(gates);
    if (ticket !== serial) return;
    const label = ({state:"保真度",distribution:"分布相似度",hamiltonian:"能量"})[c.kind] || "最优解概率";
    const row = (name,r) => "<tr><th>"+name+"</th><td>"+fmt(r.value,6)+"</td><td>"+r.size+"</td><td>"+r.depth+" / "+c.depth+"</td><td>"+r.two+" / "+c.limit+"</td></tr>";
    $("compare").innerHTML = "<table><thead><tr><th>理想模拟</th><th>"+label+"</th><th>门数</th><th>深度</th><th>双比特门</th></tr></thead><tbody>"+row("原版",base)+row("副本",next)+"</tbody></table>";
  }).catch(e=>{ if(ticket === serial) write("compare","模拟失败 · "+e.message); });
}
$("mode").onclick = () => phase(editing ? 3 : 4);
function clearHybrid() {
  $("schedule").hidden = true;
  write("hybridResult", "");
}
$("hybrid").oninput = clearHybrid;
$("compile").onclick = async () => {
  const ticket = serial, c = original.config;
  const fields = ["tol","mhz","bias"].map(id => $(id));
  if (fields.some(el => !el.value || !el.reportValidity())) return write("hybridResult","请检查三个参数。");
  const [tolerance,mhz,bias] = fields.map(el=>el.valueAsNumber);
  const resources = Object.fromEntries(["initial","budget","steps","seed","depth","limit","edges","gates","method"].map(k=>[k,c[k]]));
  clearHybrid();
  $("compile").disabled = true;
  fields.forEach(el=>el.disabled=true);
  write("hybridResult","正在收缩张量网络并校验输出…");
  try {
    await previewQueue;
    if(ticket !== serial) return;
    const r = await api("/compile",{task:c.task,resources,gates:draft,tolerance,mhz,bias:bias/100});
    if(ticket !== serial) return;
    if(r.after.size < r.before.size && !commitDraft(r.gates)) return;
    downloadLink("schedule",JSON.stringify(r,null,2),"digital-analog.json");
    $("schedule").hidden=false;
    const blocks = r.operations.filter(op=>op[0]==="zz").length;
    write("hybridResult", "门数 "+r.before.size+" → "+r.after.size+" · 深度 "+r.before.depth+" → "+r.after.depth+
      " · MPS 峰值键维 "+r.peak_bond+" · ZZ 段 "+blocks+" · 累计耦合 "+fmt(r.zz_us,5)+" μs。相对精简前输出的保真度，理想 "+
      fmt(r.ideal,8)+"，带偏差 "+fmt(r.biased,8)+(blocks?"。":"。无纠缠门，无需 ZZ 演化。"));
  } catch(e) {
    if(ticket===serial) write("hybridResult",e.message);
  } finally {
    $("compile").disabled=false;
    fields.forEach(el=>el.disabled=false);
  }
};
$("undo").onclick = () => { draft = undoStack.pop(); displayDraft(); };
$("resetDraft").onclick = () => commitDraft(original.gates.slice());
function commitDraft(next) {
  const c = original.config, levels = Array(c.n).fill(0);
  let pairs = 0;
  for (const [name,a,b] of next) {
    if (TWO.has(name)) {
      if (!c.edges.some(([i,j])=>i===a && j===b)) return write("feedback","不支持该有向连接，请选择相邻的可用比特。");
      levels[a] = levels[b] = Math.max(levels[a], levels[b])+1;
      pairs++;
    } else levels[a]++;
  }
  if (Math.max(...levels)>c.depth || pairs>c.limit) return write("feedback","超过原配置的深度或双比特门上限，未修改。");
  undoStack.push(draft);
  draft = next;
  displayDraft();
  return true;
}
function gateForm(index) {
  const [name,a,b] = draft[index];
  const wire = (id,value) => '<select id="'+id+'">'+Array.from({length:original.config.n},(_,i)=>'<option value="'+i+'" '+(value===i?"selected":"")+'>q'+i+'</option>').join("")+'</select>';
  return '<form id="editGate" data-index="'+index+'"><label>作用线 '+wire("wireA",a)+'</label>'+
    (TWO.has(name)?'<label>第二条线 '+wire("wireB",b)+'</label>':name.startsWith("r")?'<label>旋转角 (rad) <input id="theta" required type="number" step="any" min="-1000000" max="1000000" value="'+b+'"></label>':"")+
    '<button>应用</button><button type="button" id="removeGate">删除门</button><output id="gateError"></output></form>';
}
$("inspector-body").onsubmit = e => {
  e.preventDefault();
  const i = Number(e.target.dataset.index), next = draft.slice();
  next[i] = [draft[i][0],Number($("wireA").value),$("wireB")?Number($("wireB").value):$("theta")?Number($("theta").value):null];
  if (commitDraft(next)) $("inspector").close();
  else write("gateError",$("feedback").textContent);
};
$("inspector-body").addEventListener("click",e=>{
  if (e.target.id !== "removeGate") return;
  removeGate(Number($("editGate").dataset.index));
  $("inspector").close();
});
function removeGate(index) { commitDraft(draft.filter((_,i)=>i!==index)); }

function placeGate(name,index,a,layer) {
  const edges = original.config.edges;
  let b = index == null ? (name.startsWith("r") ? Math.PI/2 : null) : draft[index][2];
  if (TWO.has(name)) {
    const options = edges.filter(([q])=>q===a);
    if (!options.length) return write("feedback","该线没有可用的出边。");
    if (!options.some(([,q])=>q===b)) b = options[0][1];
  }
  const ordered = placement.filter(p=>p.index!==index).sort((x,y)=>x.layer-y.layer);
  const pos = ordered.filter(p=>p.layer<layer).length;
  const next = ordered.map(p=>draft[p.index]);
  next.splice(pos,0,[name,a,b]);
  commitDraft(next);
}
function editHint() {
  return "选一个门，再点线路上的 ＋。也可以直接拖入，点击已有门可修改或删除。";
}
function chooseGate(name, first = null) {
  pendingGate = name;
  canvasView.querySelectorAll(".insert-point").forEach(el => el.remove());
  for (const button of $("palette").children) {
    button.setAttribute("aria-pressed", button.dataset.add === name);
  }
  if (!name) return write("feedback", editHint());
  const svg = canvasView.firstElementChild;
  const c = original.config;
  const {top, lane, left, pitch} = drawing;
  let count = 0;
  for (let q = 0; q < c.n; q++) {
    const edge = c.edges.find(([i]) => i === q);
    if (TWO.has(name) && (!c.limit || (first === null ? !edge : !c.edges.some(([i,j]) => i === first && j === q)))) continue;
    const last = Math.max(0,...placement.filter(p => p.a === q || (TWO.has(p.gate) && p.b === q)).map(p => p.layer));
    const x = Math.min(svg.viewBox.baseVal.width-24, left + pitch * last + 28);
    const label = name.toUpperCase() + (first === null ? " 选择 q" : " q"+first+" → q") + q;
    const marker = document.createElementNS(svg.namespaceURI,"g");
    marker.setAttribute("class","insert-point");
    marker.setAttribute("transform","translate("+x+" "+(top+lane*q)+")");
    marker.setAttribute("tabindex","0");
    marker.setAttribute("role","button");
    marker.setAttribute("aria-label",label);
    marker.innerHTML = '<title>'+label+'</title><circle r="15"/><path d="M-7 0H7M0 -7V7"/>';
    marker.onclick = () => {
      if (!TWO.has(name)) placeGate(name,null,q,Infinity);
      else if (first === null) chooseGate(name,q);
      else commitDraft([...draft,[name,first,q]]);
    };
    marker.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        marker.onclick();
      }
    };
    svg.append(marker);
    count++;
  }
  const action = first !== null ? "已选 q"+first+"，点 ＋ 选择第二条线" :
    TWO.has(name) ? "点 ＋ 选择第一条线" : "点 ＋ 追加到该线";
  write("feedback",count ? name.toUpperCase()+" · "+action+"。按 Esc 取消。" : "当前硬件限制下没有可用连接。");
}
$("palette").onclick = e => {
  const name = e.target.dataset.add;
  if (name) chooseGate(pendingGate === name ? null : name);
};
const stage = $("circuit-section");
stage.addEventListener("pointerdown",e=>{
  const source = e.target.closest("[data-add],[data-gate]");
  if (!source || !editing || e.button!==0 || !e.isPrimary) return;
  const index = source.hasAttribute("data-gate") ? Number(source.dataset.gate) : null;
  drag = {source,index,name:source.dataset.add || draft[index][0],x:e.clientX,y:e.clientY,id:e.pointerId};
});
document.addEventListener("pointermove",e=>{
  if (!drag || drag.id!==e.pointerId) return;
  if (!drag.ghost) {
    if (Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5) return;
    stage.setPointerCapture(e.pointerId);
    drag.ghost = document.createElement("span");
    drag.ghost.className = "drag-gate";
    document.body.append(drag.ghost);
  }
  const point = new DOMPoint(e.clientX,e.clientY).matrixTransform(canvasView.firstElementChild.getScreenCTM().inverse());
  drag.a = Math.round((point.y-drawing.top)/drawing.lane);
  drag.layer = 1+Math.max(0,Math.floor((point.x-drawing.left)/drawing.pitch));
  drag.ghost.style.left = e.clientX+8+"px";
  drag.ghost.style.top = e.clientY+8+"px";
  drag.ghost.textContent = drag.name.toUpperCase() + (drag.a>=0 && drag.a<original.config.n?" · q"+drag.a:"");
});
function cancelDrag() { drag?.ghost?.remove(); drag = null; }
document.addEventListener("pointercancel",cancelDrag);
document.addEventListener("pointerup", e=>{
  if (!drag || drag.id!==e.pointerId) return;
  const {ghost,index,name,a,layer} = drag;
  cancelDrag();
  if (!ghost) return;
  const target = document.elementFromPoint(e.clientX,e.clientY);
  if (index!=null && target?.closest("#trash")) removeGate(index);
  else if (target?.closest("#circuit") && a>=0 && a<original.config.n) placeGate(name,index,a,layer);
});
document.addEventListener("click",e=>{
  const link = e.target.closest('a[href^="#"]');
  if (link && $("analysisPanel").contains($(link.hash.slice(1)))) $("analysisPanel").open = true;
},true);
let proposed, inputRevision = 0, activePhase = 1;
const examples = [
  "求六节点无向图的最大割。顶点为 0 到 5，边为 (0,1),(0,2),(0,3),(1,3),(2,3),(2,4),(3,4),(3,5),(4,5)，每条边权重为 1。",
  "用两个量子比特制备 Bell 态 Φ+，目标向量为 (|00⟩ + |11⟩)/√2，最大化保真度。",
  "求两比特 Hamiltonian H = −XX − ZZ 的最低能量。"
];
function lockFlow(lock) {
  for (const element of [$("form"),$("stepsNav"),$("history"),$("agent")]) element.inert = lock;
  $("run").disabled = lock;
}
function phase(step) {
  activePhase = step;
  document.body.dataset.phase = step;
  for (const button of document.querySelectorAll("[data-step]")) {
    const target = Number(button.dataset.step);
    button.disabled = target > step && !(step === 3 && target === 4);
    if (target === step) button.setAttribute("aria-current","step");
    else button.removeAttribute("aria-current");
  }
  $("circuit-section").classList.remove("expanded");
  $("expand").setAttribute("aria-pressed","false");
  write("expand","展开画布");
  if (step < 3) {
    request++;
    history.replaceState(null,"",location.pathname);
    $("history").value = "";
  }
  if (step === 3) $("analysisPanel").open = false;
  if (step === 2) write("status","");
  if (step >= 3 && original && editing !== (step === 4)) {
    editing = step === 4;
    displayDraft();
  }
  window.scrollTo({top:0,behavior:"instant"});
}
function invalidate() {
  proposed = null;
  inputRevision++;
  $("review").hidden = true;
  write("reason","");
}
$("problem").oninput = invalidate;
for (const button of document.querySelectorAll("[data-example]")) {
  button.onclick = () => {
    invalidate();
    $("problem").value = examples[button.dataset.example];
    $("problem").focus();
  };
}
$("confirmModel").onclick = () => {
  if (!proposed) return;
  if (task !== proposed) {
    const n = proposed.n_qubits;
    const edges = [];
    for (let i=1; i<n; ++i) edges.push([i-1,i],[i,i-1]);
    load(proposed,{initial:"0".repeat(n),gates:["h","rx","ry","rz","cx"],edges});
  }
  write("status","");
  phase(2);
};
for (const button of document.querySelectorAll("[data-step]")) {
  button.onclick = () => {
    const step = Number(button.dataset.step);
    if (step !== activePhase) phase(step);
  };
}
const initialTask = new URLSearchParams(location.search).get("task");
phase(1);
initTooltip();
api("/api/history").then(rows=>{
  populateHistory(rows);

  $("history").value = "";
  if(initialTask) return select(initialTask,true);
}).catch(e=>write("reason",e.message));
