// bug 分类体系的可视化前端：读 bugs/taxonomy.json 与 bugs/cases/*/case.json，
// 画分类树、检出矩阵和样例详情。
// 这里不写死任何分类、样例或结论文字：结论的显示文字来自 /api/meta（bugtax.meta()），
// 验证与重放的结果来自 /api/check/<样例 id>；两个接口都不可用时只显示数据里的预期结论。

import {
  buildModel, subtreeCases, summarize, layout, diffLines, buildStateRows,
  highlightPython, esc, toneOf, labelOf,
} from "./model.js";

const BUGS = new URL("..", import.meta.url);
const REPO = new URL("../", BUGS);
const API = new URL("/api/", location.href);
const $ = sel => document.querySelector(sel);

const state = {
  model: null,
  meta: null,            // /api/meta 的内容；没有接口时为 null，显示原始代码
  api: true,             // 验证接口是否可用
  results: new Map(),    // 样例 id -> { 制品名: 结论 }
  sources: new Map(),    // 样例 id -> { 制品名: { url, text } }
  selected: null,        // { kind: "node" | "case", id }
  query: "",
  view: "tree",
  codeArtifact: null,    // 详情里正在看的代码
  codeMode: "code",      // code | diff
  showAllCells: false,
  transform: { x: 0, y: 0, k: 1 },
  checking: false,
  panelToken: 0,
  layout: null,
};

async function getJSON(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  return res.json();
}

const artifactsOf = c => state.meta ? Object.keys(state.meta.artifacts) : Object.keys(c.expect ?? {});
const primaryOf = c => state.meta?.primary ?? artifactsOf(c)[0];
const referenceOf = c => state.meta?.reference ?? artifactsOf(c)[1] ?? primaryOf(c);
const artifactLabel = name => state.meta?.artifacts?.[name] ?? name;
const triggerOf = (c, artifact) => c.trigger?.[artifact] ?? c.trigger ?? {};
const matches = text => !state.query || String(text ?? "").toLowerCase().includes(state.query);

// ---- 结论 ----

/** 样例某个制品在某方面的结论：验证过显示实际结论，否则显示预期结论（虚线框）。 */
function verdict(c, artifact, kind) {
  const actual = state.results.get(c.id)?.[artifact];
  const code = actual?.[kind] || c.expect?.[artifact]?.[kind];
  const pending = !actual?.[kind];
  const label = code ? labelOf(state.meta, artifact, kind, code) : "—";
  const tone = toneOf(state.meta, artifact, kind, code);
  const title = pending ? "预期（尚未验证）" : "实际";
  return `<span class="v tone-${tone}${pending ? " pending" : ""}" title="${title}">${esc(label)}</span>`;
}

function verdictTable(c) {
  const arts = artifactsOf(c).filter(a => c.expect?.[a]);
  const actual = state.results.get(c.id);
  const rows = arts.map(a => {
    const exp = c.expect[a] ?? {};
    const act = actual?.[a];
    const cell = kind => {
      const ok = act && act[kind] === exp[kind];
      const mark = act ? (ok ? `<span class="mark ok" title="与预期相符">✓</span>`
                            : `<span class="mark no" title="与预期不符">✗</span>`) : "";
      return `<td>${verdict(c, a, kind)}${mark}</td>`;
    };
    return `<tr><th>${esc(artifactLabel(a))}</th>${cell("static")}${cell("replay")}</tr>`;
  }).join("");
  return `<table class="verdicts">
    <thead><tr><th></th><th>验证器</th><th>触发数据重放</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

// ---- 顶部 ----

function renderSummary() {
  const primary = state.meta?.primary ?? "buggy";
  const s = summarize(state.model, state.results, primary);
  const pills = [`<span class="pill">${s.total} 个样例</span>`];
  // 顺序跟接口给的结论表一致（检出、漏检、未知、前端拒绝、错误），不随验证完成的先后变
  const order = Object.keys(state.meta?.buggy_static ?? {});
  const codes = [...new Set([...order, ...Object.keys(s.byStatic)])];
  for (const code of codes) {
    const n = s.byStatic[code];
    if (!n) continue;
    pills.push(`<span class="pill tone-${toneOf(state.meta, primary, "static", code)}">` +
               `${esc(labelOf(state.meta, primary, "static", code))} ${n}</span>`);
  }
  if (s.checked < s.total) pills.push(`<span class="pill tone-dim">待验证 ${s.total - s.checked}</span>`);
  if (s.mismatch) pills.push(`<span class="pill tone-bad">与预期不符 ${s.mismatch}</span>`);
  $("#summary").innerHTML = pills.join("");
}

function renderChips() {
  $("#chips").innerHTML = state.model.categories.map(id =>
    `<button class="chip" data-node="${esc(id)}">${esc(state.model.nodes.get(id).title)}</button>`
  ).join("");
}

// ---- 分类树 ----

function subtreeKeys(nodeId) {
  const keys = new Set();
  for (const c of subtreeCases(state.model, nodeId)) keys.add("case:" + c);
  const walk = id => {
    keys.add("node:" + id);
    for (const child of state.model.nodes.get(id).children) walk(child);
  };
  walk(nodeId);
  return keys;
}

/** 搜索时哪些节点 / 样例命中，以及命中的祖先（保留路径）。 */
function searchKeys() {
  const hit = new Set(), path = new Set();
  if (!state.query) return { hit, path };
  for (const node of state.model.nodes.values()) {
    if (matches(node.title) || matches(node.id) || matches(node.description)) hit.add("node:" + node.id);
  }
  for (const c of state.model.cases.values()) {
    if (matches(c.title) || matches(c.id) || matches(c.note) || matches(c.frontend)) hit.add("case:" + c.id);
  }
  for (const key of hit) {
    const id = key.slice(5);
    const starts = key.startsWith("node:") ? [id] : (state.model.caseNodes.get(id) ?? []);
    for (const start of starts) {
      let cur = start;
      while (cur && !path.has("node:" + cur)) {
        path.add("node:" + cur);
        cur = state.model.nodes.get(cur).parents[0];
      }
    }
  }
  return { hit, path };
}

/** 看一个样例时该放大哪一块：它所在叶子的那一组（叶子的父节点的子树），连同样例本身。 */
function contextKeys(sel) {
  if (sel?.kind !== "case") return null;
  const leaf = state.model.nodes.get((state.model.caseNodes.get(sel.id) ?? [])[0]);
  if (!leaf) return null;
  const keys = subtreeKeys(leaf.parents[0] ?? leaf.id);
  keys.add("case:" + sel.id);
  return keys;
}

/** 当前选中项对应的放大范围：分类节点是它的子树，样例是它所在的那一组。 */
function currentKeys() {
  const sel = state.selected;
  if (!sel) return null;
  return sel.kind === "node" ? subtreeKeys(sel.id) : contextKeys(sel);
}

function renderTree() {
  const L = state.layout = layout(state.model);
  const primary = state.meta?.primary ?? "buggy";
  const { hit, path } = searchKeys();
  const selectedKey = state.selected ? state.selected.kind + ":" + state.selected.id : "";
  const links = L.links.map(l => {
    const a = L.items.get(l.from), b = L.items.get(l.to);
    const x1 = a.x + a.w, y1 = a.cy, x2 = b.x;
    if (l.kind === "cross") {
      const y2 = b.y + 9, dx = Math.max(48, Math.abs(x2 - x1) / 2);
      return `<path class="link cross" d="M${x1} ${y1} C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}"/>`;
    }
    const y2 = b.cy, dx = (x2 - x1) / 2;
    return `<path class="link" d="M${x1} ${y1} C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}"/>`;
  }).join("");
  const boxes = [...L.items.values()].map(item => {
    const key = item.key;
    const cls = [key === selectedKey ? "selected" : "",
                 hit.has(key) ? "hit" : (state.query && !path.has(key) ? "dim" : "")].join(" ");
    let inner;
    if (item.kind === "node") {
      const node = state.model.nodes.get(item.id);
      const n = subtreeCases(state.model, node.id).length;
      inner = `<div class="title">${esc(node.title)}</div>
        <div class="sub"><code>${esc(node.id)}</code><span class="count" title="子树下的样例数">${n || "—"}</span></div>`;
    } else {
      const c = state.model.cases.get(item.id);
      inner = `<div class="title">${esc(c.title)}</div>
        <div class="sub">${verdict(c, primary, "static")}${verdict(c, primary, "replay")}</div>`;
    }
    return `<g class="item ${item.kind} ${cls}" data-key="${esc(key)}" transform="translate(${item.x} ${item.y})">
      <foreignObject width="${item.w}" height="${item.h}">
        <div xmlns="http://www.w3.org/1999/xhtml" class="box">${inner}</div>
      </foreignObject></g>`;
  }).join("");
  $("#viewport").innerHTML = `<g class="links">${links}</g><g class="boxes">${boxes}</g>`;
  applyTransform();
}

function applyTransform() {
  const { x, y, k } = state.transform;
  $("#viewport").setAttribute("transform", `translate(${x} ${y}) scale(${k})`);
}

function fitTo(keys = null) {
  const L = state.layout;
  const items = [...L.items.values()].filter(i => !keys || keys.has(i.key));
  if (!items.length) return;
  const x0 = Math.min(...items.map(i => i.x)), y0 = Math.min(...items.map(i => i.y));
  const x1 = Math.max(...items.map(i => i.x + i.w)), y1 = Math.max(...items.map(i => i.y + i.h));
  const svg = $("#graph"), pad = 28;
  const vw = svg.clientWidth - pad * 2, vh = svg.clientHeight - pad * 2;
  const k = Math.max(0.25, Math.min(vw / (x1 - x0), vh / (y1 - y0), 1.15));
  state.transform = { k, x: pad + (vw - (x1 - x0) * k) / 2 - x0 * k,
                      y: pad + (vh - (y1 - y0) * k) / 2 - y0 * k };
  applyTransform();
}

function zoomAt(px, py, factor) {
  const t = state.transform;
  const k = Math.max(0.2, Math.min(2.5, t.k * factor));
  state.transform = { k, x: px - (px - t.x) * k / t.k, y: py - (py - t.y) * k / t.k };
  applyTransform();
}

// ---- 检出矩阵 ----

function renderMatrix() {
  const primary = state.meta?.primary ?? "buggy";
  const rows = [...state.model.cases.values()].filter(c =>
    matches(c.title) || matches(c.id) || matches(c.note) ||
    (state.model.caseNodes.get(c.id) ?? []).some(id => {
      const n = state.model.nodes.get(id);
      return matches(n.title) || matches(n.id);
    })
  ).map(c => {
    const leaves = (state.model.caseNodes.get(c.id) ?? []).map(id => state.model.nodes.get(id).title);
    const actual = state.results.get(c.id);
    const ok = actual ? (Object.values(actual).every(v => v.ok) ? "✓" : "✗") : "";
    return `<tr data-case="${esc(c.id)}" class="${state.selected?.id === c.id ? "selected" : ""}">
      <td><span class="row-title">${esc(c.title)}</span><code>${esc(c.id)}</code></td>
      <td>${esc(leaves.join("、"))}</td>
      <td>${esc(c.frontend ?? "")}</td>
      <td>${verdict(c, primary, "static")}</td>
      <td>${verdict(c, primary, "replay")}</td>
      <td class="mark ${ok === "✓" ? "ok" : "no"}">${ok}</td></tr>`;
  }).join("");
  $("#matrix").innerHTML = `<table>
    <thead><tr><th>样例</th><th>所属分类</th><th>前端</th><th>验证器</th><th>触发数据重放</th><th>符合预期</th></tr></thead>
    <tbody>${rows || `<tr><td colspan="6" class="hint">没有匹配的样例</td></tr>`}</tbody></table>`;
}

// ---- 详情：分类节点 ----

const nodeChip = id => {
  const n = state.model.nodes.get(id);
  return `<button class="chip" data-node="${esc(id)}">${esc(n.title)}</button>`;
};

const caseItem = c => `<li><button class="case-row${state.selected?.id === c.id ? " selected" : ""}" data-case="${esc(c.id)}">
  <span class="row-title">${esc(c.title)}</span><code>${esc(c.id)}</code>
  <span class="row-verdicts">${verdict(c, primaryOf(c), "static")}${verdict(c, primaryOf(c), "replay")}</span>
</button></li>`;

function nodePanel(node) {
  const cases = subtreeCases(state.model, node.id).map(id => state.model.cases.get(id));
  const others = node.crossParents.map(id => state.model.nodes.get(id).title);
  return `
    <div class="kicker">分类节点</div>
    <h2>${esc(node.title)}</h2>
    <code class="ident">${esc(node.id)}</code>
    ${node.description ? `<p class="desc">${esc(node.description)}</p>` : ""}
    ${others.length ? `<p class="hint">同时归入：${esc(others.join("、"))}</p>` : ""}
    ${node.parents.length ? `<h3>归入</h3><div class="chips">${node.parents.map(nodeChip).join("")}</div>` : ""}
    ${node.children.length ? `<h3>细分</h3><div class="chips">${node.children.map(nodeChip).join("")}</div>` : ""}
    <h3>样例 <span class="n">${cases.length}</span></h3>
    ${cases.length ? `<ul class="case-list">${cases.map(caseItem).join("")}</ul>`
                   : `<p class="hint">这个分类下还没有样例。</p>`}`;
}

// ---- 详情：样例 ----

async function loadSources(c) {
  if (state.sources.has(c.id)) return state.sources.get(c.id);
  const dir = new URL(`cases/${encodeURIComponent(c.id)}/`, BUGS);
  const out = {};
  await Promise.all(artifactsOf(c).map(async name => {
    if (!c[name]) return;
    // 路径先按样例目录找，找不到再按仓库根（与 Python 侧 load_case 的规则一致）
    for (const base of [dir, REPO]) {
      const url = new URL(c[name], base);
      const res = await fetch(url, { cache: "no-store" }).catch(() => null);
      if (res && res.ok) { out[name] = { url, text: await res.text() }; return; }
    }
  }));
  state.sources.set(c.id, out);
  return out;
}

function codeRows(lines, mark = () => "") {
  const html = highlightPython(lines);
  return html.map((text, i) =>
    `<div class="ln${mark(i) ? " " + mark(i) : ""}"><span class="no">${i + 1}</span><span class="tx">${text || " "}</span></div>`
  ).join("");
}

function codeBlock(c, sources) {
  const primary = primaryOf(c), reference = referenceOf(c);
  const arts = artifactsOf(c).filter(a => sources[a]);
  if (state.codeMode === "diff") {
    const from = primary;
    const to = state.codeArtifact !== primary ? state.codeArtifact : reference;
    if (!sources[from] || !sources[to]) return `<p class="hint">没有可以对比的两份代码。</p>`;
    const rows = diffLines(sources[from].text, sources[to].text).map(d =>
      `<div class="ln ${d.type}"><span class="no">${d.a ?? ""}</span><span class="no">${d.b ?? ""}</span>
       <span class="sign">${d.type === "del" ? "−" : d.type === "add" ? "+" : " "}</span>
       <span class="tx">${esc(d.text) || " "}</span></div>`).join("");
    return `<div class="code diff"><div class="diff-head">${esc(artifactLabel(from))} → ${esc(artifactLabel(to))}</div>${rows}</div>`;
  }
  const src = sources[state.codeArtifact];
  if (!src) return `<p class="hint">没有这份代码。</p>`;
  return `<div class="code">${codeRows(src.text.replace(/\n$/, "").split("\n"))}</div>`;
}

function codeTabs(c, sources) {
  const arts = artifactsOf(c).filter(a => sources[a]);
  const tabs = arts.map(a =>
    `<button class="tab${state.codeArtifact === a && state.codeMode === "code" ? " on" : ""}" data-artifact="${esc(a)}">${esc(artifactLabel(a))}</button>`
  ).join("");
  const diff = arts.length > 1
    ? `<button class="tab${state.codeMode === "diff" ? " on" : ""}" data-mode="diff">差异</button>` : "";
  const src = sources[state.codeArtifact];
  const where = src ? `<span class="path" title="${esc(src.url.pathname)}">${esc(decodeURIComponent(src.url.pathname).replace(/^\//, ""))}</span>` : "";
  return `<div class="tabs">${tabs}${diff}${where}</div>`;
}

const kvTable = (title, obj) => `<h3>${esc(title)}</h3><table class="kv"><tbody>${
  Object.entries(obj).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</td></tr>`).join("")
}</tbody></table>`;

function triggerBlock(c) {
  const primary = primaryOf(c);
  const t = triggerOf(c, primary);
  const parts = [];
  for (const [key, value] of Object.entries(t)) {
    if (key === "buffers" || key === "order" || !value || typeof value !== "object") continue;
    parts.push(kvTable(key, value));
  }
  if (t.buffers) {
    parts.push(`<h3>buffers</h3><table class="kv"><thead><tr><th>缓冲区</th><th>起始地址</th><th>大小</th><th>初值</th></tr></thead><tbody>${
      Object.entries(t.buffers).map(([name, b]) => {
        const init = b.init ?? "zeros";
        return `<tr><th>${esc(name)}</th><td>${esc(b.base ?? 0)}</td><td>${esc(b.size ?? "—")}</td>
          <td>${esc(Array.isArray(init) ? `[${init.join(", ")}]` : init)}</td></tr>`;
      }).join("")}</tbody></table>`);
  }
  if (t.order) {
    parts.push(`<h3>order <span class="n">固定的执行顺序</span></h3><div class="order">${
      t.order.map(item => {
        const named = typeof item[0] === "string";
        const kernel = named ? item[0] : "";
        const unit = (named ? item.slice(1) : item).join(", ");
        return `<span class="step">${kernel ? `<b>${esc(kernel)}</b> ` : ""}(${esc(unit)})</span>`;
      }).join('<span class="arrow">→</span>')}</div>`);
  }
  const others = artifactsOf(c).filter(a => a !== primary && c.trigger?.[a]);
  if (others.length) {
    parts.push(`<details class="more"><summary>${others.map(a => esc(artifactLabel(a))).join("、")}用的是另一组触发数据</summary>${
      others.map(a => `<h4>${esc(artifactLabel(a))}</h4><pre class="json">${esc(JSON.stringify(c.trigger[a], null, 2))}</pre>`).join("")}</details>`);
  }
  return parts.join("");
}

function statesBlock(c) {
  const primary = primaryOf(c);
  const res = state.results.get(c.id)?.[primary];
  if (!res?.states || !Object.keys(res.states).length) {
    return `<p class="hint">${state.api ? "验证后显示每种调度下的最终状态。" : "验证接口不可用，没有最终状态。"}</p>`;
  }
  const schedules = state.meta?.schedules ?? Object.keys(res.states);
  const reference = res.reference_states?.[schedules[0]];
  const table = buildStateRows(triggerOf(c, primary), res.states, reference, schedules);
  if (!table.rows.length) return `<p class="hint">这次重放没有留下可比较的状态。</p>`;
  const fmt = v => v === undefined ? "" : typeof v === "number" && Number.isInteger(v) ? String(v) : String(v);
  const interesting = table.rows.flatMap(r => r.cells.filter(x => x.varies || x.differs).map(x => [r, x]));
  const shown = state.showAllCells ? table.rows.flatMap(r => r.cells.map(x => [r, x])) : interesting;
  const limit = 160;
  const body = shown.slice(0, limit).map(([r, x]) => `<tr class="${x.varies ? "varies" : x.differs ? "differs" : ""}">
    <th>${esc(r.label)}${r.size > 1 ? ` + ${x.offset}` : ""}</th><td>${esc(fmt(x.init))}</td>
    ${table.names.map(s => `<td>${esc(fmt(x.values[s]))}</td>`).join("")}
    ${reference ? `<td>${esc(fmt(x.reference))}</td>` : ""}</tr>`).join("");
  const notes = [];
  if (table.varies) notes.push(`<span class="pill tone-bad">${table.varies} 个地址的值随调度而变</span>`);
  if (table.differs) notes.push(`<span class="pill tone-warn">${table.differs} 个地址与修好的版本不同</span>`);
  if (!table.varies && !table.differs) notes.push(`<span class="pill tone-good">所有地址的值在各调度下相同${reference ? "，也与修好的版本相同" : ""}</span>`);
  if (table.capped) notes.push(`<span class="pill tone-dim">地址太多，只列了前一部分</span>`);
  const more = shown.length > limit ? `<p class="hint">共 ${shown.length} 个地址，只列了前 ${limit} 个。</p>` : "";
  const toggle = interesting.length
    ? `<button class="link" id="toggle-cells">${state.showAllCells ? "只看有差异的地址" : `显示全部地址（${table.rows.reduce((n, r) => n + r.cells.length, 0)}）`}</button>` : "";
  return `<div class="notes">${notes.join("")}</div>
    <table class="states"><thead><tr><th>地址</th><th>初值</th>
      ${table.names.map(s => `<th>${esc(s)}</th>`).join("")}
      ${reference ? `<th>${esc(artifactLabel(referenceOf(c)))}</th>` : ""}</tr></thead>
      <tbody>${body}</tbody></table>${more}${toggle}`;
}

async function casePanel(c) {
  const token = ++state.panelToken;
  const arts = artifactsOf(c);
  if (!arts.includes(state.codeArtifact)) state.codeArtifact = primaryOf(c);
  $("#panel").innerHTML = `
    <div class="kicker">样例 · ${esc(c.frontend ?? "")}</div>
    <h2>${esc(c.title)}</h2>
    <code class="ident">${esc(c.id)}</code>
    ${c.note ? `<p class="desc">${esc(c.note)}</p>` : ""}
    <h3>结论 <span class="n">预期 → 实际</span></h3>
    ${verdictTable(c)}
    <h3>代码</h3>
    <div id="code-area"><p class="hint">加载代码…</p></div>
    <h3>触发数据 <span class="n">${esc(artifactLabel(primaryOf(c)))}</span></h3>
    ${triggerBlock(c)}
    <h3>不同调度下的最终状态</h3>
    <div id="states-area">${statesBlock(c)}</div>`;
  const sources = await loadSources(c);
  if (token !== state.panelToken) return;
  renderCode(c, sources);
}

function renderCode(c, sources) {
  $("#code-area").innerHTML = codeTabs(c, sources) + codeBlock(c, sources);
}

function renderPanel() {
  const sel = state.selected;
  if (!sel) {
    $("#panel").innerHTML = `<p class="hint">点左边的分类节点或样例查看详情。</p>`;
  } else if (sel.kind === "node") {
    $("#panel").innerHTML = nodePanel(state.model.nodes.get(sel.id));
  } else {
    casePanel(state.model.cases.get(sel.id));
  }
}

function refresh() {
  renderSummary();
  if (state.view === "tree") renderTree(); else renderMatrix();
}

// ---- 交互 ----

function select(kind, id, fit = false) {
  state.selected = { kind, id };
  if (kind === "case") {
    const c = state.model.cases.get(id);
    state.codeArtifact = primaryOf(c);
    state.codeMode = "code";
    state.showAllCells = false;
  }
  refresh();
  renderPanel();
  if (fit && kind === "node") fitTo(subtreeKeys(id));
  const url = new URL(location.href);
  url.searchParams.set(kind, id);
  url.searchParams.delete(kind === "case" ? "node" : "case");
  history.replaceState(null, "", url);
}

function bind() {
  $("#search").addEventListener("input", e => { state.query = e.target.value.trim().toLowerCase(); refresh(); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") { state.query = ""; $("#search").value = ""; refresh(); }
  });
  document.addEventListener("click", e => {
    const t = e.target.closest("[data-node], [data-case], [data-artifact], [data-mode], [data-view], #toggle-cells, #recheck");
    if (!t) return;
    if (t.dataset.node) select("node", t.dataset.node, true);
    else if (t.dataset.case) select("case", t.dataset.case);
    else if (t.dataset.artifact || t.dataset.mode) {
      const c = state.model.cases.get(state.selected?.id);
      if (t.dataset.mode) state.codeMode = t.dataset.mode;
      else { state.codeArtifact = t.dataset.artifact; state.codeMode = "code"; }
      renderCode(c, state.sources.get(c.id) ?? {});
    } else if (t.dataset.view) setView(t.dataset.view);
    else if (t.id === "toggle-cells") {
      state.showAllCells = !state.showAllCells;
      $("#states-area").innerHTML = statesBlock(state.model.cases.get(state.selected.id));
    } else if (t.id === "recheck") runChecks(true);
  });

  // 缩放与拖动
  const svg = $("#graph");
  svg.addEventListener("wheel", e => {
    e.preventDefault();
    const box = svg.getBoundingClientRect();
    zoomAt(e.clientX - box.left, e.clientY - box.top, Math.exp(-e.deltaY * 0.0015));
  }, { passive: false });
  let drag = null, moved = false;
  svg.addEventListener("pointerdown", e => {
    drag = { x: e.clientX, y: e.clientY, tx: state.transform.x, ty: state.transform.y };
    moved = false;
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove", e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    state.transform.x = drag.tx + dx;
    state.transform.y = drag.ty + dy;
    applyTransform();
  });
  const end = e => {
    if (drag) svg.releasePointerCapture(e.pointerId);
    drag = null;
    setTimeout(() => { moved = false; }, 0);
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  svg.addEventListener("click", e => {
    if (moved) return;
    const g = e.target.closest("[data-key]");
    if (!g) return;
    const [kind, id] = g.dataset.key.split(":");
    select(kind, id);
  });
  $("#zoom-in").addEventListener("click", () => zoomAt(svg.clientWidth / 2, svg.clientHeight / 2, 1.25));
  $("#zoom-out").addEventListener("click", () => zoomAt(svg.clientWidth / 2, svg.clientHeight / 2, 0.8));
  $("#zoom-fit").addEventListener("click", () => fitTo());
  window.addEventListener("resize", () => { if (state.view === "tree") fitTo(currentKeys()); });
}

function setView(view) {
  state.view = view;
  $("#graph").hidden = view !== "tree";
  $("#matrix").hidden = view !== "matrix";
  $("#toolbar").hidden = view !== "tree";
  for (const b of document.querySelectorAll("[data-view]")) b.classList.toggle("on", b.dataset.view === view);
  refresh();
  if (view === "tree") fitTo();
}

/** 逐个样例跑验证与重放（串行：求解器不并发），结果陆续显示在树上。 */
async function runChecks(refresh = false) {
  if (!state.api || state.checking) return;
  state.checking = true;
  $("#recheck").disabled = true;
  try {
    for (const id of state.model.cases.keys()) {
      if (!refresh && state.results.has(id)) continue;
      try {
        const data = await getJSON(new URL(`check/${encodeURIComponent(id)}${refresh ? "?refresh=1" : ""}`, API));
        state.results.set(id, data.verdicts);
      } catch (e) {
        if (e.message.startsWith("404")) state.results.set(id, {});
        else { state.api = false; break; }
      }
      refreshAll();
    }
  } finally {
    state.checking = false;
    $("#recheck").disabled = false;
    refreshAll();
  }
}

function refreshAll() {
  renderSummary();
  if (state.view === "tree") renderTree(); else renderMatrix();
  if (state.selected?.kind === "case") {
    const c = state.model.cases.get(state.selected.id);
    if ($("#states-area")) $("#states-area").innerHTML = statesBlock(c);
    if (state.sources.has(c.id)) renderCode(c, state.sources.get(c.id));
  } else {
    renderPanel();
  }
}

async function init() {
  const { nodes } = await getJSON(new URL("taxonomy.json", BUGS));
  const ids = [...new Set(nodes.flatMap(n => n.cases ?? []))];
  const cases = {};
  await Promise.all(ids.map(async id => {
    cases[id] = await getJSON(new URL(`cases/${encodeURIComponent(id)}/case.json`, BUGS));
  }));
  state.model = buildModel({ nodes, cases });
  try {
    state.meta = await getJSON(new URL("meta", API));
  } catch {
    state.api = false;
    $("#notice").hidden = false;
    $("#notice").textContent = "验证接口不可用（不是用 tools/bug_taxonomy_viewer.py 启动的）：只显示数据里的预期结论。";
  }
  for (const problem of state.model.problems) console.warn("分类体系有问题", problem);
  bind();
  renderChips();
  // 链接里可以直接指定要看的样例或分类：?case=<id> / ?node=<id> / ?view=matrix
  const params = new URLSearchParams(location.search);
  if (params.get("view") === "matrix") setView("matrix");
  if (params.get("case") && state.model.cases.has(params.get("case"))) {
    select("case", params.get("case"));
    if (params.get("diff")) state.codeMode = "diff";   // ?case=<id>&diff=1 直接看代码差异
    if (state.view === "tree") fitTo(contextKeys(state.selected));
  } else if (params.get("node") && state.model.nodes.has(params.get("node"))) {
    select("node", params.get("node"), true);
  } else {
    select("node", state.model.roots[0]);
    if (state.view === "tree") fitTo();
  }
  runChecks();
}

init().catch(e => {
  $("#notice").hidden = false;
  $("#notice").textContent = `加载失败：${e.message}`;
});
