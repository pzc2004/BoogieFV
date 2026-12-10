// bug 分类体系前端的数据建模：把 taxonomy.json 与 case.json 变成图、布局、代码差异和状态对比。
// 这个文件不碰 DOM（node --test 可以直接测），也没有任何写死的分类或样例：
// 节点、样例、代码路径、触发数据、预期结论全部来自运行时读进来的 JSON。

/** 读进来的 { nodes, cases } -> 图模型。
 *  nodes: taxonomy.json 的 nodes；cases: { 样例 id: case.json 的内容 }。 */
export function buildModel({ nodes, cases }) {
  const byId = new Map();
  for (const n of nodes) {
    byId.set(n.id, {
      id: n.id,
      title: n.title ?? n.id,
      description: n.description ?? "",
      parents: [],
      caseIds: [...(n.cases ?? [])],
      children: [],       // 主父节点下的子节点（树布局用）
      crossParents: [],   // 其余父节点：只画一条虚线
    });
  }
  const problems = [];
  for (const n of nodes) {
    const node = byId.get(n.id);
    for (const p of n.parents ?? []) {
      if (byId.has(p)) node.parents.push(p);
      else problems.push({ kind: "missing-parent", node: n.id, parent: p });
    }
    for (const c of node.caseIds) {
      if (!cases[c]) problems.push({ kind: "missing-case", node: n.id, case: c });
    }
  }
  for (const node of byId.values()) {
    if (node.parents.length) {
      const [primary, ...rest] = node.parents;
      byId.get(primary).children.push(node.id);
      node.crossParents = rest;
    }
  }
  for (const node of byId.values()) node.children.sort();
  const roots = [...byId.values()].filter(n => n.parents.length === 0).map(n => n.id).sort();
  const caseMap = new Map();
  for (const [id, data] of Object.entries(cases)) caseMap.set(id, { id, ...data });
  const caseNodes = new Map();   // 样例 id -> 挂了它的节点 id
  for (const node of byId.values()) {
    for (const c of node.caseIds) {
      if (!caseNodes.has(c)) caseNodes.set(c, []);
      caseNodes.get(c).push(node.id);
    }
  }
  return {
    nodes: byId,
    roots,
    cases: caseMap,
    caseNodes,
    problems,
    categories: roots.flatMap(r => byId.get(r).children),
  };
}

/** 某个节点子树下的全部样例 id（去重）。 */
export function subtreeCases(model, nodeId) {
  const out = new Set();
  const walk = id => {
    const node = model.nodes.get(id);
    if (!node) return;
    for (const c of node.caseIds) if (model.cases.has(c)) out.add(c);
    for (const child of node.children) walk(child);
  };
  walk(nodeId);
  return [...out];
}

/** 汇总：{ total, checked, mismatch, byStatic }。primary 是"带 bug 的代码"那个制品名。 */
export function summarize(model, results, primary) {
  const counts = { total: model.cases.size, checked: 0, mismatch: 0, byStatic: {} };
  for (const id of model.cases.keys()) {
    const r = results.get(id);
    if (!r) continue;
    counts.checked++;
    const code = r[primary]?.static ?? "error";
    counts.byStatic[code] = (counts.byStatic[code] ?? 0) + 1;
    if (!Object.values(r).every(v => v.ok)) counts.mismatch++;
  }
  return counts;
}

/** 结论的色调与文字：都查接口给的表（bugtax.meta()），没有接口时退回到原始代码。 */
export function toneOf(meta, artifact, kind, code) {
  if (!code) return "dim";
  const role = meta?.primary && artifact === meta.primary ? "buggy" : "default";
  return meta?.tones?.[role]?.[kind]?.[code] ?? "dim";
}

export function labelOf(meta, artifact, kind, code) {
  if (!code) return "";
  if (kind === "static") {
    const role = meta?.primary && artifact === meta.primary ? "buggy_static" : "static";
    return meta?.[role]?.[code] ?? code;
  }
  return meta?.[kind]?.[code] ?? code;
}

/** 树布局：根在左，子节点在右，叶子右边排它的样例。
 *  返回 { items: Map(key -> {key, kind, id, x, y, w, h, cy, depth}), links, width, height }。 */
export function layout(model, opts = {}) {
  const nodeW = opts.nodeW ?? 208, nodeH = opts.nodeH ?? 60;
  const caseW = opts.caseW ?? 236, caseH = opts.caseH ?? 52;
  const gapX = opts.gapX ?? 64, gapY = opts.gapY ?? 14;
  const rowH = Math.max(nodeH, caseH) + gapY;
  const span = nodeW + gapX;
  const rows = new Map();
  const items = new Map();
  const links = [];

  const measure = id => {
    const node = model.nodes.get(id);
    let h = 0;
    for (const c of node.children) h += measure(c);
    if (!node.children.length) {
      h = Math.max(1, node.caseIds.filter(c => model.cases.has(c)).length);
    }
    rows.set(id, h);
    return h;
  };
  let total = 0;
  for (const r of model.roots) total += measure(r);

  const put = (item) => { item.y = item.cy - item.h / 2; items.set(item.key, item); return item; };
  const place = (id, depth, top) => {
    const node = model.nodes.get(id);
    const x = depth * span;
    if (node.children.length) {
      let y = top;
      for (const c of node.children) {
        place(c, depth + 1, y);
        links.push({ from: "node:" + id, to: "node:" + c, kind: "tree" });
        y += rows.get(c);
      }
      const first = items.get("node:" + node.children[0]);
      const last = items.get("node:" + node.children[node.children.length - 1]);
      put({ key: "node:" + id, kind: "node", id, x, w: nodeW, h: nodeH, depth,
            cy: (first.cy + last.cy) / 2 });
      return;
    }
    const ids = node.caseIds.filter(c => model.cases.has(c));
    const block = Math.max(1, ids.length) * rowH - gapY;
    const cy = top * rowH + (rows.get(id) * rowH - gapY) / 2;
    put({ key: "node:" + id, kind: "node", id, x, w: nodeW, h: nodeH, depth, cy });
    ids.forEach((cid, i) => {
      const item = put({ key: "case:" + cid, kind: "case", id: cid, x: x + span, w: caseW,
                         h: caseH, depth: depth + 1, cy: cy - block / 2 + caseH / 2 + i * rowH });
      links.push({ from: "node:" + id, to: item.key, kind: "tree" });
    });
  };
  let cursor = 0;
  for (const r of model.roots) { place(r, 0, cursor); cursor += rows.get(r); }

  for (const node of model.nodes.values()) {
    for (const p of node.crossParents) links.push({ from: "node:" + p, to: "node:" + node.id, kind: "cross" });
  }
  let width = 0, height = 0;
  for (const item of items.values()) {
    width = Math.max(width, item.x + item.w);
    height = Math.max(height, item.y + item.h);
  }
  return { items, links, width, height };
}

/** 两份代码的逐行差异（最长公共子序列）。a 是带 bug 的，b 是修好的。 */
export function diffLines(aText, bText) {
  const a = aText.split("\n"), b = bText.split("\n");
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const out = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push({ type: "same", text: a[i], a: i + 1, b: j + 1 }); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) { out.push({ type: "del", text: a[i], a: i + 1, b: null }); i++; }
    else { out.push({ type: "add", text: b[j], a: null, b: j + 1 }); j++; }
  }
  while (i < n) { i++; out.push({ type: "del", text: a[i - 1], a: i, b: null }); }
  while (j < m) { j++; out.push({ type: "add", text: b[j - 1], a: null, b: j }); }
  return out;
}

const sameValue = (a, b) =>
  a === b || (a === undefined && b === undefined) || (Number.isNaN(a) && Number.isNaN(b));

/** 最终状态里某个地址的值：state 是接口给的 {map 名: {default, entries}}。 */
export function stateValue(state, mapName, addr) {
  const m = state?.[mapName];
  if (m === undefined || m === null) return undefined;
  if (typeof m !== "object") return m;
  const v = m.entries?.[String(addr)];
  return v === undefined ? m.default : v;
}

function maxKey(entries, from = -Infinity) {
  let best = null;
  for (const k of Object.keys(entries ?? {})) {
    const n = Number(k);
    if (n >= from && (best === null || n > best)) best = n;
  }
  return best;
}

/** 状态里落在 [base, base + size) 的条目属于哪张 map（有 memf 就按 f32 看）。 */
function pickMap(state, base, size) {
  const top = maxKey(state?.memf?.entries, base);
  return top !== null && top < base + size ? "memf" : "mem";
}

function initValues(buffer, size) {
  const init = buffer.init ?? "zeros";
  if (Array.isArray(init)) return init;
  const make = fn => Array.from({ length: size }, (_, i) => fn(i));
  if (init === "iota") return make(i => i);
  if (init === "ones") return make(() => 1);
  return make(() => 0);
}

/** 触发数据 + 各调度下的最终状态 -> 按地址的表格。
 *  runs: { 调度名: 状态 }；reference: 修好的版本在同一触发数据上的状态（可空）。
 *  返回 { rows: [{label, base, size, cells: [{offset, addr, init, values, reference, varies, differs}]}],
 *         names, varies, differs, capped }。 */
export function buildStateRows(trigger, runs, reference, schedules, cap = 256) {
  const names = (schedules ?? Object.keys(runs ?? {})).filter(s => runs?.[s]);
  const first = names.length ? runs[names[0]] : null;
  const empty = { rows: [], names, varies: 0, differs: 0, capped: false };
  if (!first) return empty;
  const hasRef = reference !== undefined && reference !== null;
  const rows = [];
  let varies = 0, differs = 0, left = cap, capped = false;

  const addRow = (label, base, size, read, init) => {
    const cells = [];
    for (let i = 0; i < size; i++) {
      if (left <= 0) { capped = true; break; }
      left--;
      const values = {};
      for (const s of names) values[s] = read(runs[s], i);
      const ref = hasRef ? read(reference, i) : undefined;
      const v = names.some(s => !sameValue(values[s], values[names[0]]));
      const d = hasRef && !sameValue(values[names[0]], ref);
      if (v) varies++;
      if (d) differs++;
      cells.push({ offset: i, addr: base + i, init: init ? init[i] : undefined,
                   values, reference: ref, varies: v, differs: d });
    }
    if (cells.length) rows.push({ label, base, size, cells });
  };

  const buffers = trigger?.buffers;
  if (buffers && Object.keys(buffers).length) {
    for (const [name, buffer] of Object.entries(buffers)) {
      const base = buffer.base ?? 0;
      const top = Math.max(maxKey(first.mem?.entries, base) ?? -Infinity,
                           maxKey(first.memf?.entries, base) ?? -Infinity);
      const size = buffer.size ?? (Array.isArray(buffer.init) ? buffer.init.length
        : (top >= base ? top - base + 1 : 0));
      const maps = new Map();
      const mapOf = st => {
        if (!maps.has(st)) maps.set(st, pickMap(st, base, size));
        return maps.get(st);
      };
      addRow(name, base, size, (st, i) => stateValue(st, mapOf(st), base + i),
             initValues(buffer, size));
    }
    return { rows, names, varies, differs, capped };
  }
  // 没有缓冲区：Python 前端，状态就是入口函数的环境
  for (const [name, value] of Object.entries(first)) {
    if (value && typeof value === "object") {
      const len = first[`${name}__len`] ?? (maxKey(value.entries) + 1);
      addRow(name, 0, len, (st, i) => stateValue(st, name, i), null);
    } else {
      addRow(name, 0, 1, st => st?.[name], null);
    }
  }
  return { rows, names, varies, differs, capped };
}

// ---- Python 源码高亮（只是显示）----

export function esc(text) {
  return String(text).replace(/[&<>"]/g, ch =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
}

const PY_KEYWORDS = new Set(["def", "return", "for", "in", "if", "elif", "else", "while", "import",
  "from", "and", "or", "not", "True", "False", "None", "pass", "assert", "lambda", "class",
  "with", "as", "break", "continue", "is"]);
const PY_TOKEN = /(#.*$)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(@[A-Za-z_][\w.]*)|\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b|\b([A-Za-z_]\w*)\b/g;
const span = (cls, text) => `<span class="tok-${cls}">${esc(text)}</span>`;

/** 逐行高亮，返回每行的 HTML。 */
export function highlightPython(lines) {
  let inDoc = false;
  return lines.map(line => {
    let out = "", pos = 0;
    while (pos < line.length) {
      if (inDoc || line.startsWith('"""', pos)) {
        // 三引号文档字符串：可能跨行，用 inDoc 记着
        const end = line.indexOf('"""', inDoc ? pos : pos + 3);
        if (end === -1) { out += span("str", line.slice(pos)); inDoc = true; break; }
        out += span("str", line.slice(pos, end + 3));
        pos = end + 3;
        inDoc = false;
        continue;
      }
      PY_TOKEN.lastIndex = pos;
      const m = PY_TOKEN.exec(line);
      if (!m) { out += esc(line.slice(pos)); break; }
      out += esc(line.slice(pos, m.index));
      if (m[1]) out += span("com", m[1]);
      else if (m[2]) out += span("str", m[2]);
      else if (m[3]) out += span("dec", m[3]);
      else if (m[4]) out += span("num", m[4]);
      else out += PY_KEYWORDS.has(m[5]) ? span("kw", m[5]) : esc(m[5]);
      pos = m.index + m[0].length;
    }
    return out;
  });
}
