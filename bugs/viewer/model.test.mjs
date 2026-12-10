// 前端数据建模的测试：node --test bugs/viewer/model.test.mjs
// 用仓库里真实的 taxonomy.json 和 case.json，不另造数据。
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  buildModel, subtreeCases, summarize, layout, diffLines, buildStateRows,
  highlightPython, esc, toneOf, labelOf,
} from "./model.js";

const BUGS = new URL("..", import.meta.url);
const taxonomy = JSON.parse(readFileSync(new URL("taxonomy.json", BUGS), "utf8"));
const cases = {};
for (const id of new Set(taxonomy.nodes.flatMap(n => n.cases ?? []))) {
  cases[id] = JSON.parse(readFileSync(new URL(`cases/${id}/case.json`, BUGS), "utf8"));
}
const model = buildModel({ nodes: taxonomy.nodes, cases });

test("建模：没有悬空的父节点或样例，根只有一个", () => {
  assert.deepEqual(model.problems, []);
  assert.equal(model.roots.length, 1);
  assert.equal(model.categories.length, model.nodes.get(model.roots[0]).children.length);
});

test("建模：每个节点和样例都能从根走到", () => {
  const all = subtreeCases(model, model.roots[0]);
  assert.equal(new Set(all).size, model.cases.size);
  const reached = new Set();
  const walk = id => { reached.add(id); model.nodes.get(id).children.forEach(walk); };
  walk(model.roots[0]);
  assert.equal(reached.size, model.nodes.size);
});

test("建模：一个样例可以挂在多个叶子上", () => {
  const shared = [...model.caseNodes.values()].filter(ids => ids.length > 1);
  assert.ok(shared.length >= 1);
  for (const ids of shared) {
    for (const id of ids) assert.equal(model.nodes.get(id).children.length, 0);
  }
});

test("建模：多个父节点的节点只挂在第一个父节点下，其余画虚线", () => {
  const dag = buildModel({
    nodes: [
      { id: "root", title: "r" },
      { id: "a", title: "a", parents: ["root"] },
      { id: "b", title: "b", parents: ["root"] },
      { id: "x", title: "x", parents: ["b", "a"], cases: ["c1"] },
    ],
    cases: { c1: { title: "c" } },
  });
  assert.deepEqual(dag.nodes.get("x").crossParents, ["a"]);
  assert.deepEqual(dag.nodes.get("b").children, ["x"]);   // 第一个父节点
  assert.deepEqual(dag.nodes.get("a").children, []);
  const L = layout(dag);
  assert.equal(L.links.filter(l => l.kind === "cross").length, 1);
  assert.equal(L.items.size, 5);
});

test("布局：每个节点和样例各出现一次，互不重叠，都在画布内", () => {
  const L = layout(model);
  const items = [...L.items.values()];
  assert.equal(items.filter(i => i.kind === "node").length, model.nodes.size);
  assert.equal(items.filter(i => i.kind === "case").length, model.cases.size);
  // 一个样例可以挂在多个叶子上：每个叶子各有一条连到它的线
  const refs = [...model.nodes.values()].reduce((n, node) =>
    n + (node.children.length ? 0 : node.caseIds.length), 0);
  assert.equal(L.links.filter(l => l.kind === "tree").length,
               model.nodes.size - model.roots.length + refs);
  for (const l of L.links) {
    assert.ok(L.items.has(l.from) && L.items.has(l.to), `${l.from} -> ${l.to} 指向不存在的框`);
  }
  for (const a of items) {
    assert.ok(a.x >= 0 && a.y >= 0 && a.x + a.w <= L.width + 1e-9 && a.y + a.h <= L.height + 1e-9);
    for (const b of items) {
      if (a === b) continue;
      const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
      assert.ok(!overlap, `${a.key} 与 ${b.key} 重叠`);
    }
  }
});

test("布局：子节点在父节点右边", () => {
  const L = layout(model);
  for (const l of L.links) {
    assert.ok(L.items.get(l.to).x > L.items.get(l.from).x);
  }
});

test("差异：相同文本没有增删；改一行给出删除和新增", () => {
  assert.ok(diffLines("a\nb", "a\nb").every(d => d.type === "same"));
  const d = diffLines("x = a + b\ny = 1", "x = a - b\ny = 1");
  assert.deepEqual(d.map(r => r.type), ["del", "add", "same"]);
  assert.deepEqual(d.map(r => r.text), ["x = a + b", "x = a - b", "y = 1"]);
  assert.deepEqual(d.map(r => [r.a, r.b]), [[1, null], [null, 1], [2, 2]]);
});

test("状态对比：随调度而变的地址、与修好的版本不同的地址", () => {
  const trigger = { buffers: { out: { base: 0, size: 4, init: "zeros" } } };
  const runs = {
    sequential: { mem: { default: 0, entries: { 0: 3, 1: 3, 2: 4 } } },
    reverse: { mem: { default: 0, entries: { 0: 2, 1: 3, 2: 4 } } },
  };
  const reference = { mem: { default: 0, entries: { 0: 3, 1: 3, 2: 4, 3: 1 } } };
  const t = buildStateRows(trigger, runs, reference, ["sequential", "reverse"]);
  assert.equal(t.names.length, 2);
  const cells = t.rows[0].cells;
  assert.deepEqual(cells.map(c => c.varies), [true, false, false, false]);
  assert.deepEqual(cells.map(c => c.differs), [false, false, false, true]);
  assert.equal(t.varies, 1);
  assert.equal(t.differs, 1);
  assert.deepEqual(cells[0].values, { sequential: 3, reverse: 2 });
  assert.equal(cells[3].init, 0);
  assert.equal(cells[3].reference, 1);
});

test("状态对比：f32 缓冲区按 memf 读；地址太多时截断", () => {
  const trigger = { buffers: { f: { base: 10, size: 3, init: [1.5, "nan", 3] } } };
  const runs = { sequential: { memf: { default: 0, entries: { 10: 1.5, 11: "nan", 12: 3 } } } };
  const t = buildStateRows(trigger, runs, null, ["sequential"]);
  assert.deepEqual(t.rows[0].cells.map(c => c.values.sequential), [1.5, "nan", 3]);
  const big = { buffers: { out: { base: 0, size: 1000 } } };
  const wide = buildStateRows(big, { sequential: { mem: { default: 0, entries: {} } } }, null,
                              ["sequential"], 64);
  assert.equal(wide.capped, true);
  assert.equal(wide.rows[0].cells.length, 64);
});

test("状态对比：没有缓冲区时按入口函数的环境列出来", () => {
  const runs = { sequential: { a: { default: 0, entries: { 0: 3, 1: 5 } }, a__len: 2, result: 1 } };
  const t = buildStateRows({}, runs, null, ["sequential"]);
  assert.deepEqual(t.rows.map(r => r.label), ["a", "a__len", "result"]);
  assert.deepEqual(t.rows[0].cells.map(c => c.values.sequential), [3, 5]);
  assert.equal(t.rows[2].cells[0].values.sequential, 1);
});

test("高亮：HTML 被转义，跨行的文档字符串整体着色", () => {
  const html = highlightPython(['x = "<b>"  # <script>', '"""doc', "still doc", '"""', "def f():"]);
  assert.ok(html[0].includes("&lt;b&gt;") && !html[0].includes("<b>"));
  assert.ok(html[0].includes('<span class="tok-com"># &lt;script&gt;</span>'));
  assert.ok(html[1].includes('class="tok-str"') && html[2].includes('class="tok-str"'));
  assert.ok(html[3].startsWith('<span class="tok-str">&quot;&quot;&quot;</span>'));
  assert.ok(html[4].includes('<span class="tok-kw">def</span>'));
  assert.equal(esc('a & "b" <c>'), "a &amp; &quot;b&quot; &lt;c&gt;");
});

test("结论文字与色调：查接口给的表，没有接口时用原始代码", () => {
  const meta = {
    primary: "buggy",
    static: { pass: "通过", reject: "拒收" },
    buggy_static: { pass: "漏检", reject: "检出" },
    replay: { race: "结果依赖调度" },
    tones: { buggy: { static: { pass: "bad", reject: "good" }, replay: { race: "bad" } },
             default: { static: { pass: "good", reject: "bad" }, replay: { race: "bad" } } },
  };
  assert.equal(labelOf(meta, "buggy", "static", "pass"), "漏检");
  assert.equal(labelOf(meta, "fixed", "static", "pass"), "通过");
  assert.equal(labelOf(meta, "buggy", "replay", "race"), "结果依赖调度");
  assert.equal(toneOf(meta, "buggy", "static", "pass"), "bad");
  assert.equal(toneOf(meta, "buggy", "static", "reject"), "good");
  assert.equal(toneOf(meta, "fixed", "static", "pass"), "good");
  assert.equal(labelOf(null, "buggy", "static", "pass"), "pass");
  assert.equal(toneOf(null, "buggy", "static", "pass"), "dim");
  assert.equal(toneOf(meta, "buggy", "static", undefined), "dim");
});

test("汇总：按带 bug 代码的静态结论计数，未验证的不计", () => {
  const [first, second] = [...model.cases.keys()];
  const results = new Map([[first, { buggy: { static: "reject", ok: true } }],
                           [second, { buggy: { static: "pass", ok: false } }]]);
  const s = summarize(model, results, "buggy");
  assert.equal(s.total, model.cases.size);
  assert.equal(s.checked, 2);
  assert.equal(s.mismatch, 1);
  assert.deepEqual(s.byStatic, { reject: 1, pass: 1 });
});
