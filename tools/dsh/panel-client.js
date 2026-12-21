/* BoogieFV 观测面板的浏览器端插件：注册成 dsh 右侧栏里的一个标签页。
 *
 * 这是 dsh 的 client 模块格式（window.__ModuleLoader__.load），不需要打包器，只依赖 react。
 * 数据来自同源的 /boogiefv/api（boogiefv-tool.ts 在 dsh 的 web 服务上注册的路由），
 * 所以面板和 dsh 界面用的是同一个登录 Cookie。
 */
window.__ModuleLoader__.load({
  id: 'boogiefv-dsh-panel',
  factory: (require) => {
    var module = { exports: {} }
    var exports = module.exports
    const React = require('react')
    const h = React.createElement

    const ID = 'boogiefv-dsh-panel'
    const NAMES = { draft: '草稿', locked: '已锁定', verified: '已验证', delivered: '已交付', stopped: '已停下' }
    const LOCK = { none: '规约锁：不在', match: '规约锁：在，与当前规约一致', mismatch: '规约锁：在，但与当前规约不一致', unknown: '规约锁：在，但核对不了', untrusted: '规约锁：锁文件没有本会话的签名' }
    const STYLE_ID = 'boogiefv-panel-style'
    const CSS = `
/* 标签页正文是 flex 列、overflow:hidden，面板自己滚动 */
.bfv-panel { flex: 1 1 auto; min-height: 0; overflow-y: auto; padding: 12px 14px 24px; font-size: 13px; line-height: 1.55; display: grid; gap: 10px; align-content: start; }
.bfv-legend { font-size: 12px; opacity: .75; }
.bfv-panel-head { display: grid; gap: 6px; }
.bfv-roots { font-size: 11.5px; opacity: .65; word-break: break-all; font-family: ui-monospace, Menlo, Consolas, monospace; }
.bfv-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.bfv-chip { border: 1px solid var(--dsw-alias-border-l2, rgba(128,128,128,.35)); background: transparent; color: inherit; border-radius: 999px; padding: 1px 9px; font: inherit; font-size: 12px; cursor: pointer; }
.bfv-chip.bfv-on { border-color: var(--dsw-alias-label-primary, currentColor); font-weight: 600; }
.bfv-when { font-size: 11.5px; opacity: .65; }
.bfv-card { border: 1px solid var(--dsw-alias-border-l2, rgba(128,128,128,.35)); border-radius: 10px; padding: 10px 12px; }
.bfv-head { display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: baseline; }
.bfv-name { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; font-weight: 600; word-break: break-all; }
.bfv-badge { font-size: 11.5px; padding: 0 7px; border-radius: 999px; color: #fff; white-space: nowrap; }
.bfv-draft { background: #6b7280; } .bfv-locked { background: #2563eb; } .bfv-verified { background: #0d9488; }
.bfv-delivered { background: #16a34a; } .bfv-stopped { background: #dc2626; }
.bfv-meta { font-size: 11.5px; opacity: .65; }
.bfv-reason { margin: 6px 0 0; font-size: 12.5px; color: var(--dsw-alias-label-danger, #dc2626); }
.bfv-warn { margin-top: 8px; padding: 6px 10px; border-radius: 8px; font-size: 12.5px; border: 1px solid var(--dsw-alias-label-danger, #dc2626); color: var(--dsw-alias-label-danger, #dc2626); }
.bfv-warn ul { margin: 4px 0 0; padding-left: 18px; }
.bfv-table { border-collapse: collapse; width: 100%; margin-top: 8px; }
.bfv-table td { vertical-align: top; padding: 4px 8px 4px 0; border-top: 1px solid var(--dsw-alias-border-l2, rgba(128,128,128,.25)); }
.bfv-line { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; white-space: pre-wrap; word-break: break-word; width: 58%; }
.bfv-meaning { font-size: 12px; opacity: .75; }
.bfv-history { margin: 8px 0 0; padding-left: 18px; font-size: 11.5px; opacity: .65; }
.bfv-empty { opacity: .65; padding: 20px 0; text-align: center; }
`

    function ensureStyle() {
      if (document.getElementById(STYLE_ID)) return
      const style = document.createElement('style')
      style.id = STYLE_ID
      style.textContent = CSS
      document.head.appendChild(style)
    }

    function Card({ file }) {
      const spec = file.spec.length
        ? h('table', { className: 'bfv-table' },
          h('tbody', null, file.spec.map((row, index) => h('tr', { key: index },
            h('td', { className: 'bfv-line' }, row.line),
            h('td', { className: 'bfv-meaning' }, row.meaning)))))
        : h('div', { className: 'bfv-meta' }, '这个文件的规约不在 triton-fv docstring 里，面板只列状态')
      const warnings = file.warnings && file.warnings.length
        ? h('div', { className: 'bfv-warn' },
          h('strong', null, '规约空洞 ' + file.warnings.length + ' 处：这个文件的 PASS / FAIL 没有意义'),
          h('ul', null, file.warnings.map((warning, index) =>
            h('li', { key: index }, warning.description + (warning.line ? '（第 ' + warning.line + ' 行）' : '')))))
        : null
      const history = file.history.length
        ? h('ul', { className: 'bfv-history' }, file.history.map((item, index) =>
          h('li', { key: index }, item.at.slice(11, 19) + ' ' + item.state + ' ' + item.why)))
        : null
      return h('section', { className: 'bfv-card' },
        h('div', { className: 'bfv-head' },
          h('span', { className: 'bfv-name' }, file.rel),
          h('span', { className: 'bfv-badge bfv-' + file.state }, NAMES[file.state] || file.state),
          h('span', { className: 'bfv-meta' },
            (LOCK[file.lock] || '') + (file.lockNote ? '（' + file.lockNote + '）' : '') +
            ' · 规约 ' + file.spec.length + ' 行 · 锁定后连续失败 ' + file.failures + ' 次')),
        file.reason ? h('p', { className: 'bfv-reason' }, file.reason) : null,
        spec,
        warnings,
        history)
    }

    function Panel() {
      const [data, setData] = React.useState(null)
      const [error, setError] = React.useState('')
      const [filter, setFilter] = React.useState('all')
      React.useEffect(() => {
        let alive = true
        const load = async () => {
          try {
            const response = await fetch('/boogiefv/api', { cache: 'no-store', credentials: 'same-origin' })
            if (!response.ok) throw new Error('HTTP ' + response.status)
            const json = await response.json()
            if (alive) { setData(json); setError('') }
          } catch (failure) {
            if (alive) setError(String((failure && failure.message) || failure))
          }
        }
        load()
        const timer = setInterval(load, 3000)
        return () => { alive = false; clearInterval(timer) }
      }, [])
      if (!data) {
        return h('div', { className: 'bfv-panel' },
          h('div', { className: 'bfv-empty' }, error ? '拉取失败：' + error : '加载中…'))
      }
      const counts = { all: data.files.length }
      for (const file of data.files) counts[file.state] = (counts[file.state] || 0) + 1
      const files = data.files.filter((file) => filter === 'all' || file.state === filter)
      return h('div', { className: 'bfv-panel' },
        h('div', { className: 'bfv-panel-head' },
          h('div', { className: 'bfv-legend' }, '每个文件一张卡片：状态 · 规约锁 · 规约行和自然语言说明 · 规约空洞 · 最近的状态变化'),
          h('div', { className: 'bfv-roots' }, data.roots.join(' · ')),
          h('div', { className: 'bfv-chips' }, ['all'].concat(Object.keys(NAMES)).filter((key) => key === 'all' || counts[key]).map((key) =>
            h('button', {
              key,
              className: 'bfv-chip' + (filter === key ? ' bfv-on' : ''),
              onClick: () => setFilter(key),
            }, (key === 'all' ? '全部' : NAMES[key]) + ' ' + (counts[key] || 0)))),
          h('div', { className: 'bfv-when' },
            (error ? '拉取失败：' + error + ' · ' : '') + '更新于 ' + new Date(data.generatedAt).toLocaleTimeString())),
        files.length
          ? files.map((file) => h(Card, { key: file.path, file }))
          : h('div', { className: 'bfv-empty' }, '这个工作区里还没有带规约的文件'))
    }

    function apply(ctx) {
      ensureStyle()
      ctx.effect(() => ctx.sidebarRightTabs.register({
        id: ID,
        kind: 'boogiefv',
        title: () => 'BoogieFV 闸门',
        guide: [{ id: 'boogiefv', order: 20, title: () => 'BoogieFV 闸门', description: () => '规约、状态与说明' }],
      }), 'boogiefv: 右侧栏标签')
      ctx.slots.inject('sidebar.right.pane.tab', () => ctx.slots.register({ name: 'sidebar.right.pane.tab', key: ID }, Panel))
    }

    exports.name = 'boogiefv-panel'
    exports.inject = ['sidebarRightTabs', 'slots']
    exports.apply = apply
    return module.exports
  },
})
