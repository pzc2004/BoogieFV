/** 插件的端到端测试：工具、命令、钩子都接上，真的跑 BoogieFV（不经过模型）。
 *
 * 需要先装好 dsh 并把 tools/dsh/node_modules 链到它的 node_modules；只测状态机的
 * gate.test.ts 不需要。
 */
import assert from 'node:assert/strict'
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { test } from 'node:test'
import { apply } from './boogiefv-tool.ts'
import { loadState } from './gate.ts'

const projectDir = resolve(import.meta.dirname, '../..')
const GOOD = join(projectDir, 'examples/triton/vector_add.py')
const BUG = join(projectDir, 'examples/triton/vector_add_bug.py')

/** 一个够用的假 ctx：把插件注册的工具、命令、钩子收下来，之后直接调用。 */
function harness(maxFailures = 3, python = '.venv/bin/python') {
  const tools = new Map<string, any>()
  const commands = new Map<string, any>()
  const sections: any[] = []
  const hooks = new Map<string, Function>()
  const routes = new Map<string, any>()
  const followups: any[] = []
  const ctx: any = {
    tools: { register: (tool: any) => { tools.set(tool.name, tool) } },
    commands: { register: (command: any) => { commands.set(command.name, command) } },
    systemPrompt: { section: (section: any) => { sections.push(section) } },
    on: (event: string, handler: Function) => { hooks.set(event, handler) },
    effect: (fn: Function) => { fn(); return () => {} },
    inject: (deps: string[], callback: (scoped: any) => void) => { if (deps.every((dep) => ctx[dep])) callback(ctx) },
    agents: { get: () => ({ followup: (message: any) => { followups.push(message) } }) },
    webServer: { register: (route: any) => { routes.set(route.path, route); return () => {} }, getOrigin: () => 'http://127.0.0.1:3080' },
  }
  const config = { projectDir, python, timeoutMs: 60000, maxFailures, roots: [] }
  apply(ctx as any, config)
  const signal = () => new AbortController().signal
  return {
    tools,
    commands,
    sections,
    followups,
    config,
    /** 走一遍面板的 HTTP 路由，返回 { status, headers, body }。 */
    get: async (path: string, method = 'GET') => {
      const response: any = { status: 0, headers: {}, body: '' }
      await routes.get(path).handler({ method }, {
        writeHead: (status: number, headers: Record<string, string>) => { response.status = status; response.headers = headers },
        end: (body: string) => { response.body = body },
      })
      return response
    },
    call: async (name: string, args: Record<string, unknown>) => {
      const value = await tools.get(name).execute(args, { signal: signal() })
      assert.deepEqual(JSON.parse(JSON.stringify(value)), value, `${name} 的返回值必须能无损 JSON 序列化`)
      return value
    },
    run: (name: string, rawInput: string) => commands.get(name).handler({ rawInput, signal: signal() }),
    /** 走一遍 tools/pre-execute，返回模型这次工具调用是被拒绝还是放行。 */
    hook: (name: string, args: unknown) =>
      hooks.get('tools/pre-execute')!({ name, arguments: args }, async () => ({ kind: 'allow' })),
  }
}

function scratch(source: string) {
  const file = join(mkdtempSync(join(tmpdir(), 'bfv-plugin-')), 'k.py')
  cpSync(source, file)
  return file
}

/** 前条件自相矛盾的规约：任何输入都不满足它，验证结论是空的。 */
const VACUOUS = `import triton
import triton.language as tl


@triton.jit
def vacuous(out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: out_ptr = n
    assumes: n >= 0
    assumes: n < 0
    ensures: read(out_ptr, offs) == 0
    """
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, 0)
`

function scratchText(text: string) {
  const file = join(mkdtempSync(join(tmpdir(), 'bfv-plugin-')), 'k.py')
  writeFileSync(file, text)
  return file
}

test('没锁定：verify 不做验证，只返回规约行；deliver 被拒', async () => {
  const h = harness()
  const file = scratch(GOOD)
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'UNLOCKED')
  assert.equal(verified.state, 'draft')
  assert.ok(verified.spec.some((line: string) => line.startsWith('ensures:')))
  assert.ok(verified.spec_meaning.some((line: string) => line.startsWith('结束时保证：')))
  assert.equal(existsSync(`${file}.bfv-state.json`), false)
  const delivered = await h.call('boogiefv_deliver', { path: file })
  assert.equal(delivered.status, 'NOT_DELIVERABLE')
})

test('frontend 缺省按源码判断；Triton 内核不能按 python 验证', async () => {
  const h = harness()
  const file = scratch(GOOD)
  await h.run('boogiefv-lock', file)
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'PASS')
  await assert.rejects(() => h.call('boogiefv_verify', { path: file, frontend: 'python' }), /triton/)
  await assert.rejects(() => h.call('boogiefv_verify', { path: file, frontend: 'rust' }))
})

test('人锁定 → 验证通过 → 交付', async () => {
  const h = harness()
  const file = scratch(GOOD)
  const locked = await h.run('boogiefv-lock', `${file} triton`)
  assert.equal(locked.kind, 'success')
  assert.match(locked.text, /ensures:/)
  assert.equal(loadState(file).state, 'locked')
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'PASS')
  assert.equal(verified.state, 'verified')
  const delivered = await h.call('boogiefv_deliver', { path: file })
  assert.equal(delivered.status, 'DELIVERED')
  assert.equal(delivered.state, 'delivered')
})

test('验证不过就不能交付；连续失败到上限自动停下来，之后只回 STOPPED', async () => {
  const h = harness()
  const file = scratch(BUG)
  await h.run('boogiefv-lock', file)
  const first = await h.call('boogiefv_verify', { path: file })
  assert.equal(first.status, 'FAIL')
  assert.equal(first.state, 'locked')
  assert.equal(first.failures, 1)
  assert.ok(first.result.results.some((item: any) => item.status === 'invalid' && item.line))
  const delivered = await h.call('boogiefv_deliver', { path: file })
  assert.equal(delivered.status, 'NOT_DELIVERABLE')
  assert.equal(delivered.state, 'locked')
  assert.equal(delivered.failures, 2)
  const third = await h.call('boogiefv_verify', { path: file })
  assert.equal(third.state, 'stopped')
  assert.match(third.stateReason, /连续失败 3 次/)
  const after = await h.call('boogiefv_verify', { path: file })
  assert.equal(after.status, 'STOPPED')
  assert.equal(after.failures, 3)
  await h.run('boogiefv-lock', file)
  assert.equal(loadState(file).state, 'locked')
  assert.equal(loadState(file).failures, 0)
})

test('锁定后改规约行：SPEC_CHANGED，退回 draft', async () => {
  const h = harness()
  const file = scratch(GOOD)
  await h.run('boogiefv-lock', file)
  writeFileSync(file, readFileSync(file, 'utf8').replace('assumes: n_elements >= 0', 'assumes: n_elements > 0'))
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'SPEC_CHANGED')
  assert.equal(verified.state, 'draft')
  const status = await h.run('boogiefv-status', file)
  assert.match(status.text, /状态：draft/)
})

test('boogiefv_stop 要有原因；停下来之后交付被拒；人解锁回到 draft', async () => {
  const h = harness()
  const file = scratch(GOOD)
  await h.run('boogiefv-lock', file)
  await assert.rejects(() => h.call('boogiefv_stop', { path: file }))
  const stopped = await h.call('boogiefv_stop', { path: file, reason: 'ensures 与实现矛盾' })
  assert.equal(stopped.status, 'STOPPED')
  assert.equal(stopped.state, 'stopped')
  assert.equal(stopped.reason, 'ensures 与实现矛盾')
  const delivered = await h.call('boogiefv_deliver', { path: file })
  assert.equal(delivered.status, 'NOT_DELIVERABLE')
  const unlocked = await h.run('boogiefv-unlock', file)
  assert.equal(unlocked.kind, 'success')
  assert.equal(existsSync(`${file}.lock.json`), false)
  assert.equal(loadState(file).state, 'draft')
  assert.equal((await harness().run('boogiefv-lock', '')).kind, 'error')
})

test('命令不带路径：作用在模型刚提到的文件上；模型也能调 boogiefv_status 把状态和规约列给人看', async () => {
  const h = harness()
  const file = scratch(GOOD)
  await h.call('boogiefv_verify', { path: file })
  const locked = await h.run('boogiefv-lock', '')
  assert.equal(locked.kind, 'success')
  assert.ok(locked.text.includes(file))
  assert.equal(loadState(file).state, 'locked')
  // 锁定后自动叫醒模型接着干
  assert.equal(h.followups.length, 1)
  assert.equal(h.followups[0].source.kind, 'user')
  assert.equal(h.followups[0].content[0].type, 'text')
  assert.ok(h.followups[0].content[0].text.includes(file))
  const status = await h.run('boogiefv-status', '')
  assert.match(status.text, /状态：locked/)
  const shown = await h.call('boogiefv_status', { path: file })
  assert.equal(shown.status, 'STATUS')
  assert.match(shown.text, /规约锁：在，与当前规约一致/)
  assert.match(shown.text, /说明：编译期常量 BLOCK_SIZE = 128/)
  const before = loadState(file)
  await h.call('boogiefv_status', { path: file })
  assert.deepEqual(loadState(file), before)
  assert.equal((await harness().run('boogiefv-status', '')).kind, 'error')
  // 锁定失败时不通知模型
  const failed = harness()
  assert.equal((await failed.run('boogiefv-lock', join(scratch(GOOD), 'nope.py'))).kind, 'error')
  assert.equal(failed.followups.length, 0)
})

test('/boogiefv-status 显示状态、规约锁是否与当前规约一致、规约行和说明', async () => {
  const h = harness()
  const file = scratch(GOOD)
  let status = await h.run('boogiefv-status', file)
  assert.match(status.text, /状态：draft/)
  assert.match(status.text, /规约锁：不在/)
  assert.match(status.text, /ensures: /)
  assert.match(status.text, /说明：结束时保证：/)
  await h.run('boogiefv-lock', file)
  status = await h.run('boogiefv-status', file)
  assert.match(status.text, /规约锁：在，与当前规约一致/)
  writeFileSync(file, readFileSync(file, 'utf8').replace('assumes: n_elements >= 0', 'assumes: n_elements > 0'))
  status = await h.run('boogiefv-status', file)
  assert.match(status.text, /与当前规约不一致/)
  assert.match(status.text, /assumes: n_elements > 0/)
  assert.equal((await h.run('boogiefv-status', join(file, 'nope.py'))).kind, 'error')
})

test('验证器启动不了：返回 ERROR，不算验证失败，状态不变', async () => {
  const file = scratch(GOOD)
  const h = harness()
  await h.run('boogiefv-lock', file)
  h.config.python = 'no/such/python'      // 锁定之后解释器才坏掉
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'ERROR')
  assert.equal(verified.result.kind, 'internal')
  assert.match(verified.result.error, /ENOENT/)
  assert.equal(verified.state, 'locked')
  assert.equal(verified.failures, 0)
  assert.equal(loadState(file).history.length, 1)
  assert.equal((await h.call('boogiefv_deliver', { path: file })).status, 'NOT_DELIVERABLE')
  assert.equal(loadState(file).state, 'locked')
})

test('锁文件与状态文件：模型改写、伪造、删掉都不影响闸门', async () => {
  const h = harness()
  const file = scratch(BUG)
  await h.run('boogiefv-lock', file)
  const lock = JSON.parse(readFileSync(`${file}.lock.json`, 'utf8'))
  assert.match(lock.mac, /^[0-9a-f]{64}$/)
  const failed = await h.call('boogiefv_verify', { path: file })
  assert.equal(failed.failures, 1)
  // 模型把状态文件改成"没失败过"、把锁文件删掉：内存里的记录不变
  writeFileSync(`${file}.bfv-state.json`, JSON.stringify({ state: 'locked', reason: '', failures: 0, history: [] }))
  rmSync(`${file}.lock.json`)
  const again = await h.call('boogiefv_verify', { path: file })
  assert.equal(again.status, 'FAIL')
  assert.equal(again.failures, 2)
  // 人解锁之后，模型自己写一份锁（没有本会话的签名）：不认
  await h.run('boogiefv-unlock', file)
  writeFileSync(`${file}.lock.json`, JSON.stringify({ source: 'k.py', spec_version: lock.spec_version, note: '' }))
  const forged = await h.call('boogiefv_verify', { path: file })
  assert.equal(forged.status, 'UNLOCKED')
  assert.equal((await h.call('boogiefv_deliver', { path: file })).status, 'NOT_DELIVERABLE')
  const status = await h.run('boogiefv-status', file)
  assert.match(status.text, /没有本会话的签名/)
  // 别的会话（进程重启之后）留下的锁：要人重新确认
  const other = scratch(GOOD)
  await harness().run('boogiefv-lock', other)
  const restarted = harness()
  assert.equal((await restarted.call('boogiefv_verify', { path: other })).status, 'UNLOCKED')
  const panel = JSON.parse((await restarted.get('/boogiefv/api')).body).files.find((f: any) => f.path === other)
  assert.equal(panel.lock, 'untrusted')
})

test('规约空洞：/boogiefv-lock 拒绝锁定，--force 才锁；状态和面板都显示空洞警告', async () => {
  const h = harness()
  const file = scratchText(VACUOUS)
  const refused = await h.run('boogiefv-lock', file)
  assert.equal(refused.kind, 'error')
  assert.match(refused.text, /规约有空洞/)
  assert.match(refused.text, /自相矛盾/)
  assert.equal(existsSync(`${file}.lock.json`), false)
  assert.equal(h.followups.length, 0)
  assert.equal((await h.call('boogiefv_verify', { path: file })).status, 'UNLOCKED')
  const forced = await h.run('boogiefv-lock', `${file} --force`)
  assert.equal(forced.kind, 'success')
  assert.match(forced.text, /--force/)
  const verified = await h.call('boogiefv_verify', { path: file })
  assert.equal(verified.status, 'PASS')
  assert.ok(verified.result.warnings.length > 0)
  assert.match((await h.run('boogiefv-status', file)).text, /规约空洞/)
  const shown = JSON.parse((await h.get('/boogiefv/api')).body).files.find((f: any) => f.path === file)
  assert.ok(shown.warnings.length > 0)
  // 没有空洞的规约照常锁定
  const good = scratch(GOOD)
  assert.equal((await h.run('boogiefv-lock', good)).kind, 'success')
})

test('钩子：模型不能自己锁定、解锁或改状态文件，别的照常', async () => {
  const h = harness()
  for (const [name, args] of [
    ['bash', { command: 'python -m boogiefv lock --triton k.py' }],
    ['bash', { command: 'rm -f k.py.lock.json && python -m boogiefv unlock k.py' }],
    ['write', { path: 'k.py.bfv-state.json', content: '{"state":"delivered"}' }],
    ['edit', { path: 'k.py.lock.json', oldString: 'a', newString: 'b' }],
  ]) {
    assert.equal((await h.hook(name, args)).kind, 'deny', `${name} ${JSON.stringify(args)}`)
  }
  for (const [name, args] of [
    ['bash', { command: 'ls -la' }],
    ['write', { path: 'k.py', content: 'x' }],
    ['boogiefv_verify', { path: 'k.py' }],
  ]) {
    assert.equal((await h.hook(name, args)).kind, 'allow', `${name} ${JSON.stringify(args)}`)
  }
})

test('观测面板：JSON 接口和 /boogiefv-panel 命令', async () => {
  const h = harness()
  const lockedFile = scratch(GOOD)
  const draftFile = scratch(BUG)
  await h.run('boogiefv-lock', lockedFile)
  await h.call('boogiefv_verify', { path: draftFile })
  assert.equal((await h.get('/boogiefv/api', 'POST')).status, 405)
  const api = await h.get('/boogiefv/api')
  assert.equal(api.status, 200)
  const data = JSON.parse(api.body)
  assert.equal(data.root, process.cwd())
  const locked = data.files.find((file: any) => file.path === lockedFile)
  const draft = data.files.find((file: any) => file.path === draftFile)
  assert.equal(locked.state, 'locked')
  assert.equal(locked.lock, 'match')
  assert.ok(locked.spec.some((row: any) => row.line.startsWith('ensures:') && row.meaning.startsWith('结束时保证：')))
  assert.equal(draft.state, 'draft')
  assert.equal(draft.lock, 'none')
  assert.ok(data.files.some((file: any) => file.rel === 'examples/triton/vector_add.py'))
  writeFileSync(lockedFile, readFileSync(lockedFile, 'utf8').replace('assumes: n_elements >= 0', 'assumes: n_elements > 0'))
  const changed = JSON.parse((await h.get('/boogiefv/api')).body).files.find((file: any) => file.path === lockedFile)
  assert.equal(changed.lock, 'mismatch')
  const panel = await h.run('boogiefv-panel', '')
  assert.equal(panel.kind, 'success')
  assert.match(panel.text, /右侧栏/)
  assert.match((await h.call('boogiefv_status', { path: lockedFile })).text, /右侧栏/)
})

test('面板的浏览器端：package.json 的 dsh.client 声明和 panel-client.js 对得上', () => {
  const dir = resolve(import.meta.dirname)
  const manifest = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
  const bundle = join(dir, manifest.exports['./client'])
  assert.ok(existsSync(bundle))
  assert.equal(manifest.dsh.client.platform, 'web')
  const source = readFileSync(bundle, 'utf8')
  assert.ok(source.includes(`id: '${manifest.name}'`))
  assert.ok(source.includes('window.__ModuleLoader__.load'))
  assert.ok(source.includes("require('react')"))
  assert.ok(source.includes("'/boogiefv/api'"))
})

test('注册了四个工具、四个命令和一段系统提示', () => {
  const h = harness()
  assert.deepEqual([...h.tools.keys()].sort(), ['boogiefv_deliver', 'boogiefv_status', 'boogiefv_stop', 'boogiefv_verify'])
  assert.deepEqual([...h.commands.keys()].sort(), ['boogiefv-lock', 'boogiefv-panel', 'boogiefv-status', 'boogiefv-unlock'])
  assert.equal(h.sections.length, 1)
  assert.match(h.sections[0].text, /\/boogiefv-lock/)
})
