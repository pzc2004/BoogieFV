/** BoogieFV 作为 DeepSeek Harness 的插件：把验证器接进 agent loop，并强制交付闸门。
 *
 * 闸门的状态机在 gate.ts：规约没锁定（draft）→ 人锁定（locked）→ 验证通过（verified）
 * → 交付（delivered）；停下来等人是另一个状态（stopped）。模型只能通过下面三个工具
 * 推进状态，工具自己核对条件；锁定和解锁是命令，只有人能敲。
 *
 *   工具（模型可调）  boogiefv_verify   验证；没锁不验证，规约与锁不一致就退回 draft
 *                   boogiefv_deliver  交付；自己重验一遍，非 PASS 就拒绝
 *                   boogiefv_stop     停下来等人，必须写原因
 *   命令（人敲）      /boogiefv-lock <文件> [triton|python|boogie]
 *                   /boogiefv-unlock <文件>
 *                   /boogiefv-status <文件>
 *
 * 在 profile 的 cordis.patch.yml 里插入：
 *
 *   - insert:
 *       - id: boogiefv-tool
 *         name: /path/to/BoogieFV/tools/dsh/boogiefv-tool.ts
 *         config:
 *           projectDir: /path/to/BoogieFV
 *
 * tools/dsh/node_modules 要指向 dsh 安装目录的 node_modules（插件从这里 import
 * @deepseek-ai/*），这个链接不入库。
 */
import { spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { copyFileSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-commands'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import type {} from '@deepseek-ai/dsh-system-prompt'
import Schema from '@deepseek-ai/schemastery'
import { ToolArgsError, defineTool } from '@deepseek-ai/dsh-tools'
import { type GateState, explainSpecLine, hasUntrustedLock, loadState, lockedVersion, next, removeLock, saveState, signLock, specLines } from './gate.ts'
import { findSpecFiles } from './panel.ts'

export const name = 'boogiefv-tool'
export const inject = ['tools', 'commands', 'systemPrompt']

export interface Config {
  /** BoogieFV 仓库目录：验证器在这个目录里跑（用它的 .venv）。 */
  projectDir: string
  /** 解释器，相对 projectDir。 */
  python: string
  /** 一次验证的总时限（毫秒）。 */
  timeoutMs: number
  /** 锁定后连续验证没通过多少次就自动停下来。 */
  maxFailures: number
  /** 观测面板额外扫描的目录：除了 dsh 进程的当前目录和本次运行里模型碰过的文件所在目录。 */
  roots: string[]
}

export const Config: Schema<Config> = Schema.object({
  projectDir: Schema.string().default(process.cwd()),
  python: Schema.string().default('.venv/bin/python'),
  timeoutMs: Schema.number().default(120000),
  maxFailures: Schema.number().default(5),
  roots: Schema.array(Schema.string()).default([]),
})

const FRONTENDS = ['triton', 'python', 'boogie']

const SYSTEM_PROMPT = `BoogieFV 交付闸门：处理带 triton-fv docstring 规约的 Triton 内核时遵守。
1. 写新内核或改规约行（requires: / ensures: / assumes: / size: / const: / pointers: / disjoint: / covers: / tiles: / dtype: / overflow: / barrier: / release: / locks: / launch:）等于引入新要求：先把规约写好，停下，把规约行原样给人看，每条附一句自然语言说明（工具给的说明照抄，表达式再用日常语言讲一遍），请人确认理解无误后由人敲 /boogiefv-lock 锁定；请人锁定时，把完整的命令（带绝对路径）放在代码块里给人复制，并说明直接敲 /boogiefv-lock（不带路径）锁的就是刚展示的这个文件。没有锁时 boogiefv_verify 只返回 UNLOCKED，不做验证。
2. 人问起规约或状态时，调 boogiefv_status，把结果原样给人看，不要只报结论。
3. 锁定后只能改内核体和 invariant: / decreases: 行；每次改动后调 boogiefv_verify。改了规约行会得到 SPEC_CHANGED，这时停下请人重新确认。人敲 /boogiefv-lock 之后你会收到一条“规约已由人确认并锁定”的消息，那是继续干活的信号，不用等人再说“继续”。
4. 验证 PASS 后调 boogiefv_deliver 交付；它会自己重验，没通过就拒绝。
5. 规约本身可疑，或者反复验证不过时，调 boogiefv_stop 写明原因，停下来等人修正。不要硬改，也不要绕过闸门：验证只通过 boogiefv_verify / boogiefv_deliver 进行，不要用 bash 自己跑验证器，不要自己运行 boogiefv lock，不要读写 .lock.json 和 .bfv-state.json。
6. 工具返回 ERROR（验证器或环境的问题）时不要自己去修环境、找别的解释器或别的途径，调 boogiefv_stop 写明错误原文，停下来等人。
7. 人想看面板时，告诉他面板在 dsh 的右侧栏里：打开右侧栏，在 Start 页点“BoogieFV 闸门”。`

const VERIFY_DESCRIPTION = [
  '用 BoogieFV 验证一个文件，并推进交付闸门的状态。只读，不会修改被验证的文件。',
  '文件没有锁定规约时不验证，返回 UNLOCKED 和 docstring 里的规约行：这时要把规约行给人看，等人敲 /boogiefv-lock。',
  '锁定后返回验证结果：status（PASS / FAIL / UNKNOWN / ERROR）、每条失败项的种类、源码行号、描述和反例、',
  'unreachable（失败的反例不满足前条件）、warnings（规约空洞）、notes（信任边界）。',
  '规约行被改过（与锁不一致）时返回 SPEC_CHANGED，状态退回 draft。',
  'frontend=triton：Triton 内核；python：普通 Python 函数；boogie：Boogie++ 程序。',
].join('')

const DELIVER_DESCRIPTION = [
  '交付：工具自己重新验证一遍，只有 PASS 才把闸门状态置为 delivered；否则返回 NOT_DELIVERABLE，状态不变。',
  '验证没通过、规约本身可疑或改不动时不要交付，改调 boogiefv_stop。',
].join('')

const STATUS_DESCRIPTION = '查看文件的交付闸门状态和当前规约：状态、失败次数、规约锁是否与当前规约一致、规约行和每条的自然语言说明。只读，不推进状态。人问起规约或状态时调用，并把结果原样给人看。'

const STOPPED_MESSAGE = '这个文件已经停下来等人处理。人修正规约后重新 /boogiefv-lock 才会继续。'

const STOP_DESCRIPTION = '停下来等人：把闸门状态置为 stopped 并记下原因。规约本身有问题（怀疑规约写错）或反复验证不过时调用，reason 里写清为什么。'

/** 调用方式、文件或验证器自身的问题：不是被验证代码的错，不计入失败次数。 */
const isToolProblem = (result: Record<string, any>) =>
  result.status === 'ERROR' && ['usage', 'io', 'internal'].includes(result.kind)

interface Run {
  exitCode: number
  stdout: string
  stderr: string
}

/** 把工具结果压成给模型看的文字：闸门状态、结论、失败项（带行号和反例）、不可达、规约空洞、备注。 */
function summarize(value: Record<string, any>): string {
  if (value.status === 'STATUS') return String(value.text)
  const lines: string[] = []
  const state = value.state ? `闸门状态：${value.state}${value.stateReason ? `（${value.stateReason}）` : ''}` : ''
  if (value.status === 'UNLOCKED') {
    lines.push('BoogieFV：规约没有锁定，没有做验证。', state)
    lines.push('docstring 里的规约行（请原样给人看，每条下面附上说明；等人敲 /boogiefv-lock 锁定后再继续）：')
    const meaning: string[] = value.spec_meaning ?? []
    for (const [index, line] of (value.spec ?? []).entries()) {
      lines.push(`  ${line}`)
      if (meaning[index]) lines.push(`    说明：${meaning[index]}`)
    }
    return lines.join('\n')
  }
  if (value.status === 'SPEC_CHANGED') {
    lines.push('BoogieFV：规约与锁不一致（规约行被改过），已退回 draft。', state, value.message ?? '')
    return lines.join('\n')
  }
  if (value.status === 'NOT_DELIVERABLE') {
    lines.push(`BoogieFV：不能交付——${value.reason}`, state)
  } else if (value.status === 'STOPPED') {
    lines.push(`BoogieFV：已停下来等人。原因：${value.reason}`, state)
    if (value.message) lines.push(value.message)
    return lines.join('\n')
  } else if (value.status === 'DELIVERED') {
    lines.push('BoogieFV：已交付（验证通过）。', state)
    return lines.join('\n')
  } else {
    lines.push(`BoogieFV: ${value.status}（退出码 ${value.exitCode}）`, state)
  }
  const result = value.result ?? value
  if (result.error) lines.push(`错误（${result.kind ?? 'unknown'}）：${result.error}`)
  for (const item of result.results ?? []) {
    if (item.status === 'valid') continue
    const where = item.line ? `，第 ${item.line} 行` : ''
    lines.push(`- [${item.status}] ${item.vc_kind}${where}：${item.description}`)
    if (item.counterexample) lines.push(`  反例：${JSON.stringify(item.counterexample)}`)
    if (item.reason) lines.push(`  原因：${item.reason}`)
    if (item.precondition_satisfied === false) lines.push('  这个反例不满足前条件（不可达状态）：加强循环不变式或前条件，不要改规约')
  }
  if (result.unreachable) lines.push(`其中 ${result.unreachable} 条失败落在不可达状态`)
  for (const warning of result.warnings ?? []) lines.push(`规约空洞：${warning.description}`)
  for (const note of result.notes ?? []) lines.push(`备注：${note}`)
  return lines.join('\n')
}

export function apply(ctx: Context, config: Config) {
  const resolvePath = (path: string) => (isAbsolute(path) ? path : resolve(process.cwd(), path))
  // 每个会话里模型最近提到的文件：命令不带路径时就作用在它上面
  const pending = new Map<string, string>()   // 最近一次请人确认规约（UNLOCKED）的文件
  const recent = new Map<string, string>()    // 最近一次工具或命令碰过的文件
  const seen = new Set<string>()              // 本进程里工具或命令碰过的所有文件（面板用）
  const touch = (session: string, file: string) => {
    recent.set(session, file)
    seen.add(file)
  }
  const sessionOf = (agent: unknown) => String((agent as { id?: unknown } | undefined)?.id ?? '')
  // ---- 本进程里的权威状态 ----
  // 锁文件和状态文件模型用 bash 就能改写、删掉，所以磁盘上的只是给人看的记录：状态和"锁住的是哪个
  // 规约版本"在内存里各存一份，文件里带本进程随机密钥的签名。模型改写或删掉文件不影响这里的结论；
  // 进程重启后密钥没了，签名核对不了的锁当作没锁，要人重新确认。
  const sessionKey = randomBytes(32)
  const memState = new Map<string, GateState>()
  const memLock = new Map<string, string>()      // 文件 -> 人锁定时的规约版本
  const memWarnings = new Map<string, { at: string; warnings: Array<{ description: string; line?: number }> }>()
  const getState = (file: string) => memState.get(file) ?? loadState(file, sessionKey)
  const setState = (file: string, state: GateState) => {
    memState.set(file, state)
    saveState(file, state, sessionKey)
  }
  const getLocked = (file: string) => memLock.get(file) ?? lockedVersion(file, sessionKey)
  const isLocked = (file: string) => getLocked(file) !== ''
  const rememberWarnings = (file: string, result: Record<string, any>) => {
    if (Array.isArray(result.warnings)) memWarnings.set(file, { at: new Date().toISOString(), warnings: result.warnings })
  }
  const warningLines = (file: string) => {
    const entry = memWarnings.get(file)
    if (!entry?.warnings.length) return []
    return [`规约空洞（${entry.warnings.length} 处，${entry.at.slice(11, 19)} 检查）：`,
      ...entry.warnings.map((w) => `  - ${w.description}${w.line ? `，第 ${w.line} 行` : ''}`)]
  }
  // 面板是 dsh 右侧栏里的标签页（浏览器端在 panel-client.js），这里只提供它读的数据接口
  let panelAvailable = false
  const PANEL_HINT = '面板在 dsh 的右侧栏里：打开右侧栏，在 Start 页点“BoogieFV 闸门”。'
  let agents: { get: (id: string) => { followup: (message: unknown) => void } | undefined } | undefined
  ctx.inject(['agents'], (agentCtx) => { agents = agentCtx.agents })

  /** 跑一次 Python。启动不了（解释器不存在、被取消）也当结果返回，不抛：这是环境的问题，不是被验证代码的问题。 */
  const runPython = (argv: string[], signal: AbortSignal) => new Promise<Run>((resolvePromise) => {
    const child = spawn(config.python, argv, { cwd: config.projectDir, signal })
    let stdout = ''
    let stderr = ''
    child.stdout.on('data', (chunk) => { stdout += chunk })
    child.stderr.on('data', (chunk) => { stderr += chunk })
    const timer = setTimeout(() => child.kill('SIGKILL'), config.timeoutMs)
    child.on('error', (error) => {
      clearTimeout(timer)
      resolvePromise({ exitCode: -1, stdout: '', stderr: String(error) })
    })
    child.on('close', (code) => {
      clearTimeout(timer)
      resolvePromise({ exitCode: code ?? -1, stdout, stderr })
    })
  })

  /** 跑一遍验证器，返回 (退出码, 解析后的 JSON)。退出码 3 是规约与锁不一致。
   *  expect 是本进程里记的"锁住的规约版本"：交给验证器自己核对，不让它去读磁盘上的锁文件。 */
  const runVerifier = async (file: string, frontend: string, timeoutMs: number | undefined, signal: AbortSignal,
                             expect?: string) => {
    const argv = ['-m', 'boogiefv', '--json']
    if (frontend !== 'boogie') argv.push(`--${frontend}`)
    if (expect !== undefined) argv.push('--expect', expect)
    argv.push(file)
    if (timeoutMs !== undefined) argv.push(String(timeoutMs))
    const run = await runPython(argv, signal)
    let result: Record<string, any>
    try {
      result = JSON.parse(run.stdout)
    } catch {
      result = { status: 'ERROR', kind: 'internal', error: run.stderr.trim().slice(-500) || '验证器没有输出 JSON' }
    }
    return { exitCode: run.exitCode, result }
  }

  const checkFrontend = (frontend: string) => {
    if (!FRONTENDS.includes(frontend)) throw new ToolArgsError([`frontend 只能是 ${FRONTENDS.join('、')}，遇到 ${frontend}`])
  }
  const checkPath = (path: string) => {
    if (!path) throw new ToolArgsError(['path 不能为空'])
    return resolvePath(path)
  }
  const readSource = (file: string) => {
    try {
      return readFileSync(file, 'utf8')
    } catch {
      throw new ToolArgsError([`读不到文件 ${file}`])
    }
  }
  /** 工具的返回值必须是能无损 JSON 序列化的值（dsh 会检查），所以不能带 undefined。 */
  const withGate = (state: GateState, extra: Record<string, any>) => {
    const value: Record<string, any> = { ...extra, state: state.state, failures: state.failures }
    if (state.reason) value.stateReason = state.reason
    return value
  }
  /** 没指定 frontend 时按源码猜：Triton 内核、Boogie++ 程序、其余是普通 Python。 */
  const pickFrontend = (file: string, frontend: string | undefined, source: string) => {
    if (frontend !== undefined) {
      checkFrontend(frontend)
      if (frontend === 'python' && /@triton\.jit/.test(source)) {
        throw new ToolArgsError(['源码里有 @triton.jit，这是 Triton 内核：frontend 用 triton'])
      }
      return frontend
    }
    if (/\.(bpl|boogie)$/.test(file)) return 'boogie'
    return /@triton\.jit/.test(source) ? 'triton' : 'python'
  }

  ctx.tools.register(defineTool({
    name: 'boogiefv_verify',
    description: VERIFY_DESCRIPTION,
    parameters: {
      path: { type: 'string', required: true, description: '要验证的文件路径（绝对路径，或相对当前工作目录）' },
      frontend: { type: 'string', description: 'triton、python 或 boogie；缺省按源码自动判断（有 @triton.jit 是 triton）' },
      timeoutMs: { type: 'number', description: '每条验证条件的求解超时（毫秒），缺省 10000' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: summarize(value as Record<string, any>) }],
    },
    async execute(args, exec) {
      const file = checkPath(args.path)
      const session = sessionOf(exec.agent)
      touch(session, file)
      const source = readSource(file)
      const frontend = pickFrontend(file, args.frontend, source)
      const current = getState(file)
      if (current.state === 'stopped') {
        return withGate(current, { status: 'STOPPED', reason: current.reason, message: STOPPED_MESSAGE })
      }
      const locked = getLocked(file)
      if (locked === '') {
        pending.set(session, file)
        seen.add(file)
        return withGate(current, {
          status: 'UNLOCKED',
          spec: specLines(source),
          spec_meaning: specLines(source).map(explainSpecLine),
          message: '规约还没有人确认：请把规约行给人看，由人敲 /boogiefv-lock 锁定之后再验证。',
        })
      }
      const { exitCode, result } = await runVerifier(file, frontend, args.timeoutMs, exec.signal, locked)
      rememberWarnings(file, result)
      if (exitCode === 3 || (typeof result.spec_version === 'string' && result.spec_version !== locked)) {
        const state = next(current, { kind: 'spec_changed' }, config.maxFailures)
        setState(file, state)
        return withGate(state, {
          status: 'SPEC_CHANGED',
          message: 'docstring 里的规约行被改过，与锁不一致。停下来，请人重新确认规约并 /boogiefv-lock。',
        })
      }
      if (isToolProblem(result)) {
        return withGate(current, { status: 'ERROR', exitCode, result })
      }
      const state = next(current, { kind: result.status === 'PASS' ? 'verified' : 'failed' }, config.maxFailures)
      setState(file, state)
      return withGate(state, { status: result.status, exitCode, result })
    },
  }))

  ctx.tools.register(defineTool({
    name: 'boogiefv_deliver',
    description: DELIVER_DESCRIPTION,
    parameters: {
      path: { type: 'string', required: true, description: '要交付的文件路径' },
      frontend: { type: 'string', description: 'triton（缺省）、python 或 boogie' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: summarize(value as Record<string, any>) }],
    },
    async execute(args, exec) {
      const file = checkPath(args.path)
      touch(sessionOf(exec.agent), file)
      const frontend = pickFrontend(file, args.frontend, readSource(file))
      const current = getState(file)
      if (current.state === 'stopped') {
        return withGate(current, { status: 'NOT_DELIVERABLE', reason: `已经停下来等人：${current.reason}` })
      }
      const locked = getLocked(file)
      if (locked === '') {
        return withGate(current, { status: 'NOT_DELIVERABLE', reason: '规约没有锁定' })
      }
      const { exitCode, result } = await runVerifier(file, frontend, undefined, exec.signal, locked)
      rememberWarnings(file, result)
      if (isToolProblem(result)) {
        return withGate(current, { status: 'NOT_DELIVERABLE', reason: `验证器自身出错（${result.kind}）：${result.error}`, result })
      }
      const changed = exitCode === 3 || (typeof result.spec_version === 'string' && result.spec_version !== locked)
      if (changed || exitCode !== 0 || result.status !== 'PASS') {
        const state = changed
          ? next(current, { kind: 'spec_changed' }, config.maxFailures)
          : next(current, { kind: 'failed' }, config.maxFailures)
        setState(file, state)
        return withGate(state, {
          status: 'NOT_DELIVERABLE',
          reason: changed ? '规约与锁不一致' : `验证没有通过（${result.status}）`,
          result,
        })
      }
      const state = next(next(current, { kind: 'verified' }, config.maxFailures), { kind: 'delivered' }, config.maxFailures)
      setState(file, state)
      return withGate(state, { status: 'DELIVERED', spec_version: result.spec_version })
    },
  }))

  ctx.tools.register(defineTool({
    name: 'boogiefv_stop',
    description: STOP_DESCRIPTION,
    parameters: {
      path: { type: 'string', required: true, description: '停下来的文件路径' },
      reason: { type: 'string', required: true, description: '为什么停下来：怀疑规约哪里不对，或者验证为什么一直不过' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: summarize(value as Record<string, any>) }],
    },
    async execute(args, exec) {
      const file = checkPath(args.path)
      touch(sessionOf(exec.agent), file)
      if (!args.reason?.trim()) throw new ToolArgsError(['reason 不能为空：写清为什么停下来'])
      const state = next(getState(file), { kind: 'stopped', reason: args.reason.trim() }, config.maxFailures)
      setState(file, state)
      return withGate(state, { status: 'STOPPED', reason: state.reason })
    },
  }))

  // ---- 命令：只有人能敲 ----
  const parseCommand = (rawInput: string, fallback: string | undefined) => {
    const force = rawInput.trim().split(/\s+/).includes('--force')
    const [path, frontend] = rawInput.trim().split(/\s+/).filter((token) => token && token !== '--force')
    if (frontend !== undefined && !FRONTENDS.includes(frontend)) return null
    const file = path ? resolvePath(path) : fallback
    return file ? { file, frontend, force } : null
  }
  const usage = (name: string) => ({
    kind: 'error' as const,
    text: `用法：/${name} <文件> [triton|python|boogie]。文件可以省略，作用在模型刚提到的文件上；这个会话里模型还没提到过文件。`,
  })
  /** 当前文件里规约的版本（hash）：把文件拷到临时目录里 lock 一次，只取结果里的 spec_version。 */
  const currentSpecVersion = async (file: string, frontend: string, signal: AbortSignal) => {
    const dir = mkdtempSync(join(tmpdir(), 'bfv-status-'))
    try {
      const copy = join(dir, basename(file))
      copyFileSync(file, copy)
      const argv = ['-m', 'boogiefv', 'lock', '--json']
      if (frontend !== 'boogie') argv.push(`--${frontend}`)
      argv.push(copy)
      const run = await runPython(argv, signal)
      try {
        const parsed = JSON.parse(run.stdout)
        return run.exitCode === 0 ? { specVersion: parsed.spec_version as string } : { error: String(parsed.error ?? run.stdout) }
      } catch {
        return { error: (run.stdout || run.stderr).trim().slice(-300) || '验证器没有输出' }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }
  /** 锁里的规约与当前文件是否一致。按文件内容的 hash 缓存：文件没变就不再跑验证器。 */
  const lockCache = new Map<string, { key: string; match: 'match' | 'mismatch' | 'unknown'; note: string }>()
  const lockMatch = async (file: string, frontend: string, source: string, signal: AbortSignal) => {
    const key = createHash('sha1').update(source).digest('hex')
    const cached = lockCache.get(file)
    if (cached && cached.key === key) return cached
    const current = await currentSpecVersion(file, frontend, signal)
    const entry = current.error
      ? { key, match: 'unknown' as const, note: current.error }
      : { key, match: current.specVersion === getLocked(file) ? 'match' as const : 'mismatch' as const, note: '' }
    lockCache.set(file, entry)
    return entry
  }

  ctx.commands.register({
    name: 'boogiefv-lock',
    input: { hint: '<文件路径，可省略> [triton|python|boogie]' },
    description: '确认并锁定文件 docstring 里的规约（人做的动作，模型不能调用）',
    handler: async (invocation) => {
      const session = sessionOf(invocation.agent)
      const parsed = parseCommand(invocation.rawInput, pending.get(session) ?? recent.get(session))
      if (!parsed) return usage('boogiefv-lock')
      let source: string
      try {
        source = readSource(parsed.file)
      } catch {
        return { kind: 'error', text: `读不到文件 ${parsed.file}` }
      }
      const frontend = parsed.frontend ?? pickFrontend(parsed.file, undefined, source)
      const spec = specLines(source)
      // 先跑一遍验证器查规约空洞：空洞的规约在任何输入下都不成立，锁了它之后的 PASS 是空的
      const probe = await runVerifier(parsed.file, frontend, undefined, invocation.signal)
      rememberWarnings(parsed.file, probe.result)
      const warnings = warningLines(parsed.file)
      if (warnings.length && !parsed.force) {
        return {
          kind: 'error',
          text: `规约有空洞，没有锁定 ${parsed.file}：\n${warnings.join('\n')}\n`
            + '先把规约改对再锁定；确认要带着空洞锁定，就敲 /boogiefv-lock --force。',
        }
      }
      const argv = ['-m', 'boogiefv', 'lock', '--json']
      if (frontend !== 'boogie') argv.push(`--${frontend}`)
      argv.push(parsed.file)
      const run = await runPython(argv, invocation.signal)
      if (run.exitCode !== 0) return { kind: 'error', text: `锁定失败：${(run.stdout || run.stderr).trim().slice(-400)}` }
      const specVersion = signLock(parsed.file, sessionKey)   // 锁文件补上本进程的签名
      memLock.set(parsed.file, specVersion)
      setState(parsed.file, next(getState(parsed.file), { kind: 'locked' }, config.maxFailures))
      pending.delete(session)
      touch(session, parsed.file)
      // 人已经确认并锁定：把这件事告诉模型并叫醒它接着干，不用人再敲一句“继续”
      agents?.get(session)?.followup(createUserMessage({
        content: [{ type: 'text', text: `规约已由人确认并锁定：${parsed.file}。请接着做：按规约改内核体，调 boogiefv_verify 验证，通过后调 boogiefv_deliver 交付。` }],
        source: { kind: 'user' },
      }))
      const forced = warnings.length ? `\n注意：规约带着空洞被锁定（--force）：\n${warnings.join('\n')}` : ''
      return { kind: 'success', text: `已锁定 ${parsed.file}（${specVersion}），状态 locked，已通知模型继续。锁定的规约行：\n${spec.join('\n')}${forced}` }
    },
  })

  ctx.commands.register({
    name: 'boogiefv-unlock',
    input: { hint: '<文件路径，可省略>' },
    description: '解锁规约（之后改规约行需要重新确认并锁定）',
    handler: async (invocation) => {
      const session = sessionOf(invocation.agent)
      const parsed = parseCommand(invocation.rawInput, recent.get(session) ?? pending.get(session))
      if (!parsed) return usage('boogiefv-unlock')
      memLock.delete(parsed.file)
      removeLock(parsed.file)
      touch(session, parsed.file)
      setState(parsed.file, next(getState(parsed.file), { kind: 'unlocked' }, config.maxFailures))
      return { kind: 'success', text: `已解锁 ${parsed.file}，状态 draft。` }
    },
  })

  /** 状态、规约锁是否与当前规约一致、当前规约行和每条的自然语言说明。命令和 boogiefv_status 工具共用。 */
  const statusText = async (file: string, frontend: string | undefined, signal: AbortSignal) => {
    const source = readSource(file)
    const lines = specLines(source)
    const state = getState(file)
    let lockText = '不在（规约还没经人确认）'
    if (!isLocked(file) && hasUntrustedLock(file, sessionKey)) {
      lockText = '锁文件在，但没有本会话的签名（来自之前的会话，或被改过）：需要重新 /boogiefv-lock'
    } else if (isLocked(file)) {
      const current = await lockMatch(file, frontend ?? pickFrontend(file, undefined, source), source, signal)
      if (current.match === 'unknown') lockText = `在，但当前文件核对不了：${current.note}`
      else if (current.match === 'match') lockText = '在，与当前规约一致'
      else lockText = '在，但与当前规约不一致（规约行被改过，需要重新 /boogiefv-lock）'
    }
    return [
      `${state.state} · 规约锁${lockText} · 规约 ${lines.length} 行 · ${file}`,
      `状态：${state.state}${state.reason ? `（${state.reason}）` : ''}`,
      `锁定后连续失败：${state.failures} 次`,
      `规约锁：${lockText}`,
      `规约（${lines.length} 行）：`,
      ...lines.flatMap((line) => [`  ${line}`, `    说明：${explainSpecLine(line)}`]),
      ...warningLines(file),
      ...(state.history.length ? ['最近变化：', ...state.history.slice(-5).map((h) => `  ${h.at} ${h.state} ${h.why}`)] : []),
      ...(panelAvailable ? [PANEL_HINT] : []),
    ].join('\n')
  }

  ctx.tools.register(defineTool({
    name: 'boogiefv_status',
    description: STATUS_DESCRIPTION,
    parameters: {
      path: { type: 'string', required: true, description: '要查看的文件路径' },
      frontend: { type: 'string', description: 'triton、python 或 boogie；缺省按源码自动判断' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: summarize(value as Record<string, any>) }],
    },
    async execute(args, exec) {
      const file = checkPath(args.path)
      touch(sessionOf(exec.agent), file)
      const text = await statusText(file, args.frontend, exec.signal)
      return { status: 'STATUS', state: getState(file).state, text }
    },
  }))

  ctx.commands.register({
    name: 'boogiefv-status',
    description: '查看文件的交付闸门状态和当前规约',
    input: { hint: '<文件路径，可省略>' },
    handler: async (invocation) => {
      const session = sessionOf(invocation.agent)
      const parsed = parseCommand(invocation.rawInput, recent.get(session) ?? pending.get(session))
      if (!parsed) return usage('boogiefv-status')
      try {
        return { kind: 'success', text: await statusText(parsed.file, parsed.frontend, invocation.signal) }
      } catch {
        return { kind: 'error', text: `读不到文件 ${parsed.file}` }
      }
    },
  })

  // ---- 观测面板：页面和 JSON 接口挂在 dsh 的 web 服务上 ----
  const panelData = async (signal: AbortSignal) => {
    // 根目录：dsh 进程的当前目录、配置的目录、模型碰过的文件所在目录
    const root = process.cwd()
    const roots = [...new Set([root, ...config.roots, ...[...seen].map((file) => dirname(file))])]
    const found = new Map<string, string | null>()
    for (const candidate of roots) for (const file of findSpecFiles(candidate, [])) found.set(file, candidate)
    for (const file of seen) if (!found.has(file)) found.set(file, null)
    const files = []
    for (const [file, home] of found) {
      let source: string
      try {
        source = readFileSync(file, 'utf8')
      } catch {
        continue
      }
      const state = getState(file)
      const locked = isLocked(file)
      const lock = locked
        ? await lockMatch(file, pickFrontend(file, undefined, source), source, signal)
        : hasUntrustedLock(file, sessionKey)
          ? { match: 'untrusted' as const, note: '锁文件没有本会话的签名（来自之前的会话，或被改过）' }
          : { match: 'none' as const, note: '' }
      files.push({
        path: file,
        rel: home && !relative(home, file).startsWith('..') ? relative(home, file) || file : file,
        state: state.state,
        reason: state.reason,
        failures: state.failures,
        locked,
        lock: lock.match,
        lockNote: lock.note,
        spec: specLines(source).map((line) => ({ line, meaning: explainSpecLine(line) })),
        warnings: memWarnings.get(file)?.warnings ?? [],
        history: state.history.slice(-5),
      })
    }
    return { root, roots, generatedAt: new Date().toISOString(), files }
  }
  ctx.inject(['webServer'], (webCtx) => {
    panelAvailable = true
    webCtx.effect(() => webCtx.webServer.register({
      kind: 'exact',
      path: '/boogiefv/api',
      auth: 'required',
      handler: async (req, res) => {
        const send = (status: number, type: string, body: string) => {
          res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store' })
          res.end(body)
        }
        if (req.method !== 'GET') return send(405, 'text/plain; charset=utf-8', '只支持 GET')
        try {
          send(200, 'application/json; charset=utf-8', JSON.stringify(await panelData(AbortSignal.timeout(20000))))
        } catch (error) {
          send(500, 'application/json; charset=utf-8', JSON.stringify({ error: String(error) }))
        }
      },
    }), 'boogiefv: 面板接口')
  })

  ctx.commands.register({
    name: 'boogiefv-panel',
    description: '说明观测面板（状态、当前规约和说明）在哪儿',
    handler: async () => (panelAvailable
      ? { kind: 'success', text: PANEL_HINT }
      : { kind: 'error', text: '这个会话没有 web 界面，面板只在 dsh web 里可用。' }),
  })

  // ---- 钩子：模型不能自己锁定、解锁或改状态文件 ----
  // 第一道防线：明显是"自己锁 / 自己解锁 / 改锁文件"的调用直接拒绝。它挡的是顺手就干的尝试；
  // 真正的屏障是上面的内存状态与签名——模型绕过这里也改不了闸门的结论。
  const MUTATING = /bash|shell|sh\b|zsh|write|edit|patch|replace|append|apply|move|delete|remove|rm\b|cp\b|mv\b|tee\b|dd\b|truncate|install|sed|perl|python|node|ruby|exec|run|code/i
  const TAMPER = /\.lock\.json|\.bfv-state\.json|boogiefv\s+(lock|unlock)\b/
  ctx.on('tools/pre-execute', async (exec, nextStep) => {
    const text = `${exec.name} ${typeof exec.arguments === 'string' ? exec.arguments : JSON.stringify(exec.arguments ?? '')}`
    if (MUTATING.test(exec.name) && TAMPER.test(text)) {
      return { kind: 'deny', reason: '规约的锁定、解锁和闸门状态文件只能由人通过 /boogiefv-lock、/boogiefv-unlock 操作。' }
    }
    return nextStep()
  })

  // ---- 系统提示：告诉模型流程 ----
  ctx.systemPrompt.section({
    name: 'boogiefv:workflow',
    order: 900,
    text: SYSTEM_PROMPT,
    interpolate: false,
    retirement: 'BoogieFV 交付闸门的说明不再适用。',
  })
}
