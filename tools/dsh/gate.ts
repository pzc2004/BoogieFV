/** BoogieFV 交付闸门的状态机：规约没锁定 → 锁定 → 验证通过 → 交付；停下来是另一个状态。
 *
 * 纯逻辑，不依赖 dsh：状态记在 <文件>.bfv-state.json，锁是 BoogieFV 写的 <文件>.lock.json。
 * boogiefv-tool.ts 把它接到 dsh 的工具、命令和钩子上。
 *
 * 这两个文件模型用 bash 就能改写，所以它们只是给人看的记录：插件在内存里另存一份权威的状态和
 * 锁定时的规约版本，并在文件里写上用本进程随机密钥算的签名（mac）。模型改写或删掉文件都不影响
 * 本进程里的结论；进程重启后密钥没了，签名核对不了的锁一律当作没锁，要人重新确认。
 */
import { createHmac, timingSafeEqual } from 'node:crypto'
import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs'

export const STATES = ['draft', 'locked', 'verified', 'delivered', 'stopped'] as const
export type State = (typeof STATES)[number]

export interface GateState {
  state: State
  /** stopped 的原因；其它状态为空。 */
  reason: string
  /** 锁定之后连续验证没通过的次数。 */
  failures: number
  history: Array<{ at: string; state: State; why: string }>
}

export type Event =
  | { kind: 'locked' }                // 人确认并锁定规约
  | { kind: 'unlocked' }              // 人解锁
  | { kind: 'verified' }              // 验证通过
  | { kind: 'failed' }                // 验证没通过（FAIL / UNKNOWN / 解析失败）
  | { kind: 'spec_changed' }          // 验证器报规约与锁不一致
  | { kind: 'delivered' }             // 交付：调用方已经自己重验过是 PASS
  | { kind: 'stopped'; reason: string }

export const lockPath = (file: string) => `${file}.lock.json`
export const statePath = (file: string) => `${file}.bfv-state.json`

/** 本进程随机生成的密钥，只在内存里。 */
export type SessionKey = Buffer

const digest = (key: SessionKey, file: string, payload: string) =>
  createHmac('sha256', key).update(`${file}\n${payload}`).digest()

/** 文件里的签名对不对（没有签名、签名不是本进程写的、或者内容被改过，都不对）。 */
export function macMatches(key: SessionKey, file: string, payload: string, mac: unknown): boolean {
  if (typeof mac !== 'string' || !/^[0-9a-f]{64}$/.test(mac)) return false
  return timingSafeEqual(digest(key, file, payload), Buffer.from(mac, 'hex'))
}

const statePayload = (state: GateState) =>
  JSON.stringify({ state: state.state, reason: state.reason, failures: state.failures, history: state.history })
const lockPayload = (specVersion: string) => `lock:${specVersion}`

const readJson = (path: string): Record<string, any> | null => {
  try {
    const parsed = JSON.parse(readFileSync(path, 'utf8'))
    return parsed && typeof parsed === 'object' ? parsed : null
  } catch {
    return null
  }
}

export function initialState(): GateState {
  return { state: 'draft', reason: '', failures: 0, history: [] }
}

/** 读状态文件。没有密钥（纯状态机的测试）时不看签名；有密钥时签名不对就当作还没开始。 */
export function loadState(file: string, key?: SessionKey): GateState {
  const parsed = readJson(statePath(file))
  if (!parsed || !(STATES as readonly string[]).includes(parsed.state)) return initialState()
  const state: GateState = {
    state: parsed.state,
    reason: typeof parsed.reason === 'string' ? parsed.reason : '',
    failures: Number.isInteger(parsed.failures) ? parsed.failures : 0,
    history: Array.isArray(parsed.history) ? parsed.history : [],
  }
  if (key && !macMatches(key, file, statePayload(state), parsed.mac)) return initialState()
  return state
}

export function saveState(file: string, state: GateState, key?: SessionKey): void {
  const body = key ? { ...state, mac: digest(key, file, statePayload(state)).toString('hex') } : state
  writeFileSync(statePath(file), `${JSON.stringify(body, null, 2)}\n`, 'utf8')
}

/** 锁文件里记的规约版本；没有密钥时只要文件在就算数（纯状态机的测试），有密钥时要求签名是本进程写的。 */
export function lockedVersion(file: string, key?: SessionKey): string {
  const parsed = readJson(lockPath(file))
  if (!parsed || typeof parsed.spec_version !== 'string') return ''
  if (key && !macMatches(key, file, lockPayload(parsed.spec_version), parsed.mac)) return ''
  return parsed.spec_version
}

export function isLocked(file: string, key?: SessionKey): boolean {
  return key ? lockedVersion(file, key) !== '' : existsSync(lockPath(file))
}

/** 锁文件在、但签名不是本进程写的（来自之前的会话，或被改过）。 */
export function hasUntrustedLock(file: string, key: SessionKey): boolean {
  return existsSync(lockPath(file)) && lockedVersion(file, key) === ''
}

/** lock 命令在 Python 写完锁文件之后调用：给锁文件补上本进程的签名。 */
export function signLock(file: string, key: SessionKey): string {
  const parsed = readJson(lockPath(file))
  if (!parsed || typeof parsed.spec_version !== 'string') throw new Error(`锁文件写不出来：${lockPath(file)}`)
  parsed.mac = digest(key, file, lockPayload(parsed.spec_version)).toString('hex')
  writeFileSync(lockPath(file), `${JSON.stringify(parsed, null, 2)}\n`, 'utf8')
  return parsed.spec_version
}

export function removeLock(file: string): void {
  rmSync(lockPath(file), { force: true })
}

/** 状态转移。调用方负责先满足前提（验证、交付之前文件必须已锁定）。 */
export function next(current: GateState, event: Event, maxFailures: number, now = new Date()): GateState {
  // 停下来是粘的：模型再验证、再交付都不会离开 stopped，只有人重新锁定（或解锁）才恢复
  if (current.state === 'stopped' && event.kind !== 'locked' && event.kind !== 'unlocked') {
    return {
      ...current,
      history: [...current.history, { at: now.toISOString(), state: 'stopped' as State, why: `已停下来，忽略 ${event.kind}` }].slice(-50),
    }
  }
  let state: State = current.state
  let reason = ''
  let failures = current.failures
  let why = ''
  switch (event.kind) {
    case 'locked':
      state = 'locked'
      failures = 0
      why = '人确认并锁定规约'
      break
    case 'unlocked':
      state = 'draft'
      failures = 0
      why = '人解锁'
      break
    case 'verified':
      state = 'verified'
      failures = 0
      why = '验证通过'
      break
    case 'failed':
      failures += 1
      if (failures >= maxFailures) {
        state = 'stopped'
        reason = `验证连续失败 ${failures} 次`
        why = reason
      } else {
        state = 'locked'
        why = `验证没通过（第 ${failures} 次）`
      }
      break
    case 'spec_changed':
      state = 'draft'
      failures = 0
      why = '规约与锁不一致，等人重新确认'
      break
    case 'delivered':
      state = 'delivered'
      why = '交付'
      break
    case 'stopped':
      state = 'stopped'
      reason = event.reason
      why = `停下来：${event.reason}`
      break
  }
  return {
    state,
    reason,
    failures,
    history: [...current.history, { at: now.toISOString(), state, why }].slice(-50),
  }
}

/** docstring 里 triton-fv 规约块中的规约行（给人确认用）。
 * 键与 Triton 前端的 SPEC_KEYS 一致，外加文件级的 launch:；invariant / decreases 是证明提示，不算规约。
 * 新增规约键时这里要同步（tools/dsh/boogiefv-tool.ts 的系统提示里也列了一份）。
 */
const SPEC_LINE = /^(requires|ensures|assumes|size|const|pointers|disjoint|covers|tiles|dtype|overflow|barrier|release|locks|lock_invariant|launch|ranks|collective|symmetric)\s*:/

export function specLines(source: string): string[] {
  const lines: string[] = []
  for (const match of source.matchAll(/"""triton-fv\r?\n([\s\S]*?)"""/g)) {
    for (const line of match[1].split(/\r?\n/)) {
      const text = line.trim()
      if (SPEC_LINE.test(text)) lines.push(text)
    }
  }
  return lines
}

/** 规约行的自然语言说明：按行首的键套模板，表达式原样放进去，不做解释。 */
export function explainSpecLine(line: string): string {
  const match = line.match(/^([a-z]+)\s*:\s*(.*)$/)
  if (!match) return ''
  const [, key, rest] = match
  const names = (text: string) => text.replace(/,/g, ' ').split(/\s+/).filter(Boolean).join('、')
  const pair = (text: string): [string, string] => {
    const index = text.indexOf('=')
    return index < 0 ? [text.trim(), ''] : [text.slice(0, index).trim(), text.slice(index + 1).trim()]
  }
  switch (key) {
    case 'requires': return `入口处要求：${rest}`
    case 'ensures': return `结束时保证：${rest}`
    case 'assumes': return `前提（验证器假定它成立）：${rest}`
    case 'size': { const [ptr, len] = pair(rest); return `${ptr} 指向的缓冲区长度是 ${len}` }
    case 'const': { const [name, value] = pair(rest); return `编译期常量 ${name} = ${value}` }
    case 'pointers': return `指针参数：${names(rest)}`
    case 'disjoint': return `${names(rest)} 指向的缓冲区互不重叠（人给的前提）`
    case 'covers': {
      const [target, where = ''] = rest.split(' where ')
      const [name, addr] = pair(target)
      return `${name} 覆盖的地址是 ${addr}，下标范围：${where.trim()}`
    }
    case 'tiles': return `tile 坐标：${rest}`
    case 'dtype': { const [ptr, ty] = pair(rest); return `${ptr} 的元素类型是 ${ty}` }
    case 'overflow': return `整数运算按 ${rest} 检查溢出`
    case 'barrier': return `同步点（tl.debug_barrier）处要成立：${rest}`
    case 'launch': return `启动顺序：${rest.split(';').map((phase) => names(phase)).join(' → ')}（箭头右边的一起启动）`
    default: return ''
  }
}
