import assert from 'node:assert/strict'
import { randomBytes } from 'node:crypto'
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { type Event, explainSpecLine, hasUntrustedLock, initialState, isLocked, loadState, lockedVersion, next, removeLock, saveState, signLock, specLines, statePath } from './gate.ts'

const MAX = 3

test('锁定 → 验证通过 → 交付', () => {
  let s = next(initialState(), { kind: 'locked' }, MAX)
  assert.equal(s.state, 'locked')
  s = next(s, { kind: 'verified' }, MAX)
  assert.equal(s.state, 'verified')
  s = next(s, { kind: 'delivered' }, MAX)
  assert.equal(s.state, 'delivered')
  assert.equal(s.failures, 0)
  assert.deepEqual(s.history.map((h) => h.state), ['locked', 'verified', 'delivered'])
})

test('验证没通过回到 locked，计数清零的条件是下一次通过或重新锁定', () => {
  let s = next(initialState(), { kind: 'locked' }, MAX)
  s = next(s, { kind: 'failed' }, MAX)
  assert.equal(s.state, 'locked')
  assert.equal(s.failures, 1)
  s = next(s, { kind: 'failed' }, MAX)
  assert.equal(s.failures, 2)
  s = next(s, { kind: 'verified' }, MAX)
  assert.equal(s.failures, 0)
  s = next(s, { kind: 'failed' }, MAX)
  assert.equal(s.failures, 1)
})

test('连续失败到上限自动停下来，并带原因', () => {
  let s = next(initialState(), { kind: 'locked' }, MAX)
  for (let i = 0; i < MAX - 1; i++) s = next(s, { kind: 'failed' }, MAX)
  assert.equal(s.state, 'locked')
  s = next(s, { kind: 'failed' }, MAX)
  assert.equal(s.state, 'stopped')
  assert.match(s.reason, /连续失败 3 次/)
})

test('规约与锁不一致、人解锁都退回 draft', () => {
  const locked = next(initialState(), { kind: 'locked' }, MAX)
  assert.equal(next(locked, { kind: 'spec_changed' }, MAX).state, 'draft')
  assert.equal(next(locked, { kind: 'unlocked' }, MAX).state, 'draft')
  const delivered = next(next(locked, { kind: 'verified' }, MAX), { kind: 'delivered' }, MAX)
  assert.equal(next(delivered, { kind: 'spec_changed' }, MAX).state, 'draft')
})

test('停下来之后模型再验证、再交付都离不开 stopped，人重新锁定才恢复', () => {
  const stopped = next(next(initialState(), { kind: 'locked' }, MAX), { kind: 'stopped', reason: '规约可疑' }, MAX)
  for (const event of [{ kind: 'verified' }, { kind: 'failed' }, { kind: 'delivered' }, { kind: 'spec_changed' }] as Event[]) {
    const after = next(stopped, event, MAX)
    assert.equal(after.state, 'stopped')
    assert.equal(after.reason, '规约可疑')
  }
  assert.equal(next(stopped, { kind: 'locked' }, MAX).state, 'locked')
  assert.equal(next(stopped, { kind: 'unlocked' }, MAX).state, 'draft')
})

test('状态文件与锁文件：带本会话的签名才认', () => {
  const dir = mkdtempSync(join(tmpdir(), 'bfv-gate-'))
  const file = join(dir, 'k.py')
  const key = randomBytes(32)
  writeFileSync(file, 'x')
  assert.equal(loadState(file, key).state, 'draft')
  assert.equal(isLocked(file, key), false)
  saveState(file, next(initialState(), { kind: 'locked' }, MAX), key)
  assert.equal(loadState(file, key).state, 'locked')
  // 锁文件：没有签名、假的签名都不算锁
  writeFileSync(`${file}.lock.json`, JSON.stringify({ spec_version: 'sha256:abc' }))
  assert.equal(isLocked(file, key), false)
  assert.equal(hasUntrustedLock(file, key), true)
  writeFileSync(`${file}.lock.json`, JSON.stringify({ spec_version: 'sha256:abc', mac: 'ab'.repeat(32) }))
  assert.equal(isLocked(file, key), false)
  assert.equal(signLock(file, key), 'sha256:abc')
  const mac = JSON.parse(readFileSync(`${file}.lock.json`, 'utf8')).mac
  assert.equal(isLocked(file, key), true)
  assert.equal(lockedVersion(file, key), 'sha256:abc')
  assert.equal(hasUntrustedLock(file, key), false)
  // 别的会话的密钥（进程重启之后）认不出来
  assert.equal(isLocked(file, randomBytes(32)), false)
  assert.equal(loadState(file, randomBytes(32)).state, 'draft')
  // 锁里的版本被改写
  writeFileSync(`${file}.lock.json`, JSON.stringify({ spec_version: 'sha256:def', mac }))
  assert.equal(isLocked(file, key), false)
  // 状态文件被改写
  writeFileSync(statePath(file), JSON.stringify({ state: 'delivered', reason: '', failures: 0, history: [] }))
  assert.equal(loadState(file, key).state, 'draft')
  // 不给密钥时按老办法：文件在就算数（纯状态机的测试用）
  saveState(file, next(initialState(), { kind: 'locked' }, MAX))
  assert.equal(loadState(file).state, 'locked')
  writeFileSync(`${file}.lock.json`, '{}')
  assert.equal(isLocked(file), true)
  removeLock(file)
  assert.equal(isLocked(file, key), false)
})

test('specLines 取每个规约块里的规约行，不取 invariant / decreases', () => {
  const source = [
    '"""triton-fv',
    'launch: a; b',
    '"""',
    'def k(x_ptr, n, BLOCK: tl.constexpr):',
    '    """triton-fv',
    '    const: BLOCK = 4',
    '    size: x_ptr = n',
    '    disjoint: x_ptr y_ptr',
    '    ensures: read(x_ptr, offs) == 0',
    '    invariant: 0 <= i and i <= 4',
    '    """',
    '    offs = tl.arange(0, BLOCK)',
  ].join('\n')
  assert.deepEqual(specLines(source), [
    'launch: a; b',
    'const: BLOCK = 4',
    'size: x_ptr = n',
    'disjoint: x_ptr y_ptr',
    'ensures: read(x_ptr, offs) == 0',
  ])
assert.deepEqual(specLines('没有规约'), [])
})

test('explainSpecLine 给每条规约行一句自然语言说明，表达式原样保留', () => {
  assert.equal(explainSpecLine('ensures: not mask or read(out_ptr, offsets) == 0'), '结束时保证：not mask or read(out_ptr, offsets) == 0')
  assert.equal(explainSpecLine('size: x_ptr = n_elements'), 'x_ptr 指向的缓冲区长度是 n_elements')
  assert.equal(explainSpecLine('const: BLOCK = 128'), '编译期常量 BLOCK = 128')
  assert.equal(explainSpecLine('disjoint: x_ptr y_ptr out_ptr'), 'x_ptr、y_ptr、out_ptr 指向的缓冲区互不重叠（人给的前提）')
  assert.equal(explainSpecLine('covers: x_ptr = base + i where 0 <= i and i < n'), 'x_ptr 覆盖的地址是 base + i，下标范围：0 <= i and i < n')
  assert.equal(explainSpecLine('launch: a; b c'), '启动顺序：a → b、c（箭头右边的一起启动）')
  assert.equal(explainSpecLine('invariant: 0 <= i'), '')
})
