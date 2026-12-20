/** 观测面板：找出工作区里带规约的文件，页面从 panel.html 读，接口的数据由 boogiefv-tool.ts 组装。 */
import { closeSync, existsSync, openSync, readdirSync, readSync } from 'node:fs'
import { join } from 'node:path'
import { statePath } from './gate.ts'

const SKIP_DIRS = new Set(['.git', 'node_modules', '.venv', 'venv', '__pycache__', 'dist', 'build', 'target', '.cache', '.next'])
const MAX_DEPTH = 8
const MAX_VISITED = 20000
const HEAD_BYTES = 65536

/** 文件开头的一段，用来判断里面有没有 triton-fv 规约块。 */
function head(file: string): string {
  const fd = openSync(file, 'r')
  try {
    const buffer = Buffer.alloc(HEAD_BYTES)
    return buffer.subarray(0, readSync(fd, buffer, 0, HEAD_BYTES, 0)).toString('utf8')
  } finally {
    closeSync(fd)
  }
}

function isSpecFile(file: string): boolean {
  if (/\.(bpl|boogie)$/.test(file)) return true
  if (!file.endsWith('.py')) return false
  try {
    return head(file).includes('"""triton-fv')
  } catch {
    return false
  }
}

/** 工作区里带 triton-fv 规约的 .py、Boogie++ 程序，以及闸门碰过的文件（状态文件在，或本次会话里模型提到过）。 */
export function findSpecFiles(root: string, touched: Iterable<string>): string[] {
  const found = new Set<string>(touched)
  let visited = 0
  const walk = (dir: string, depth: number) => {
    if (depth > MAX_DEPTH || visited > MAX_VISITED) return
    let entries
    try {
      entries = readdirSync(dir, { withFileTypes: true })
    } catch {
      return
    }
    for (const entry of entries) {
      if (++visited > MAX_VISITED) return
      const full = join(dir, entry.name)
      if (entry.isDirectory()) {
        if (!SKIP_DIRS.has(entry.name)) walk(full, depth + 1)
      } else if (entry.isFile() && (existsSync(statePath(full)) || isSpecFile(full))) {
        found.add(full)
      }
    }
  }
  walk(root, 0)
  return [...found].sort()
}
