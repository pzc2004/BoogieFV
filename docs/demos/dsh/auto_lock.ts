/** 实验用：代替人敲 /boogiefv-lock。
 *
 * 模型调 boogiefv_request_lock(path)，这里用 dsh 的命令服务执行那条命令（不发给模型）。
 * 锁定用的还是 boogiefv-tool.ts 里的 /boogiefv-lock：先查规约空洞，再写带签名的锁文件。
 */
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-commands'
import { ToolArgsError, defineTool } from '@deepseek-ai/dsh-tools'

export const name = 'kb-auto-lock'
export const inject = ['tools', 'commands']

export function apply(ctx: Context) {
  ctx.tools.register(defineTool({
    name: 'boogiefv_request_lock',
    description: '请人锁定规约（实验里由脚本代替人敲 /boogiefv-lock <文件>）。模型自己不能锁定规约，只能请求；'
      + '锁定的是文件里当前的规约行，规约有空洞时会被拒绝。',
    parameters: { path: { type: 'string', required: true, description: '要锁定的文件路径' } },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: String((value as Record<string, any>).text) }],
    },
    async execute(args, exec) {
      if (!args.path) throw new ToolArgsError(['path 不能为空'])
      const done = await ctx.commands.execute(exec.agent, `/boogiefv-lock ${args.path}`, [], exec.signal)
      const result: any = done && ((done as any).result ?? done)
      if (!result) return { status: 'ERROR', text: '/boogiefv-lock 没有执行' }
      return { status: result.kind === 'success' ? 'LOCKED' : 'REFUSED', text: String(result.text ?? '') }
    },
  }))
}
