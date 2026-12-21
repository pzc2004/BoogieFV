# BoogieFV 的 DeepSeek Harness 插件

把 BoogieFV 接进 [DeepSeek Harness](https://www.npmjs.com/package/@deepseek-ai/dsh)（dsh）的 agent loop，并强制一道交付闸门：

> 规约没经人确认并锁定，就不验证；验证不通过，就不能交付；始终过不去，就停下来等人。

## 闸门

| 状态 | 含义 | 怎么进入 |
|---|---|---|
| `draft` | 规约没锁定 | 初始；人解锁；规约行被改过（与锁不一致） |
| `locked` | 人已确认规约，模型可以改内核体 | `/boogiefv-lock` |
| `verified` | 最近一次验证通过 | `boogiefv_verify` 得到 PASS |
| `delivered` | 已交付 | `boogiefv_deliver`（自己重验一遍，是 PASS 才置位） |
| `stopped` | 停下来等人 | `boogiefv_stop`；锁定后连续失败达到 `maxFailures` |

`stopped` 和 `delivered` 是两个独立的状态。停下来是粘的：模型再验证、再交付都离不开 `stopped`，
只有人重新 `/boogiefv-lock`（或解锁）才恢复。状态记在 `<文件>.bfv-state.json`，锁是 BoogieFV 写的 `<文件>.lock.json`。

这两个文件模型用 bash 就能改写、删掉，所以它们只是给人看的记录：插件在内存里另存一份权威的状态和
"锁住的是哪个规约版本"，文件里带本进程随机密钥的签名。模型改写、伪造或删掉文件都不影响本进程里的
结论；进程重启后密钥没了，签名核对不了的锁一律当作没锁，要人重新 `/boogiefv-lock`。

`/boogiefv-lock` 锁定之前先跑一遍验证器查规约空洞（规约在任何输入下都不成立，锁了它之后的 PASS
是空的）：有空洞就拒绝锁定，`/boogiefv-lock --force` 才锁。空洞警告显示在锁定命令、`/boogiefv-status`
和面板里。

### 工具（模型可以调）

| 工具 | 作用 |
|---|---|
| `boogiefv_verify` | 验证并推进状态。没锁不验证，返回 `UNLOCKED` 和 docstring 里的规约行；规约行被改过返回 `SPEC_CHANGED` |
| `boogiefv_deliver` | 交付。自己重跑验证器，非 PASS 返回 `NOT_DELIVERABLE`，状态不变 |
| `boogiefv_stop` | 停下来等人，`reason` 必填 |
| `boogiefv_status` | 只读：查看状态、规约锁是否与当前规约一致、当前规约行和每条的自然语言说明 |

验证器自身的问题（解释器启动不了、文件读不到等）返回 `ERROR`，不计入失败次数。

### 命令（只有人能敲）

文件路径可以省略：作用在模型刚提到的那个文件上（锁定时是它刚请你确认规约的文件）。

| 命令 | 作用 |
|---|---|
| `/boogiefv-lock [文件] [triton\|python\|boogie]` | 确认并锁定规约，打印锁定的规约行，并通知模型接着干（不用再敲一句“继续”） |
| `/boogiefv-unlock [文件]` | 解锁，回到 `draft` |
| `/boogiefv-status [文件]` | 查看状态、失败次数、规约锁是否与当前规约一致、当前规约行和每条的自然语言说明 |

### 强制的部分

- 工具自己核对条件：没锁不验证，交付前重验，失败计数到上限自动 `stopped`。
- `tools/pre-execute` 钩子：名字像写入的工具（bash、write、edit、patch…）且参数里出现 `.lock.json`、`.bfv-state.json` 或 `boogiefv lock|unlock` 时直接拒绝。
- 系统提示里写了流程，让模型知道该怎么做，并要求它给人看规约时每条附一句自然语言说明。

规约内容有没有被改，由 BoogieFV 的规约锁（hash）判定；插件只在验证和交付时让验证器去核对。

## 观测面板

面板是 dsh 右侧栏里的一个标签页：打开右侧栏，在 Start 页点"BoogieFV 闸门"。上面列出带规约的文件——闸门状态、规约锁是否与当前规约一致、规约行和每条的自然语言说明、最近的状态变化；每 3 秒刷新一次，只读，不能锁定或解锁。

- `panel-client.js` 是浏览器端插件，手写成 dsh 的 client 模块格式（`window.__ModuleLoader__.load`），不需要打包器，只依赖 `react`；数据来自同源的 `/boogiefv/api`，和 dsh 界面用同一个登录 Cookie。
- `package.json` 里的 `dsh.client` 声明让 dsh 把 `panel-client.js` 当作 client 模块加载。
- 扫描范围是 dsh 进程的当前目录、配置里的 `roots`、本次运行里模型碰过的文件所在目录。

## 装法

需要 Node ≥ 24.22.3 和 dsh（实验性预览软件，会执行模型生成的命令，按它的说明用最小权限）。

```bash
npm install @deepseek-ai/dsh
ln -s <dsh 安装目录>/node_modules tools/dsh/node_modules   # 插件从这里 import @deepseek-ai/*
```

在 profile 的 `cordis.patch.yml` 里插入（`$DSH_HOME/profiles/<名字>/cordis.patch.yml`）：

```yaml
- insert:
    - id: boogiefv-tool
      name: /path/to/BoogieFV/tools/dsh/boogiefv-tool.ts
      config:
        projectDir: /path/to/BoogieFV
        # python: .venv/bin/python      # 相对 projectDir
        # timeoutMs: 120000             # 一次验证的总时限
        # maxFailures: 5                # 锁定后连续失败多少次自动停下来
        # roots: [/path/to/workspace]   # 观测面板额外扫描的目录
```

## 测试

```bash
node --test tools/dsh/gate.test.ts     # 状态机，不依赖 dsh
node --test tools/dsh/plugin.test.ts   # 工具、命令、钩子接上真验证器，需要 .venv 和 node_modules 链接
```

## 已知限制

- 钩子按工具名和参数文本匹配，是第一道防线：挡的是顺手就干的尝试（`python -m boogiefv lock`、直接改
  `.lock.json`）。刻意混淆（运行时拼出文件名、换工具名）能绕过它；真正的屏障是内存里的状态和签名，
  绕过钩子也改不了闸门的结论。别的名字的写入工具要往 `boogiefv-tool.ts` 的 `MUTATING` 里加。
- 模型和插件以同一个用户身份运行。它读不到插件进程内存里的密钥（默认的 ptrace 限制下），但这不是
  操作系统层面的隔离。
- 进程重启后旧的锁要人重新确认（密钥只在内存里，不落盘——落盘模型就能读）。
- 人可以直接改锁文件和状态文件；改过之后签名对不上，插件不认，要用命令重新锁定。
- 状态文件只是记录，不参与验证结论：交付时看的是验证器当场的 PASS。
