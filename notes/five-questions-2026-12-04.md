# roofline-lint 五问审计（2026-12-04）

- 审计对象：`roofline-lint`，起点 HEAD `72f7b78`，审计后 HEAD `67232a0`（含本次两个修复提交）。
- 题面来源：`.agent-memory/prompts/five-questions.md` + `python3 scripts/five_questions.py prompt --project roofline-lint`（两者正文一致，后者只把落盘路径替换成本文件）。
- 机器护栏状态（必须先读）：`python3 scripts/resource-guard.py --check` → `exit 2`；`--once` 唯一红维度是磁盘（`磁盘 crit: / 已用 95.89% > 95.0% 且只剩 18.9G`），报告自身写明「磁盘 crit：只告警，不熔断 CPU」。CPU/内存/GPU 三维绿。
  - 因此本次**没有跑 GPU、没有装依赖、没有长跑**；所有实测都是单核 `OMP_NUM_THREADS=1 nice -n 15 timeout ≤180` 的亚分钟命令，逐条命令与输出见下文。凡需 GPU 才能得出的结论，本节一律标「做不到」并给理由，不拿推算冒充实测。

---

## 第 1 节 性能还能不能 100×

### 结论先行

**不能，而且"100×"在本项目上没有意义的靶子：这是零依赖的静态计算器（读 HF config → 闭式 roofline → 印报告），不是运行时。** 它的墙钟完全由 CPython 启动主导，跟输入规模无关：

```
$ for a in "--model qwen3-4b --gpu a100-40g --batch 1" \
           "--model qwen3-4b --gpu a100-40g --batch 1000000000" \
           "--model llama-3-70b --gpu h100-sxm --tp 64 --pp 64 --batch 8" \
           "--model qwen3-30b-a3b --gpu l40s --batch 100000" ; do
    /usr/bin/time -f "%e s  %M KB  [$a]" python3 roofline_lint.py $a >/dev/null; done
0.07 s  15668 KB  [--model qwen3-4b --gpu a100-40g --batch 1]
0.06 s  15256 KB  [--model qwen3-4b --gpu a100-40g --batch 1000000000]
0.08 s  15740 KB  [--model llama-3-70b --gpu h100-sxm --tp 64 --pp 64 --batch 8]
0.08 s  15412 KB  [--model qwen3-30b-a3b --gpu l40s --batch 100000]
```

batch 从 1 走到 10 亿、tp/pp 各 64、MoE 30B，墙钟稳定在 0.06–0.08 s、峰值 RSS 15.1–15.7 MB。**输入规模 ×10⁹ 而耗时不变**，说明算法本身已是 O(1) 闭式，剩下的 60–80 ms 是解释器启动 + import。要"100×"只能删掉 Python 启动（改写 C/常驻进程），那是换产品形态、不是优化这个工具。

### 该量的"模型预测 vs 实测"偏差：本项目做不到

题面第 1 条要求"给实测倍数 + 瓶颈、优先量模型预测 vs 实测的偏差"。本项目**零个实测 GPU 数据点**，这不是我没测，是仓库自己划的边界：

- `README.md` 的 Data provenance 表引的全是厂商 datasheet（t4 = 65 TFLOPS / 320 GB/s / 16 GiB …），紧随其后一行明写报告里的吞吐「**不是实测 GPU 利用率**」。
- `PREREG.md` §4 把「预测真实 GPU 利用率」明确排除在范围外。
- `roofline_lint.py` 全仓没有任何 CUDA/torch 调用、没有 `import time` 的性能路径，`grep -n "torch\|cuda\|timeit" roofline_lint.py` 零命中。

**做不到的理由写清楚**：要量「预测 vs 实测」偏差，至少需要一个真实 kernel 的实测 mt/s，而本机 GPU 维度在护栏下禁跑、仓库也没有采样脚本与历史实测 JSON。所以本节只交付下面两件**能当场验**的事。

### 能验的替代项 1：12 个 README 数字逐字复现

用 `python3 roofline_lint.py <README 里的原命令>` 逐条对照 README 的输出块，12 组全部字面一致（权重/KV/AI/ridge/util/ms/tok-s/prefill-AI/batch 上限/气泡比/pp 有效吞吐）。这条说明**报告数字与文档没有漂移**，是本项目"证据优先"的实际体现。

### 能验的替代项 2：一处真口径 bug（本次已修，是本项目最有价值的发现）

`roofline_lint.py:426`（修前）打印「相对同卡只做 TP 的有效吞吐 {pp_speedup}×」，但同一份报告的下一行警告写「比单卡还慢」——两个基准自相矛盾。代数上 `pp_speedup = P·M·(w+k) / ((M+P−1)·(M·w+k))`（`roofline_lint.py:323`）恒等于 `tok_pp / tok_single_card`，**不是**相对同卡纯 TP；相对 TP 要再除以 `P`（TP 用 P 卡把一步摊成 1/P）。

实测（`analyze()` 直接返回，qwen3-4b@a100-80g，B=8）：

```
single     1266.78 tok/s
tp=2       2533.55 tok/s   （2 卡，正好 2×）
pp=2,M=1   1266.78 tok/s   → pp_speedup = 1.000 = vs 单卡(1.000)，而非 vs TP(0.500)
```

后果是可读性事故：`README.md:225` 同一页写 TP 215 tok/s、PP 25 tok/s（比值 0.116），却把 PP 标成「相对同卡纯 TP 0.24×」，**差整整一个 pp 倍**；同页「TP is 8.4× faster」(215/25=8.45) 与 1/0.24=4.2 也自相矛盾。

修法（commit `87c6b09`）：`roofline_lint.py:428` 改成同时印两个基准——「相对单卡（1 GPU）的有效吞吐 X×（= 同卡纯 TP 的 X/pp×）」；`README.md:225,243,247,252` 四处逐字输出块同步改成两个数（0.24→0.12、1.00→0.50、0.75→0.38、1.03→0.52，单卡那一列数值不变）；`eval/cases.jsonl` 的 PP-01 题干从「相对同卡纯 TP」改成「相对单卡」；新增 `test_roofline_lint.py:326` `test_pp_speedup_is_normalised_to_one_card_not_to_same_card_tp`，断言 `pp_speedup == tok_pp/tok_single` 且 `pp_speedup/pp == tok_pp/tok_same_tp`，pp=2/4 全过。

### 吞吐上限：这个工具自己的"瓶颈"在哪

唯一随输入增长的开销是 `_load_hf_config` 的网络/磁盘读 config（`roofline_lint.py:292` 附近的分支），其余全是算术。要说 100× 的真受益点，不是加速计算，而是**把闭式模型接到一次真实 kernel 计时上**，让它输出「预测 vs 实测」的偏差而不是孤立的下界——那是新功能（见待办 T1），不是现有代码的提速。

---

## 第 2 节 能不能删掉一半代码而功能不变

### 结论：做不到（−50% 没有真实收益的删除面）

**先证功能没少（本节的验收口径）**：`python3 -m pytest -q` → `46 passed in 0.08s`；`python3 eval/run_cases.py` → `20/20 cases passed`；`python3 roofline_lint.py --selftest` → `17/17 通过`。任何"删一半"提案必须在保持这三条全绿的前提下成立，本次没有任何提案能过这条线。

真实行数（`wc -l`，基线 `72f7b78` vs 现在）：

```
roofline_lint.py        baseline=761  now=774      （+13：加口径注释、第二个基准、--config fail-closed）
test_roofline_lint.py   baseline=426  now=471      （+45：三个新回归测试）
```

死代码扫描（AST，`defs` 引用次数 ≤1）：

```
函数总数 15；引用次数<=1 的 4 个：[('format_report', 1), ('_load_hf_config', 1), ('_print_list', 1), ('main', 1)]
```

这 4 个全是入口（被 `main()` 调用一次或本身是 `main`），**没有一个是可删的死函数**。也就是说 774 行里没有"删掉不影响功能"的冗余函数——剩下的体积是**数据与知识**，不是重复代码：

- 模型/硬件常量表（6 个模型 + 8 块卡，每条带 provenance URL/datasheet 编号）：删了就删功能（`--model`/`--gpu` 认不出）。
- `selftest()`（`roofline_lint.py:521`，17 条检查）与 `test_roofline_lint.py`（46 条）**重复覆盖同一批常量**（1.21 / 12.23 / 0.1918 / 1.0305 / 147456 / 112 等都在两边出现）。这是唯一像"重复"的地方，但两者是两个功能：`--selftest` 是零依赖自检（`pip install` 之前就能跑、可嵌入别的脚本），单测是 CI 的细粒度回归。删任一方 = 删一个入口，按题面第 2 条属于"删功能凑数"，作废。
- `format_report` 的分支多（可行/不可行/PP/分页/精度对照），每一支对应一个 README 输出块，删支就是删输出。

### 若真要做减法，唯一站得住的形状

把 `selftest` 的 17 条与单测里同名的常量断言合并成一份共享表（表驱动，两边读同一份 expected），预计能去掉 80–120 行重复常量而**不减少任何检查**。这是"去重"不是"删一半"，收益是维护面，不是行数。列入待办 T2，本次未做——因为它跨两个入口，属于架构改动，需要独立一轮验证（`--selftest` + pytest + eval + `--prove-red` 四条门全绿才算数）。

---

## 第 3 节 所有边界与漏洞

枚举方法：①输入域（每个数值参数的 0/负/极大/不整除/越界）②失败注入（`--config` 文件不存在 / 非法 JSON / 缺字段 / 类型错 / 未知 model / 未知 gpu）③资源上限（内存、batch/seq 极大不溢出）④时序/并发（本项目无并发，CLI 单进程；唯一"时序"是 config 读取的 IO 失败）⑤权限（config 文件权限）⑥口径一致性（同一数字在多处出现是否同基准——这一条抓到了本项目的真 bug）。

### 3.1 已实测的输入域（15 个非法输入，全部 fail-closed，✓ 不是漏洞）

```
$ python3 roofline_lint.py --batch 0        → exit 2  --batch 必须为正整数（收到 0）
$ python3 roofline_lint.py --batch -5       → exit 2  --batch 必须为正整数（收到 -5）
$ python3 roofline_lint.py --seq 0          → exit 2  --seq 必须为正整数（收到 0）
$ python3 roofline_lint.py --tp 0           → exit 2  --tp 必须为正整数（收到 0）
$ python3 roofline_lint.py --pp 0           → exit 2  --pp 必须为正整数（收到 0）
$ python3 roofline_lint.py --kv-block 0     → exit 2  --kv-block 必须为正整数（收到 0）
$ python3 roofline_lint.py --micro-batch 0  → exit 2  --micro-batch 必须为正整数（收到 0）
$ python3 roofline_lint.py --model nope     → exit 2  未知模型 'nope'；用 --list 查看，或 --config 指定 config.json
$ python3 roofline_lint.py --gpu nope       → exit 2  未知硬件 'nope'；用 --list 查看
$ python3 roofline_lint.py --precision fp8  → exit 2  （argparse choices 拒绝）
$ python3 roofline_lint.py --kv-precision fp8 → exit 2 （同上）
$ python3 roofline_lint.py --batch 2 --micro-batch 16 → exit 2  --micro-batch(16) 不能大于 --batch(2)
$ python3 roofline_lint.py --pp 1 --micro-batch 4     → exit 2  --micro-batch 只在 --pp > 1 时有意义
$ python3 roofline_lint.py --tp 3 --model qwen3-4b …  → 可跑，但印警告「kv 头数不能被 tp 整除…均分是近似」
$ python3 roofline_lint.py --pp 5 --model qwen3-4b …  → 可跑，但印警告「层数 36 不能被 pp=5 整除…」
```

即：**0 / 负 / 不整除 / 越界 / 未知枚举 全部在参数层拦住**，两个"数学上能算但物理上近似"的配置（tp 不整除 KV 头、pp 不整除层数）没有拒绝而是**印警告**——这是刻意的松边界（近似结果仍然有信息量），判断合理。

极大值不溢出：`--seq 1000000000`、`--batch 1000000000` 都正常出报告（浮点，不 OOM），见第 1 节的计时输出。

### 3.2 本次修掉的两个真漏洞

**(a) `--config` 的三种失败原来是 exit 1 + traceback**（不是漏洞利用，但是契约漏洞：本工具其它非法输入都是 exit 2 + 中文提示，一个路径笔误就把栈甩给用户，脚本里 `set -e` 的调用方也难区分"配置错"和"程序崩"）。

修前：
```
$ python3 roofline_lint.py --config /nope.json     → FileNotFoundError traceback, exit 1
$ python3 roofline_lint.py --config bad.json       → json.JSONDecodeError traceback, exit 1
$ python3 roofline_lint.py --config incomplete.json → KeyError traceback, exit 1
```
修后（`roofline_lint.py:743,745,747,750` 走 `ap.error`）：
```
$ … --config /nope.json       → exit 2  --config 读不到文件 '/nope.json'（路径或权限）
$ … --config bad.json         → exit 2  --config 不是合法 JSON：… （bad.json）
$ … --config incomplete.json  → exit 2  --config 缺字段 'hidden_size'：HF config.json 至少要 …
```
回归测试：`test_roofline_lint.py:439` `test_config_errors_are_refused_not_tracebacks`（临时目录造三种坏 config，断言 `SystemExit` code=2 且 stderr 含 `--config`）。**在旧代码上已实测必红**（`DID NOT RAISE`），不是装饰性断言。

**(b) `read_bytes` 报少了一个 pp 倍**（commit `67232a0`）。`roofline_lint.py:292` 原为 `read_bytes = read_gpu * tp`，pp>1 时只报"每步集群读的 1/pp"：qwen3-4b@a100-40g、B=8、pp=2 → `6438387200.0`，而真实每步集群读 = 权重一次 + KV 一次 = `read_bytes_per_gpu × gpus` = `12876774400.0`。README 的 `step time (floor) = read_bytes / bandwidth` 用的是集群口径，所以这个字段**与文档自相矛盾**。
修后 `read_bytes = read_gpu * gpus`；回归测试 `test_roofline_lint.py:230` 断言 `read_bytes == weights_bytes + kv_needed`（对 tp/pp 任意组合成立），旧代码必红：`6438387200.0 != 12876774400.0`。

### 3.3 查过但**不修**的一条：不可行配置下 `bound`/`util_pct` 仍非空

```
$ python3 roofline_lint.py --model qwen3-4b --gpu rtx-3060m-6g --batch 1 --json
{'runnable': False, 'tok_per_s': None, 'ms_per_token': None,
 'bound': 'memory', 'util_pct': 3.714731875418992, 'ai': 1.209499009437017,
 'read_bytes': 8648915968.0, 'kv_needed': 603979776.0}
```

时间类字段正确地为 `null`（契约要求"装不下不印时间"，`eval/cases.jsonl` 的 DOC-01 就在守这条），但 `bound`/`util_pct`/`ai` 仍是有值——**下游只读 `bound` 就会把"装不下"当成"memory-bound"结论**。不修的理由：改这三字段语义会破坏 JSON schema 的向后兼容（已有消费者按 key 存在性判读），且 `runnable` 已是明确信号。建议的修法是不改老字段、**新增 `verdict` 字段**（`"infeasible" | "memory" | "compute"`），列待办 T3。

### 3.4 其它查过的面

- 并发：无（单进程 CLI，无全局可变状态、无文件写入，重入安全）。`--selftest` 与 `main` 不共享可变全局。
- 权限：`--config` 权限不足走 3.2(a) 的 fail-closed 分支（`OSError`→`ap.error`），已覆盖。
- 溢出：第 1 节的 `batch=1e9` / `seq=1e9` 实测不崩；int4+int4 的 batch 上限 29/30 边界与 README 一致。
- 外部事实：模型参数量/层数/头数与 HF config 的 provenance URL 都在 `--list` 里（`roofline_lint.py:474` 附近的 `_print_list`），8 块 GPU 的 TFLOPS/带宽逐条对 datasheet；本次未逐条复核厂商 PDF（超时预算），标"未复核"，不当作已验证。

---

## 第 4 节 假设无限时间，重审方案

### 最贵的那个决定：把"装不下就拒绝印数字"做成硬契约

`analyze()`（`roofline_lint.py:217`）算出结果后，`format_report`（`:384`）对 `runnable=False` 的配置**一律不印 step time / tok-s**，并用 `eval/cases.jsonl` 的 DOC-01 + `--prove-red` 把它钉成门。这是本仓库最贵的一个结构性决定，代价与收益都很具体：

- **收益**：工具的全部数字都只是**下界**，而它拒绝给出"这个模型在这块卡上能跑多少 token/s"这种最容易被误引用的数。这让它在一堆"roofline 计算器"里唯一可信的点成立——`PREREG.md` 才敢写"不预测真实利用率"。
- **代价**：①不可行配置的用户得不到任何量化提示（只能自己看 `kv_needed` 超了多少）；②它把"部分可行"（比如 batch 上限内可行、超了就不可行）变成一个二值判决，中间地带（`util_pct=3.7%` 但装不下）反而没有语言描述；③`bound`/`util_pct` 残留非空（3.3）正是这个二值判决的**裂缝**。
- **回滚点**：只有一处——`format_report` 里的 `runnable` 闸门 + `--prove-red` 的两条注入断言。回滚=允许在不可行配置下印"至少需要 X GiB、超出 Y GiB"的**诊断行**（不印时间），风险可控，且不动 JSON schema。
- **迁移成本**：加诊断行 ≈ 30 行 + 2 条测试 + README 一处说明；`--prove-red` 要补一条反证（"注入诊断行缺失必须变红"），否则新分支是装饰。

结论：**这个决定值得保留**（题面第 4 条要求区分"真该改"与"只是更优雅"——这条属于真该保留），要改的只是它的裂缝（3.3 的 `verdict` 字段 + 诊断行）。

### 次贵的决定：零依赖 + 单文件

单文件 774 行、零第三方依赖，是可分发性的核心（`python3 roofline_lint.py` 直接跑，任何 CI/容器里都能当 gate 用）。代价：常量表、selftest、CLI、格式化全挤在一个文件里，774 行已到"单屏之外"的规模。**回滚点=拆分边界本身**（`analyze`/`format_report`/`selftest` 已经是天然模块缝），迁移成本低（拆成 4 个模块 + `__main__`），但会失去"单文件可 curl 下来就跑"的性质——这是**更优雅但不是真该改**，不采纳。

---

## 第 5 节 顶级工程师会怎么打磨

只列有判据的差距（现状证据 → 改法 → 验证）：

1. **README 的 12 个输出块靠手抄**。现状：本次改口径要手改 4 处（`README.md:225,243,247,252`），零漂移是靠人肉对照。改法：把 README 输出块改成由 `eval/run_cases.py` 生成的片段（`--emit-readme`），CI 里 `git diff --exit-code README.md`。验证：故意改一个常量，README 必须变红。判据明确，成本约 40 行。
2. **`selftest` 与单测常量重复**（第 2 节）。改法：共享一份 `EXPECTED` 表驱动。验证：`--selftest` 17/17 + pytest 46 passed + `--prove-red` 2 条仍红。
3. **`--json` 缺 `verdict`**（3.3）。改法：新增字段不破坏老字段。验证：老消费者脚本（`eval/run_cases.py`）不改一行仍 20/20。
4. **`--prove-red` 只覆盖 2 条断言**。现状：`roofline_lint.py:713` 的注入门只证明"两条口径断言会红"。改法：给 `read_bytes`（本节 3.2）与 `pp_speedup`（第 1 节）各加一条注入。验证：`--prove-red` 从 2 条变 4 条全红，正常运行时仍 17/17。
5. **厂商 datasheet 未自动化核验**。现状：8 块 GPU 的 TFLOPS/带宽是硬编码 + 注释里的 datasheet 编号，本次未复核 PDF。改法：把 datasheet 数字登记进 `research_ledger`（key+value+source+anchor），改稿/改常量时 `research_ledger verify`。验证：手改一个值必须报不一致。这条与工作区的证据链纪律直接接得上。

---

## 待办

| # | 事项 | 判据（怎么算做完） | 状态 |
|---|------|------------------|------|
| T1 | 把闭式模型接一次真实 kernel 计时，输出「预测 vs 实测」偏差列 | 有一个实测 JSON（GPU）+ 报告里出现偏差列；护栏下不可做，需 GPU 窗口 | 未做（护栏禁 GPU） |
| T2 | 合并 `selftest` 与单测的重复常量（表驱动） | `--selftest` 17/17 + `pytest` 全绿 + eval 20/20 同时成立，行数下降 | 未做（架构改动，需独立一轮） |
| T3 | `--json` 新增 `verdict` 字段（`infeasible`/`memory`/`compute`），不动老字段 | `eval/run_cases.py` 零改动仍 20/20；新字段在不可行配置上为 `infeasible` | 未做 |
| T4 | README 输出块由 `eval/run_cases.py --emit-readme` 生成 + CI `git diff --exit-code` | 手改一个常量 → CI 红 | 未做 |
| T5 | `--prove-red` 补 `read_bytes`、`pp_speedup` 两条注入 | `--prove-red` 4 条全红、正常运行 17/17 | 未做 |
| T6 | 8 块 GPU 的 datasheet 数字进 `research_ledger` | `research_ledger verify` 干净；手改一个值报不一致 | 未做 |

### 五条裁决

| 条 | 裁决 | 理由（带证据） |
|----|------|----------------|
| ① 100× | **不采纳**（无靶子） | 墙钟被 CPython 启动主导：batch 1→1e9 都是 0.06–0.08 s（第 1 节命令原文）；零实测 GPU 数据点，PREREG §4 已排除该范围。真受益点是 T1（接口真实计时），不是提速。 |
| ② 删一半 | **不采纳** | 774 行里死函数 0 个（AST 扫描原文）；体积是常量表/知识 + 双入口自检，删即删功能。可行的只是 T2 去重（估 80–120 行，不减检查）。 |
| ③ 边界与漏洞 | **采纳（已修 2 项）** | 修了 `read_bytes` 少一个 pp 倍（`67232a0`）与 `--config` traceback→fail-closed（`67232a0`）；15 个非法输入实测全部 exit 2；留 1 条不修（`verdict`，`3.3`）并给修法。 |
| ④ 无限时间重审 | **采纳（结论：保留原决定）** | 最贵决定「装不下不印数」的收益/代价/回滚点写在第 4 节；回滚点单点、迁移 ~30 行；只补裂缝（T3）。 |
| ⑤ 顶级工程师打磨 | **采纳（列 5 条，未实施）** | 每条带现状证据 + 改法 + 验证判据（README 生成式、常量去重、`verdict`、`--prove-red` 扩容、datasheet 进台账）。 |

**一句话总结**：这个项目已经"算得对"，它的问题全在**同一数字在多处的基准一致性**上——本次抓到并修掉了 2 个（PP 有效吞吐基准、`read_bytes` 少一个 pp 倍），剩下的打磨都围绕"让文档/JSON/测试三者不可能再各自漂移"。

---

### 本次验证输出（逐字）

```
$ OMP_NUM_THREADS=1 nice -n 15 timeout 180 python3 -m pytest -q
..............................................                           [100%]
46 passed in 0.08s

$ OMP_NUM_THREADS=1 nice -n 15 timeout 180 python3 eval/run_cases.py
[PASS] DOC-01 doc/口径声明: 装不下的配置，一律不印时间/吞吐
20/20 cases passed

$ OMP_NUM_THREADS=1 nice -n 15 timeout 120 python3 roofline_lint.py --selftest
selftest: 17/17 通过
```

提交：`87c6b09`（PP 有效吞吐基准 bug + README/cases/测试同步）、`67232a0`（`read_bytes` 集群口径 + `--config` fail-closed，含两条必红回归测试）。未 push（按题面禁止）。
