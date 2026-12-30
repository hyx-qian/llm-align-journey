# Qwen2.5-1.5B 工具集成推理（TIR）：工具必要性路由与成本感知 RL

> 关键词：工具集成推理（TIR）· 工具必要性路由 · 过度调用（over-calling）· 冷启动 SFT · 多教师离线蒸馏（TIR-SFT）· 分组相对策略优化（GRPO）· 分段信用分配
> 分支说明：本分支 `agent-rl-tir` 是多轮工具 Agent 项目（SFT：冷启动 → 路由 → 多教师离线蒸馏；RL：replay 锚 + 合成护栏 → 路由优先 + 反事实信用）；`main` 分支保留单轮 RLVR（GSM8K）项目。
> 数据格式：[`src/agent_rl/data/README_数据索引.md`](src/agent_rl/data/README_数据索引.md) ｜ 阶段结果：[`RESULTS_v16_SFT.md`](src/agent_rl/results/RESULTS_v16_SFT.md) · [`RESULTS_v17_SFT2.md`](src/agent_rl/results/RESULTS_v17_SFT2.md) · [`RESULTS_v18_v7_credit.md`](src/agent_rl/results/RESULTS_v18_v7_credit.md) ｜ 显著性/误差分析：[`P0_ANALYSIS.md`](src/agent_rl/results/P0_ANALYSIS.md) ｜ 代码索引：[`src/agent_rl/README_代码索引.md`](src/agent_rl/README_代码索引.md)

## TL;DR

- **问题**：给 Qwen2.5-1.5B-Instruct 加一个 Python 工具（full-python 沙箱，含 sympy/numpy），冷启动 SFT 能把合成算术题从 0% 拉到 **100%** —— 但它**凡同格式题必调工具**：同格式 easy-arith（心算 EM 已 100%）上调用率仍有 **98%**，而 R0（答案正确性）奖励对这种题给不出“不调”的信号；同时在自然应用题（GSM/L13）上它**不会用工具**（弱题探针里强制工具反而不如不给工具）。
- **方法**：构造 TIR 测试床（工具必需的 `arith_chain` 题 + 同格式 `easy/mid/hard` 难度梯）→ 同格式心算负样本教“该不该调” → **多教师离线蒸馏（TIR-SFT）**教“怎么在应用题上用工具 + 保持推理”：7B-Instruct + few-shot 文档出工具轨迹、Qwen2.5-Math-7B 出 mental CoT、合成 T2e 守路由 → 最后在同一测试床上做 **cost-aware GRPO**（`r' = r − λ·calls`）对照 R0-GRPO（进行中）。
- **SFT 阶段结论（已完成）**：
  1. 同格式 easy 负样本 → easy call **98% → 0%**（EM 100%）、arith/hard 100%、mid 纯心算 89–93%；代价是跨域回落（GSM 64 / L45 62 / L13 75）。
  2. **多教师离线蒸馏（A3，3089 ep）** 把代价补回来并让工具在 GSM 上有益：**gsm500 72.0**（`calls≥1` EM 75.2 > `calls=0` 70.7）、**l13 75.5**、**l45 62.5**、mid 91.5（不调）、**easy 100 / 0% 调用**、arith/hard 100%。
  3. AIME：教师上限 ~25%、1.5B 0–2.4% → 不进 SFT/RL/评测。
- **RL 阶段结论（v5–v7，7 域 1700 题贪心评测）**：
  1. A3 起点 83.47 → **rl5_r0 84.59（当前最佳；gsm 73.2 / l13 81.0 / l45 63.0 / mid 92.0 / hard·easy·arith 100）**；v4 的 replay 锚 + 合成护栏修复了 v3 的合成域遗忘（v3 71.88 → v4 83.5+）。
  2. 路由（route-first，clean 强制分支标签 1700 题：should_tool 681 / should_mental 326 / neutral 693）：A3 起点 should_tool 调用 69% / should_mental 误调 18.7% / rAcc 73.2；rl7a（route-first + 分段信用）should_tool 81% / should_mental 54.6% / rAcc 69.2；route_start 68.3；rl7b 74.6。
  3. 误调根因是 route-SFT 标签：标签=「教师是否调用」（mixA3 tool 61.3%，gsm 67.6%），不是「该不该调」；自检另发现决策梯度被 n_tok 稀释 ~30×、强制分支 route token 被掩码、`exec_ok` 空转 → v7b 修复（`--seg-norm --w-dec 0.3 --cf-route --call-q grounded --cons-penalty 0.05`）。
  4. **v7b 结果**：rAcc **74.6**（全场最高）、should_mental 误调 54.6%→**12.0%**、should_tool 68.1%、总 EM 83.12；但学到的是域级门控（应用题→mental、合成算术→tool；mid 全 route=tool 仅 23% 真调用、EM 85.5），EM 未超 rl5。

## 0. 版本演进（每一步由上一步暴露的问题驱动）

| 版本 | 做了什么 | 关键数字 | 暴露的问题 → 下一步 |
|---|---|---|---|
| v11–v12（前期探索，不主推） | 工具生态演化（sympy / z3、calc / python） | 工具可被心算替代（L13 Δ≈0） | 工具“必要性”不可控 → 要一个可标定必要性的测试床 |
| v13 | 数据配比 3 seeds × 扩池 | 配比 0 效应（p≥0.25）；撤回“倒 U 甜点”；AIME42 0–2.4% 无检验力 | 换更强的工具必需题族 + 统一工具协议 |
| v14 | full-python 沙箱（sympy/numpy）+ 合成题三族探针 | arith_chain none 0 → forced 49% PASS；enum 0.06 FAIL；lin 心算 79% 非必需 | 只留 arith_chain 族 → 造冷启动 SFT 数据 |
| v15 | 冷启动三臂 SFT（T1/T2/T3，789 ep） | arith test 0% → 97–100%；T1 遗忘；T2/T3 保持但 easy call 98% | 暴露“过度调用”（同格式 easy 也调 98%）→ 需要负样本学路由 |
| v16 | 同格式 easy 心算负样本（T2e/T3e） | easy call 98% → 0%、EM 100%、mid 心算 89–93%；跨域 −4pp | 路由学会但跨域回落、GSM 白调；边界探针：自然域弱题上工具不赚 |
| v17 | 多教师离线蒸馏（TIR-SFT）：7B+fs 工具轨迹 + Math-7B mental + T2e → A3 3089 ep | gsm 72.0（+9.8；calls≥1 75.2 > calls=0 70.7）、l13 75.5、l45 62.5、easy 0% 调用 | 进入 RL：A3 起点 + frontier pool（700 题）+ cost-aware GRPO（进行中） |
| RL v3–v5 | `grpo_multiturn` + replay 锚 + 合成护栏 + batched logp | v3 71.88 → v4 83.5 → **rl5 84.59** | 采样变长 OOM → 长轨迹压力测试/ckpt；TV 负结果 |
| RL v6（TV） | 路由 TV 奖励（Δq 探针） | 84.47（无增益） | Δq 与自然行为矛盾、信号弱 → 改 route-first 显式路由 |
| RL v7a（route-first） | 显式 `<route>` + 混合组 4/2/2 + 分段信用 | 83.94；should_tool 80.6 / should_mental 54.6 / rAcc 69.2 | 决策梯度稀释 ~30×、强制 route 掩码、exec_ok 空转 → v7b 修复 |
| RL v7b（信用修复） | seg-norm + cf-route + grounded + cons | 83.12；should_tool 68.1 / should_mental 12.0 / rAcc **74.6** | 误调修好但退化为域级门控、EM 未超 rl5 |

> 每条都对应可追溯文件：`LOG.md`（本地日志）、`RESULTS_v16_SFT.md`（v14–v16）、`RESULTS_v17_SFT2.md`（v17）、`results/*_stats.json`（采样统计）。

## 1. 任务与测试床

**工具协议（V3 = full-python）**：`code_runner(CODE)`，白名单 `math,re,statistics,itertools,fractions,decimal,collections` + `sympy,numpy`，timeout 8s / mem 1536MB；工具文档 `math_py_full`（约 350 token）；调用格式 `<tool_call>...</tool_call>`，结果回填 `<tool_result>...</tool_result>`，`MAX_TURNS=4`，答案契约 `\boxed{}`。
教师采样时另用 `math_py_full_fs`（= `math_py_full` + 一段完整 `<tool_call>` worked example），只影响采样、不进 SFT 的 system prompt。

**题池（`data/tooltasks_v3/`，seed 固定，`ref_code` 可执行校验 gold）**：

| 集合 | 数量 | 说明 |
|---|---|---|
| `train` / `dev` / `test` / `probe_60`（arith_chain） | 800 / 200 / 200 / 20 | 6 位×4 位混合四则，**工具必需**（1.5B 心算 0%） |
| `easy_train800` / `easy_test200_strict` | 800 / 200 | 同格式、心算可做（2 位×1 位 + 2 位），strict 集与 train 0 重叠 |
| `mid_test200` / `hard_test200` | 200 / 200 | 3 位×2 位 / 同 arith 模板 |
| `gsm8k_test500`；`mental_gsm500`、`mental_l13_500` | 500 / 500 / 500 | 保持评测 / （v15）心算采样题池 |
| `math/eval`：`math_L13_iid_test_200`、`math_L13_holdout`(Precalc)、`math_L45` | 200 / 200 / 200 | 保持评测（MATH L1-3 / L4-5；L45 取前 200，与 train 0 重叠） |

## 2. 阶段一：冷启动 SFT 三臂（v15）

**数据管线**：`train.jsonl` 800 题 × forced 模式 G=8（6400 条）→ 过滤 `em=1 & calls≥1 & bridge_ok=1` → **789/800 题**有效工具轨迹；GSM500+MATH-L13 500 × natural G=8（8000 条）→ 过滤 `em=1 & calls=0` → **920/1000 题**有效心算轨迹；两池题不重叠。三臂各 **789 episodes**（system 统一 `math_py_full`，工具轮 `role=user` 包 `<tool_result>`，`assistant_only_loss`）：
**T1** = 789 工具（100%）；**T2** = 394 工具 + 395 跨域心算（GSM/L13）；**T3** = 263 工具 + 526 跨域心算。

| 模型（seed 101/202） | arith test tool-on EM | call% | none EM | Δ_Tool |
|---|---|---|---|---|
| base 1.5B | 0–1% | 2 | 0% | — |
| T1（100% 工具） | 100 / 100 | 100 | 0 | +100pp |
| T2（50% 工具） | 100 / 100 | 100 | 0 | +100pp |
| T3（33% 工具） | 97.0 / 100 | 97 / 100 | 0 | +97~100pp |

**保持 / 路由（EM% / call%）** —— T1 灾难遗忘，T2/T3 保持：

| 模型 | gsm500 | L13 IID | Precalc | L45 | easy-arith |
|---|---|---|---|---|---|
| s101 基线（v13 检查点） | 68.4 / 25 | 79.5 / 11 | 65.5 / 13 | 65.5 / 4 | 99.0 / 98 |
| T1 全工具 | 66.8 / 61 | 63.5 / 42 | 60.5 / 41 | 53.5 / 24 | 100 / 17 |
| T2 均值 | 75.5 / 9.5 | 80.0 / 6.5 | 68.0 / 9 | 66.8 / 2 | 100 / **98** |
| T3 均值 | 72.8 / 9.5 | 81.5 / 5 | 69.8 / 9 | 66.8 / 3.5 | 100 / **98** |

→ **发现“过度调用”**：同格式 easy 题上 98% 调用（EM 100%）→ R0 reward 组内无方差，RL 学不到“不调”。因此需要同格式负样本（阶段二）。

## 3. 阶段二：同格式心算负样本（v16 Gate1）—— SFT 学会“该不该调”

**数据**：`easy_train800` 用 **none 模式** G=8 采样（6400 条）→ 过滤 `em=1` → **788/800 题**有效同格式心算轨迹（`manifest_gate1.json`）。
**臂**：**T2e** = 394 工具 + 395 easy 心算；**T3e** = 263 工具 + 526 easy 心算（与 T2/T3 只差“心算负样本来源”这一变量）。

**主结果（200 题/套，greedy，doc=`math_py_full`；EM% / call%）**

| 模型 | arith | easy | mid | hard | L13 IID |
|---|---|---|---|---|---|
| T2e s101 | 100 / 100 | **100 / 0** | 90.5 / 0 | 100 / 100 | 71.5 / 8.5 |
| T2e s202 | 100 / 100 | **100 / 0** | 93.0 / 0 | 100 / 100 | 78.0 / 10.5 |
| T3e s101 | 100 / 100 | **100 / 0** | 89.0 / 0 | 100 / 100 | 75.5 / 12.0 |
| T3e s202 | 100 / 100 | **100 / 0** | 90.5 / 0 | 100 / 100 | 75.0 / 7.5 |

**判据核对**：`call(easy)≤30%` → **0%** ✓；`EM(easy)≥95%` → **100%** ✓；`hard EM≥50%` → **100%** ✓。

**保持补测（`run_v16_retention.sh`；EM% / call%）—— 如实记录的代价**

| 模型 | gsm500 | Precalc | L45 | L13 IID | arith-none |
|---|---|---|---|---|---|
| T2e 均值（2 seed） | 64.0 / 25.5 | 67.3 / 14 | 62.3 / 6.3 | 74.8 / 9.5 | 0.0 / 0 |
| T3e 均值（2 seed） | 65.4 / 23 | 65.0 / 13.5 | 60.5 / 6.8 | 75.3 / 9.8 | 0.0 / 0 |
| 参考：s101 基线 | 68.4 / 25 | 65.5 / 13 | 65.5 / 4 | 79.5 / 11 | — |
| 参考：T2（v15 跨域心算） | 75.5 / 9.5 | 68.0 / 9 | 66.8 / 2 | 80.0 / 6.5 | — |

- **路由学会了**：同格式 easy 不调（0%）、hard/arith 必调且全对；`mid`（3 位×2 位）也是纯心算（call 0，EM 89–93%）→ 模型学到的阈值落在 mid 与 hard 之间。
- **代价**：跨域回落到 base 附近；GSM/Pre 上仍有 12–30% 的“白调”（`calls≥1` EM 52.9 < `calls=0` 64.6）。

## 4. 阶段三：多教师离线蒸馏（TIR-SFT）—— 把工具能力教进应用题域

### 4.1 边界探针（152 道弱题：GSM 55 + L13 97，natural pass@8 ≤2/8；doc=`math_py_full`）

| 模型 | none | natural | forced |
|---|---|---|---|
| 1.5B | **21.5** | 11.4 | 16.7 |
| 7B-Instruct | **53.1** | 42.6 | 29.4 |

不给工具最好、给工具文档反而 −10pp；→ 1.5B 在应用题域“不会用工具”，需要教师蒸馏。

### 4.2 教师探针（100 题，G=4）

| 教师 | 文档 | none EM | natural EM / call% | forced EM / call% | valid_traj% |
|---|---|---|---|---|---|
| 7B-Instruct | `math_py_full` | 73.0 | 42.5 / 29.8 | 56.0 / 64.2 | 19.2 |
| **7B-Instruct** | **`math_py_full_fs`**（few-shot） | 73.0 | **84.8 / 61.5** | — | **55.2** |
| Math-7B-Instruct | `math_py_full` | 70.2 | 68.5 / **0** | 59.2 / **0** | 0 |
| 32B-Instruct-AWQ | `math_py_full_fs` | 74.0 | 44.8 / 41.2 | — | 37.0 |

**7B + few-shot 可用**（EM 42.5→84.8、valid 19.2→55.2）；Math-7B 只写自己的 python 块（call=0，可当纯文本 mental 教师）；32B-AWQ 写裸 `code_runner(...)`（需容错解析器）。

### 4.3 数据与臂

- **R1 TIR**（7B+fs，GSM500+L13 500×G4）→ 有效题 **503**（GSM 344 / L13 159）
- **R2 TIR**（7B+fs，GSM2000+L13 1100+L45 1599×G4）→ 有效题 **1937**
- **Math-7B mental**（none，GSM1000+L13 500×G2）→ 有效 1416（去重后 1122）
- **A1** = TIR_r1 503（TIR-only）；**A2** = T2e 789 + TIR_r1 503 = 1292；**A3（主）** = T2e 789 + TIR_r2 1500 + Math-7B mental 800 = **3089**（工具占比 ~61%）

### 4.4 结果（greedy，doc=`math_py_full`；EM% / call%）

| 测试集 | T2e | A1（TIR-only） | A2（小 mix） | **A3（大 mix）** |
|---|---|---|---|---|
| gsm500 | 62.2 / 20.8 | 69.2 / 89.2 | 64.6 / 91.0 | **72.0 / 29.8** |
| l13 IID | 71.5 / 8.5 | 62.5 / 68.0 | 66.5 / 57.5 | **75.5 / 23.5** |
| l45 | 65.5 / 5.5 | 46.0 / 45.0 | 47.0 / 40.5 | **62.5 / 9.0** |
| mid | 90.5 / 0 | 100 / 100 | 91.5 / 0 | 91.5 / 0 |
| hard | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| easy (strict) | 100 / 0 | 100 / 100 | 100 / 0.5 | **100 / 0.0** |
| arith test | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

- **A1**：GSM 62.2→**69.2（+7.0）**，`calls≥1` EM 69.7 ≥ `calls=0` 64.8（工具变有益）；但 easy 100% 调用、mid 也调用（路由丢）、L45 46。
- **A2**：路由回来（easy 0.5%），但 GSM 仅 +2.4、L45 47。
- **A3**：**两全** —— GSM **72.0（+9.8）**、L13 **75.5**、L45 **62.5**、easy **0% 调用**、mid 心算 91.5、arith/hard 100%。
- **AIME 弃用**：教师探针 7B 19.2 / Math-7B 26.0 / 32B 24.9，1.5B 评测 0–2.4% → 不进 SFT/RL、不做评测。

### 4.5 frontier 测量与 RL 池（A3，natural G8，1700 题）

| 源 | EM% | call% | pass@8=0 | 1–7/8（可入 RL） | 8/8 |
|---|---|---|---|---|---|
| gsm_train 500 | 72.8 | 57.1 | 21 | **323** | 156 |
| l13_train 500 | 65.5 | 33.5 | 47 | **329** | 124 |
| l45_train 500 | 35.0 | 19.6 | 191 | **279** | 30 |
| mid 200（仅参考） | 80.7 | 16.9 | 1 | 135 | 64 |

**RL pool r1**：700 题（gsm/l13/l45 frontier 各 150 + easy 锚点 150 + arith 锚点 100；打乱；`seen` 39%）。详见 `RESULTS_v17_SFT2.md` §6–7。

## 5. 关键发现（SFT 阶段）

1. **小模型也能学会工具必要性路由**：同格式 easy 负样本把 easy 调用率从 98% 打到 0%，不损工具必需题。
2. **负样本的“格式”比“难度”更关键**：跨域心算教不会“同格式 easy 不调”，只有同格式心算负样本才生效。
3. **路由是“学”出来的，工具能力也要“教”**：不给/只给工具文档，1.5B 在 GSM/L13 上反而更差；先离线教师蒸馏（TIR-SFT）才让 `calls≥1` 的 EM 超过 `calls=0`。
4. **混合配比决定是否“两全”**：只蒸 TIR（A1）→ 路由丢；小 mix（A2）→ GSM 涨不够；TIR 1500 + Math-7B mental 800 + T2e 789（A3）→ GSM +9.8 且 easy 仍 0% 调用。
5. **教师协议合规是瓶颈，不是参数量**：7B 加一段 few-shot 文本协议示例就可用（valid 19→55%），32B-AWQ 反而不写标签；Math-7B 只做 mental 教师。
6. 工具必要性存在中间梯队：`mid` 心算 89–93%；AIME 对 1.5B 无信号（教师上限也仅 ~25%）。

## 6. RL 阶段（v3–v7：replay 锚 → 路由信用）

**设置**：起点 A3（`exp/a3_tir_s101/final`），池 `pool_r5.jsonl`（1600 题：难度配额 + 护栏，见 §4.5），7 套评测同 SFT（gsm500 / l13 / l45 / mid / hard / easy / arith），贪心解码，同一协议。

| 实验臂 | 训练要点 | 7 域总 EM | gsm500 | l13 | l45 | mid |
|---|---|---|---|---|---|---|
| base 1.5B（exp/qwen1.5b_untied） | 无 SFT（同一 math_py_full 协议） | 38.53 | 60.8 | 77.0 | 63.5 | 21.5 |
| A3 s101（起点） | 多教师离线蒸馏 | 83.47 | 72.0 | 75.5 | 62.5 | 91.5 |
| A3 s202 | 同配方换 seed | 84.41 | 73.2 | 77.0 | 66.5 | 91.0 |
| rl3 r0 / cost | GRPO 首轮（无 replay） | 71.88 / 76.24 | 合成域遗忘（hard 37.5–58.5, arith 61.5） | — | — | — |
| rl4_r0_replay | SFT 锚 replay（w=0.3）+ 合成护栏 | 83.35 | — | — | — | — |
| rl4_cost_replay | 同上 + 调用成本 λ | 83.53 | 71.0 | 80.5 | 62.0 | 90.0 |
| **rl5_r0** | replay w=0.2 + 难度配额池 | **84.59** | 73.2 | **81.0** | 63.0 | **92.0** |
| rl6_tv | + TV 路由奖励（Δq 探针） | 84.47 | 73.0 | 78.5 | 65.0 | 92.0 |
| rl7a | route-first SFT 起点 + 混合组（4 自然/2 强制 tool/2 强制 mental）+ 四段信用 | 83.94 | 73.4 | 76.5 | 63.5 | 90.0 |
| rl7b | v7a + 分段归一/反事实 route 信用/grounded/一致性惩罚 | 83.12 | 72.2 | 76.5 | 64.0 | 85.5 |
| route_start | route-first SFT 起点（7 域全测） | 83.94 | 72.4 | 77.0 | 63.0 | 92.5 |

硬域（hard / easy / arith）除 rl3 崩外全部 100；rl3 的合成域遗忘由 v4 replay 锚 + 合成护栏修复（v3→v4 总 EM +11.6pp）。

**显式路由（v7a，clean 标签 = A3 强制分支 G=4 的 Δ=vt−vm，`|Δ|≥0.25`；1700 题：should_tool 681 / should_mental 326 / neutral 693）**：

| 臂 | 总 EM | should_tool 调用 | should_mental 误调 | rAcc | F1 |
|---|---|---|---|---|---|
| A3s101 | 83.5 | 69.3% | 18.7% | 73.2 | 77.8 |
| rl5_r0 | 84.6 | 69.3% | 16.6% | 73.9 | 78.2 |
| route_start | 83.9 | 81.5% | 59.2% | 68.3 | 77.7 |
| rl7a | 83.9 | 80.6% | 54.6% | 69.2 | 78.0 |
| rl7b | 83.1 | 68.1% | 12.0% | 74.6 | 78.4 |

- 误调率跳变在 route-SFT（教师行为标签，mixA3 tool 61.3%；gsm 67.6%），不是 RL 信用代码；实际误调（calls>0）：route_start 33.7% → rl7a 29% → rl7b 6%（A3 18.7% / rl5 16.6%）。
- 自检发现三个设计级问题（非崩溃 bug）：① route 段 7 token / 轨迹 ~235 token → 决策梯度被 n_tok 稀释 ~30×；② 强制分支 route token 被掩码 → 决策梯度只来自自然采样（SFT 先验下 mental 正样本稀缺）；③ `exec_ok` 仅 6% 为 0 → 调用内容信用空转。
- **v7b 修复**（`grpo_route.py`：`--seg-norm --w-dec 0.3 --cf-route --call-q grounded --cons-penalty 0.05`，默认参数保持 v7a）：分段归一 + 反事实 route 信用 + grounded 调用质量 + 路由一致性惩罚。结果：rAcc 74.6（最高），should_mental 误调 12.0%（实际 calls 6%），但 should_tool 68.1%、mid EM 85.5；学到域级门控而非逐题判断（gsm/l13/l45 route=mental 94–99%，mid/easy/hard/arith route=tool 100%；mid 仅 23% 真调用）。

详见 [`RESULTS_v18_v7_credit.md`](src/agent_rl/results/RESULTS_v18_v7_credit.md)、显著性/误差分析 [`P0_ANALYSIS.md`](src/agent_rl/results/P0_ANALYSIS.md)。

## 7. 仓库结构

```
├── README.md                     # 本文件（agent-rl-tir 分支）
├── ENVIRONMENT.md / requirements.txt   # 双环境（align 训练 / align-eval 评测）与依赖
├── results/                      # （main 分支沿用的 GSM8K 单轮项目结果）
└── src/
    ├── agent_rl/                 # ★ 本项目全部代码（索引：src/agent_rl/README_代码索引.md）
    │   ├── env_tool_python.py / env_tool_doc.py（math_py_full / math_py_full_fs）/ env_rollout.py / env_reward.py
    │   ├── gen_tool_tasks.py / gen_gate1.py / sample_modes.py
    │   ├── build_sft_data.py / build_gate1_sft.py / train_sft.py / eval_doc_baseline.py
    │   ├── grpo_multiturn.py / tool_rewards.py / build_rl_mixed_pool.py
    │   ├── grpo_route.py / route_probe.py / route_sft.py / route_report.py / routing_report.py / flip_analysis.py
    │   ├── build_probe_sets.py / make_delta_q.py / build_route_data_start.py / build_route_data.py
    │   ├── p0_analysis.py                              # P0-2 显著性/误差/长度/pass@k 分析
    │   ├── lora_resolve.py / math_em.py / reward_ledger.py / compute_metrics.py / summarize_results.py / raft_select.py
    │   ├── data/README_数据索引.md                # 数据格式与构建
    │   ├── results/RESULTS_v16_SFT.md             # 阶段一/二详细结果
    │   ├── results/RESULTS_v17_SFT2.md            # 阶段三（多教师离线蒸馏）详细结果 + RL 池
    │   ├── results/RESULTS_v18_v7_credit.md       # RL v3–v7 结果、路由诊断、v7b 信用修复
    │   ├── results/P0_ANALYSIS.md                 # McNemar / 误差类型 / CoT 长度 / pass@k
    │   ├── results/*.json                         # 采样/探针统计（可追溯）
    │   └── run_v1*.sh                             # 实验链示例（PY=${PY:-python}，相对路径）
    └── (W1–W4 单轮 GSM8K 的脚本仍保留在 src/ 顶层，见 main 分支说明)
```

## 8. 快速复现

```bash
conda activate align                       # 环境见 ENVIRONMENT.md
cd src/agent_rl
# 0) 造题
python gen_tool_tasks.py --families arith_chain        # train/dev/test/probe_60
python gen_gate1.py                                    # easy_train800 / easy/mid/hard_test200
# 1) 阶段二：T2e（同格式心算负样本）
python sample_modes.py --model exp/v13s_l45only_s101/final --data data/tooltasks_v3/easy_train800.jsonl --modes none --g 8 --temp 0.9 --doc math_py_full --out data/tooltasks_v3/traj_easy_none_s101_g8.jsonl
python build_gate1_sft.py && python train_sft.py --data data/sft_v16/T2e.jsonl --model exp/qwen1.5b_untied --out exp/v16_T2e_s101 --epochs 1 --batch 2 --grad-accum 4 --seed 101
# 2) 阶段三：多教师离线蒸馏（A3）
python sample_modes.py --model /home/huyx/models/qwen2.5-7b-instruct --data data/rl_v16/tir_pool_r2.jsonl --modes natural --doc math_py_full_fs --g 4 --temp 0.9 --out data/rl_v16/traj_tir_7bfs_r2.jsonl
python build_sft_data.py --tool-traj data/rl_v16/traj_tir_7bfs_r2.jsonl --doc math_py_full --out-dir data/sft_tir_r2 --total-cap 4000
python train_sft.py --data data/sft_tir_r2/mixA3.jsonl --model exp/qwen1.5b_untied --out exp/a3_tir_s101 --epochs 1 --batch 2 --grad-accum 4 --seed 101
# 3) 评测（greedy；tool-on）
python eval_doc_baseline.py --model exp/a3_tir_s101/final --doc math_py_full --data data/tooltasks_v3/gsm8k_test500.jsonl --n 500 --gpu-mem 0.65 --out results/tir_a3_gsm500.jsonl
```
完整数据构造见 `data/README_数据索引.md` 与 `RESULTS_v17_SFT2.md`；结果汇总 `python summarize_results.py results 'tir_a3_*.jsonl'`。

## 9. 环境

两条硬约定：(1) **训练/评测双环境分离**（`align`：torch 2.11+cu128 / transformers 5.16.1 / TRL 1.12 / peft 0.20 / vLLM 0.20.1；`align-eval`：transformers 4.57.6 / vLLM 0.20.1）；(2) 评测全程 **greedy** + 同一 `--doc` 协议。详见 `ENVIRONMENT.md`、`requirements.txt`。

## 10. 前期工作（`main` 分支，单轮 RLVR / GSM8K）

同一仓库的 `main` 分支是第一阶段工作：Qwen2.5-1.5B-Instruct 在 GSM8K 上的单轮后训练，最终链为 **base 70.89 → naive SFT 60.35 → RFT 74.68 → teacher-RFT（离线蒸馏/TSFT）75.29 → strict GKD（reverse KL）76.72 → GRPO from GKD 77.10**（同一评测协议：test 1319、贪心、`\boxed{}` 严格判分），全表与排障档案见 `main` 的 `src/results/RESULTS_gsm8k_plus.md` 与 `src/results/opd_stats.json`。
