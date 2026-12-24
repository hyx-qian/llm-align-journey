# Qwen2.5-1.5B 工具集成推理（TIR）：工具必要性路由与成本感知 RL

> 关键词：工具集成推理（TIR）· 工具必要性 · 过度调用（over-calling）· 冷启动 SFT · cost-aware GRPO · 可验证奖励
> 分支说明：本分支 `agent-rl-tir` 是多轮工具 Agent 项目（SFT 阶段已完成，RL 阶段进行中）；`main` 分支保留单轮 RLVR（GSM8K）项目。
> 数据格式：[`src/agent_rl/data/README_数据索引.md`](src/agent_rl/data/README_数据索引.md) ｜ 阶段结果：[`src/agent_rl/results/RESULTS_v16_SFT.md`](src/agent_rl/results/RESULTS_v16_SFT.md) ｜ 代码索引：[`src/agent_rl/README_代码索引.md`](src/agent_rl/README_代码索引.md)

## TL;DR

- **问题**：给 Qwen2.5-1.5B-Instruct 加一个 Python 工具（full-python 沙箱，含 sympy/numpy），冷启动 SFT 能把合成算术题从 0% 拉到 **100%** —— 但它**凡同格式题必调工具**：同格式 easy-arith（心算 EM 已 100%）上调用率仍有 **98%**，而 R0（答案正确性）奖励对这种题给不出"不调"的信号。
- **方法**：构造 TIR 测试床（工具必需的 `arith_chain` 题 + 同格式 `easy/mid/hard` 难度梯），用 **forced/none 模式采样 → 过滤（`em=1 & bridge_ok`）→ LoRA SFT** 造 5 个数据臂（工具占比 × 心算负样本来源），评测 9 套；随后在同一测试床上做 **cost-aware GRPO**（`r' = r − λ·calls`）对照 R0-GRPO（进行中）。
- **SFT 阶段结论（已完成）**：把跨域心算负样本换成**同格式 easy-arith 心算负样本**后，SFT 学会难度路由——easy call **98% → 0%**（EM 100%）、arith/hard 仍 100%、mid 落在阈值另一侧（纯心算 89–93%）；**代价是跨域保持回落**（GSM500 均值 64.7 / L13 75.0 / L45 61.4 / Precalc 66.1，≈ 或略低于 base），且 GSM/应用题上仍有 12–30% 的"白调"工具。→ RL 阶段要解决的就是这两点。

## 1. 任务与测试床

**工具协议（V3 = full-python）**：`code_runner(CODE)`，白名单 `math,re,statistics,itertools,fractions,decimal,collections` + `sympy,numpy`，timeout 8s / mem 1536MB；工具文档 `math_py_full`（约 350 token，含 sympy/numpy 单行示例）；调用格式 `<tool_call>...</tool_call>`，结果回填 `<tool_result>...</tool_result>`，`MAX_TURNS=4`，答案契约 `\boxed{}`。

**题池（`data/tooltasks_v3/`，seed 固定，`ref_code` 可执行校验 gold）**：

| 集合 | 数量 | 说明 |
|---|---|---|
| `train` / `dev` / `test` / `probe_60`（arith_chain） | 800 / 200 / 200 / 20 | 6 位×4 位混合四则，**工具必需**（1.5B 心算 0%） |
| `easy_train800` / `easy_test200` | 800 / 200 | 同格式、心算可做（2 位×1 位 + 2 位） |
| `mid_test200` / `hard_test200` | 200 / 200 | 3 位×2 位 / 同 arith 模板 |
| `gsm8k_test500`；`mental_gsm500`、`mental_l13_500` | 500 / 500 / 500 | 保持评测 / （v15）心算采样题池 |
| `math/eval`：`math_L13_iid_test_200`、`math_L13_holdout`(Precalc)、`math_L45` | 200 / 200 / 200 | 保持评测（MATH L1-3 / L4-5） |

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

→ **发现"过度调用"**：同格式 easy 题上 98% 调用（EM 100%）→ R0 reward 组内无方差，RL 学不到"不调"。因此需要同格式负样本（阶段二）。

## 3. 阶段二：同格式心算负样本（v16 Gate1）—— SFT 学会"该不该调"

**数据**：`easy_train800` 用 **none 模式** G=8 采样（6400 条）→ 过滤 `em=1` → **788/800 题**有效同格式心算轨迹（`manifest_gate1.json`）。
**臂**：**T2e** = 394 工具 + 395 easy 心算；**T3e** = 263 工具 + 526 easy 心算（与 T2/T3 只差"心算负样本来源"这一变量）。

**主结果（200 题/套，greedy，doc=`math_py_full`；EM% / call%）**

| 模型 | arith | easy | mid | hard | L13 IID |
|---|---|---|---|---|---|
| T2e s101 | 100 / 100 | **100 / 0** | 90.5 / 0 | 100 / 100 | 71.5 / 8.5 |
| T2e s202 | 100 / 100 | **100 / 0** | 93.0 / 0 | 100 / 100 | 78.0 / 10.5 |
| T3e s101 | 100 / 100 | **100 / 0** | 89.0 / 0 | 100 / 100 | 75.5 / 12.0 |
| T3e s202 | 100 / 100 | **100 / 0** | 90.5 / 0 | 100 / 100 | 75.0 / 7.5 |

**判据核对**：`call(easy)≤30%` → **0%** ✓；`EM(easy)≥95%` → **100%** ✓；`hard EM≥50%` → **100%** ✓（arith test 亦 100%）。

**保持补测（`run_v16_retention.sh`；EM% / call%）—— 如实记录的代价**

| 模型 | gsm500 | Precalc | L45 | L13 IID | arith-none |
|---|---|---|---|---|---|
| T2e 均值（2 seed） | 64.0 / 25.5 | 67.3 / 14 | 62.3 / 6.3 | 74.8 / 9.5 | 0.0 / 0 |
| T3e 均值（2 seed） | 65.4 / 23 | 65.0 / 13.5 | 60.5 / 6.8 | 75.3 / 9.8 | 0.0 / 0 |
| 参考：s101 基线 | 68.4 / 25 | 65.5 / 13 | 65.5 / 4 | 79.5 / 11 | — |
| 参考：T2（v15 跨域心算） | 75.5 / 9.5 | 68.0 / 9 | 66.8 / 2 | 80.0 / 6.5 | — |

- **路由学会了**：同格式 easy 不调（0%）、hard/arith 必调且全对；中间档 `mid`（3 位×2 位）也是纯心算（call 0，EM 89–93%）→ 模型学到的阈值落在 mid 与 hard 之间。
- **代价**：换成同格式负样本后，跨域**回落**到 base 附近（GSM500 −4、L45 −4、L13 −4.5 相对 s101 基线；旧 T2/T3 的 L13/GSM 高来自其心算池就是 GSM/MATH 域）；GSM/Pre 上仍有 12–30% 的调用，且**调用时 EM 低于不调用时**（如 T2e s101 GSM：calls≥1 EM 52.9 vs calls=0 EM 64.6）→ 应用题上"白调"仍存在。

## 4. 关键发现（SFT 阶段）

1. **小模型也能学会工具必要性路由**：同格式 easy 负样本把 easy 调用率从 98% 打到 0%，不损工具必需题（arith/hard 100%）——"该不该调"是数据配方可教的，不只是 RL 的事。
2. **负样本的"格式"比"难度"更关键**：跨域心算（GSM/L13 CoT）教不会"同格式 easy 不调"（v15 仍 98%）；只有**同格式**心算负样本才生效。
3. **保持是代价**：跨域能力（GSM/L13/L45）随域内训练数据移除而回到 base 附近，且应用题上有残余白调用。
4. 工具必要性存在中间梯队：`mid` 档心算 EM 89–93% —— "需不需要工具"是连续谱，测试床应按难度分层而不是二值标注。

## 5. RL 阶段设计（D2，进行中）

- **起点**：T2e SFT 检查点。**混合池**（`build_rl_mixed_pool.py`，seed 16，仅训练集）：300 `arith train`（工具必需·提供 em 信号）+ 300 `easy_train800`（同格式心算可做·承载"少调用"成本信号）+ 200 `L13 train`（跨域 CoT·对冲保持掉点），共 800 题。
- **训练**：`grpo_multiturn.py`，每题 G=8，batch 1，100 iter，lr 2e-6，KL β=0.04，`sync-every 1`（on-policy vLLM 同步），doc=`math_py_full`，reward=`R0_outcome`。
- **对照**：臂 A `--cost-calls 0`（纯 R0）；臂 B `--cost-calls 0.05`（`r' = r − λ·calls`；easy 题上 call→0.95 vs no-call→1.0 才产生组内方差，从而给"不调"正优势）；可选 `--tv-eta/--delta-q`（题级反事实价值）受控对照；D2b：R0-GRPO on GSM8K-500 作标准 RL 对照。
- **评测**：arith test(tool/none)、easy、mid、hard、GSM500、L13/Pre/L45；看 hard EM 保持 + easy call 继续为 0 + GSM/L13 回升 + 调用成本（meanCalls）。

## 6. 仓库结构

```
├── README.md                     # 本文件（agent-rl-tir 分支）
├── ENVIRONMENT.md / requirements.txt   # 双环境（align 训练 / align-eval 评测）与依赖
├── results/                      # （main 分支沿用的 GSM8K 单轮项目结果）
└── src/
    ├── agent_rl/                 # ★ 本项目全部代码（索引：src/agent_rl/README_代码索引.md）
    │   ├── env_tool_python.py / env_tool_doc.py / env_rollout.py / env_reward.py
    │   ├── gen_tool_tasks.py / gen_gate1.py / sample_modes.py
    │   ├── build_sft_data.py / build_gate1_sft.py / train_sft.py / eval_doc_baseline.py
    │   ├── grpo_multiturn.py / tool_rewards.py / build_rl_mixed_pool.py
    │   ├── lora_resolve.py / math_em.py / reward_ledger.py / compute_metrics.py / summarize_results.py
    │   ├── data/README_数据索引.md          # 数据格式与构建
    │   ├── results/RESULTS_v16_SFT.md       # 阶段结果（本 README 表格的详细版）
    │   ├── results/*.json                   # 采样统计（可追溯）
    │   └── run_v1*.sh                       # 实验链示例（PY=${PY:-python}，相对路径）
    └── (W1–W4 单轮 GSM8K 的脚本仍保留在 src/ 顶层，见 main 分支说明)
```

## 7. 快速复现（SFT 阶段最新一臂 T2e）

```bash
conda activate align                       # 环境见 ENVIRONMENT.md
cd src/agent_rl
# 1) 造题（可用 seed 复现）
python gen_tool_tasks.py --families arith_chain        # data/tooltasks_v3/{train,dev,test,probe_60}
python gen_gate1.py                                    # easy_train800 / easy/mid/hard_test200
# 2) 采样轨迹（采样模型 exp/v13s_l45only_s101/final；forced / none）
python sample_modes.py --model $SAMPLER --data data/tooltasks_v3/train.jsonl --modes forced --g 8 --temp 0.9 --doc math_py_full --out data/tooltasks_v3/traj_train_forced_s101_g8.jsonl
python sample_modes.py --model $SAMPLER --data data/tooltasks_v3/easy_train800.jsonl --modes none --g 8 --temp 0.9 --doc math_py_full --out data/tooltasks_v3/traj_easy_none_s101_g8.jsonl
# 3) 构 SFT 数据（T2e/T3e）并训练
python build_gate1_sft.py
python train_sft.py --data data/sft_v16/T2e.jsonl --model exp/qwen1.5b_untied --out exp/v16_T2e_s101 --epochs 1 --batch 2 --grad-accum 4 --seed 101
# 4) 评测（greedy；tool-on / none）
python eval_doc_baseline.py --model exp/v16_T2e_s101/final --doc math_py_full --data data/tooltasks_v3/easy_arith_test200.jsonl --n 200 --gpu-mem 0.65 --out results/v16_T2e_s101_easy.jsonl
python eval_doc_baseline.py --model exp/v16_T2e_s101/final --doc none       --data data/tooltasks_v3/test.jsonl --n 200 --gpu-mem 0.65 --out results/v16_T2e_s101_arith_none.jsonl
```
完整链条见 `run_v16_gate1.sh` / `run_v16_retention.sh`；结果汇总用 `python summarize_results.py results 'v16_*.jsonl'`。

## 8. 环境

两条硬约定：(1) **训练/评测双环境分离**（`align`：torch 2.11+cu128 / transformers 5.16.1 / TRL 1.12 / peft 0.20 / vLLM 0.20.1；`align-eval`：transformers 4.57.6 / vLLM 0.20.1）；(2) 评测全程 **greedy** + 同一 `--doc` 协议。详见 `ENVIRONMENT.md`、`requirements.txt`。

## 9. 前期工作（`main` 分支，单轮 RLVR / GSM8K）

同一仓库的 `main` 分支是第一阶段工作：Qwen2.5-1.5B-Instruct 在 GSM8K 上的单轮后训练（naive SFT 60.58% → RFT 73.46% → GRPO 70.28% → GRPO v2 **75.21%**，base 68.16%），附 merge-bug 诊断等排障档案，见 `results/RESULTS.md` 与 `results/FAILURE_ANALYSIS.md`。
