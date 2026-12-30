# src/agent_rl 代码索引（v17.0，2026-12-25）

> 一句话：**TIR（工具集成推理）冷启动 SFT + 工具必要性路由 + 成本感知 RL** 的完整管线。
> 产物目录 `exp/ data/ logs/ results/*.jsonl` 均不入库（见仓库根 `.gitignore`）；数据格式见 `data/README_数据索引.md`。

## 一、活跃文件（顶层）

### 工具环境 / 协议
| 文件 | 职责 |
|---|---|
| `env_tool_python.py` | **full-python 沙箱（V3）**：白名单 `math,re,statistics,itertools,fractions,decimal,collections` + `sympy,numpy`；timeout 8s / mem 1536MB；子进程 `OPENBLAS/OMP/MKL_NUM_THREADS=1` |
| `env_tool_doc.py` | 工具文档：**`math_py_full`（主线）**、**`math_py_full_fs`（教师 few-shot 版：math_py_full + 完整 `<tool_call>` 示例，只用于教师采样）**、`math_py`（restricted，legacy）、`math_py_v2`（退役） |
| `env_rollout.py` | 多轮 rollout（解析 `<tool_call>` → 执行 → 回填 `<tool_result>`，`MAX_TURNS=4`） |
| `env_reward.py` | 兼容层奖励（统一 `em_math`） |
| `reward_ledger.py` | 奖励账本 R0–R3、选择分数、诊断（bridge_ok / lucky_candidate） |
| `math_em.py` | boxed 提取/规范化的唯一实现 |

### 任务与数据构造
| 文件 | 职责 |
|---|---|
| `gen_tool_tasks.py` | 合成题生成器（`arith_chain` / `enum_mod` / `lin_sys`，`--families` 过滤；输出含 `ref_code`） |
| `gen_gate1.py` | 同格式难度梯：`easy`（2位×1位+2位）/ `mid` / `hard` → `easy_train800`、`easy/mid/hard_test200` |
| `sample_modes.py` | 三模式轨迹采样 `none / natural / forced`（`--g/--temp/--max-turns/--doc/--max-model-len`），输出 trajectory + em/calls/bridge_ok + 每题统计 |
| `build_sft_data.py` | v15 三臂构数据：`pick_tool / pick_mental` → `T1/T2/T3.jsonl`（789 ep，manifest/overlap） |
| `build_gate1_sft.py` | v16 两臂：`T2e / T3e`（同格式 easy 心算负样本替换跨域心算） |
| `raft_select.py` | `to_episode`（轨迹→SFT episode，被 `build_sft_data.py` 使用）；mental 过滤 `pick_mental` 在 build_sft_data 内 |

### 训练 / 评测
| 文件 | 职责 |
|---|---|
| `train_sft.py` | LoRA SFT（`--seed`，`assistant_only_loss`，max_length 6144；`--data/--model/--epochs/--batch/--grad-accum/--lr`） |
| `lora_resolve.py` | LoRA adapter → 按需 merge 缓存（`exp/_merged_cache/<name>_<hash>`）；`--dry-run` 只算路径；`--clean` 清缓存 |
| `eval_doc_baseline.py` | 评测入口（`--doc math_py_full / none`；greedy；4 轮/2048；`--gpu-mem 0.65`；`--keep-merged`） |
| `compute_metrics.py` | 结果 jsonl → 指标表（EM / 调用率 / CoP 等） |
| `summarize_results.py` | 批量汇总评测 jsonl（EM% / call% / meanCalls / 分组 mean±sd） |

### 强化学习（代码就绪，D2 实验中）
| 文件 | 职责 |
|---|---|
| `grpo_multiturn.py` | 多轮 GRPO：`--doc`、`--reward-mode R0_outcome`、组内优势、vLLM on-policy 同步、`--cost-calls λ`（cost-aware）、`--tv-eta η --delta-q`（TV 奖励对照）；每轮 `rew=/call=` 日志，`run_meta.json` |
| `tool_rewards.py` | 纯函数：`cost_adjusted_reward(r, calls, λc)`、`tv_advantage_shift(Δq, calls, η, λc)`、`load_delta_q`（带 self-test） |
| `build_rl_mixed_pool.py` | RL 混合池：`--parts "arith:path:N,easy:path:N,l13:path:N"`（打乱、去重、不含 test） |
| `build_pool_r4.py` / `build_pool_r5.py` | v4/v5 RL 池：frontier + 合成护栏（r4，800）；难度配额 low65%/near35% + 护栏（r5，1600） |

### 路由与信用分配（v7）
| 文件 | 职责 |
|---|---|
| `grpo_route.py` | route-first GRPO：混合组 `--route-mix 4,2,2`（自然/强制 tool/强制 mental）；分段信用（route→A_route，pre/post→A_res，call→A_res+w_code·z(call_q)）；v7b 修复开关：`--seg-norm --w-dec 0.3`（分段归一，route 权重 3%→30%，KL 只算非 route）、`--cf-route`（强制分支 route token 也给 A_route，反事实路由信用）、`--call-q grounded|exec`（调用质量信号）、`--cons-penalty`（route/动作不一致惩罚）；`--ddp` |
| `route_sft.py` | route-first SFT：从 A3 adapter 续训（route 插在 assistant 首行）→ `exp/route_start_a3/final` |
| `route_probe.py` | route-first 强制分支探针（前缀 `<route>tool/mental</route>\n`；mental 全程禁 `<tool_call>`），出 clean 的 vt/vm/Δ 标签 |
| `route_report.py` | 用 clean 探针标签算各臂 action 率、should_tool/should_mental 子集 EM、rAcc/F1、oracleGap（`--arms` 追加臂） |
| `build_route_data_start.py` / `build_route_data.py` | mixA3 → route-first / route-after 路由 SFT 数据（3089 条：tool 1894 / mental 1195） |
| `build_probe_sets.py` / `make_delta_q.py` / `routing_report.py` / `flip_analysis.py` | eval_all1700 组装、Δq（prompt 探针）标签、路由翻转分析 |
| `branch_probe.py` / `branch_smoke.py` | 分支/信用相关探针与冒烟脚本 |
| `p0_analysis.py` | P0-2 分析：7 域 EM 表、成对 McNemar（总/子集/路由决策）、错误类型、CoT 长度、pass@k → `results/P0_ANALYSIS.md` |

### 运行脚本（示例配置，路径可移植：`PY=${PY:-python}` + `cd "$(dirname "$0")"`）
| 文件 | 职责 |
|---|---|
| `run_v14_fullprobe0.sh` / `run_v14_fullprobe1.sh` | 探针（full-python，1.5B / 7B） |
| `run_v15_stepb0.sh` / `run_v15_stepb1.sh` | v15 StepB 双卡（forced 采样 + mental 采样） |
| `run_v15_sft.sh` | v15 T1/T2/T3 × 2 seeds SFT + arith tool/none 评测 |
| `run_v15_retention.sh` | v15 保持/路由评测（gsm500/l13/pre/l45/easy） |
| `run_v16_gate1.sh` | **v16 Gate1 全链**：easy800 none 采样 → T2e/T3e → 4 SFT → 5 套评测 |
| `run_v16_retention.sh` | v16 保持补测（gsm500/pre/l45 + arith-none） |
| `run_route_ddp.sh` | v7 两卡 DDP 启动（`DDP_TAG=<tag> bash run_route_ddp.sh <args>`；两进程各 1 卡，rank0 写快照、rank1 共用） |
| `eval_arm7.sh` | 一个 arm 的 7 域评测 + route_report 一键（`bash eval_arm7.sh rl7b`） |

## 二、目录

| 路径 | 内容 | 入库 |
|---|---|---|
| `data/` | TIR 数据（见 `data/README_数据索引.md`） | ❌（仅索引 md） |
| `results/` | 评测 jsonl（~116M）+ 采样统计 json（~600K）+ md | jsonl ❌ / json+md ✅ |
| `logs/` | 运行日志 | ❌ |
| `exp/` | LoRA adapter / merged 缓存 | ❌ |
| `archive_*/`、`reserve_*.py` | 历史归档代码、实验室 GPU 预约脚本 | ❌（留在服务器） |

## 三、当前状态（v17/v7，2026-12-29）

**协议**：V3 = full-python（`math_py_full`，含 sympy/numpy）；1.5B base + `exp/qwen1.5b_untied` LoRA SFT；评测 7 域 1700 题（gsm500/l13/l45/mid/hard/easy/arith），greedy。

**SFT（v15–v17）**：A3（多教师离线蒸馏，3089 ep，tool 61.3%）7 域 EM **83.47 / 84.41**（s101/s202）；详见 `results/RESULTS_v16_SFT.md`、`results/RESULTS_v17_SFT2.md`。

**RL（v3–v7）**：
1. v3（无 replay）合成域遗忘 71.88 → v4 replay 锚 + 护栏 83.5 → **v5 (rl5_r0) 84.59 当前最佳**（gsm 73.2 / l13 81.0 / l45 63.0 / mid 92.0 / hard·easy·arith 100；需 replay 锚防遗忘）。
2. v6 TV 路由奖励 84.47（无增益，Δq 与自然行为矛盾）。
3. v7a route-first（`route_start` 起点）：83.94；clean 路由（should_tool 681/should_mental 326/neutral 693）should_tool 80.6% / should_mental 误调 54.6% / rAcc 69.2 / F1 78.0（相对 route_start 65.1 回升）。误调根因 = route-SFT 教师行为标签（gsm 67.6% tool）+ 决策信用稀释 ~30× / 强制 route 掩码 / exec_ok 空转。
4. v7b 修复（`--seg-norm --w-dec 0.3 --cf-route --call-q grounded --cons-penalty 0.05`）已入代码（CPU 单测过），结果待跑/待补。
5. 显著性/误差分析：`results/P0_ANALYSIS.md`（rl5 vs A3 +1.12pp, McNemar p=0.073；rl5 vs A3s202 +0.18pp p=0.87；routing acc：rl5 vs route_start +8.31pp p=0.0005）。

详情：`results/RESULTS_v18_v7_credit.md`、`results/P0_ANALYSIS.md`。

## 四、整理规则
- 新脚本命名带版本/用途；一次性脚本不留顶层；备份 `*.bak_*`（gitignore）；
- 产物不入库：`exp/ data/ logs/ results/*.jsonl`；
- 只通过 `lora_resolve.py` / eval 的 `--model exp/xxx/final` 使用 adapter，不手工 merge。
