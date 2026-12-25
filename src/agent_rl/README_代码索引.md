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
| `raft_select.py` / `raft_select_v11.py` | `to_episode`（轨迹→SFT episode，被 `build_sft_data.py` 使用）；mental 过滤 `pick_mental` 在 build_sft_data 内 |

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

### 运行脚本（示例配置，路径可移植：`PY=${PY:-python}` + `cd "$(dirname "$0")"`）
| 文件 | 职责 |
|---|---|
| `run_v14_fullprobe0.sh` / `run_v14_fullprobe1.sh` | 探针（full-python，1.5B / 7B） |
| `run_v15_stepb0.sh` / `run_v15_stepb1.sh` | v15 StepB 双卡（forced 采样 + mental 采样） |
| `run_v15_sft.sh` | v15 T1/T2/T3 × 2 seeds SFT + arith tool/none 评测 |
| `run_v15_retention.sh` | v15 保持/路由评测（gsm500/l13/pre/l45/easy） |
| `run_v16_gate1.sh` | **v16 Gate1 全链**：easy800 none 采样 → T2e/T3e → 4 SFT → 5 套评测 |
| `run_v16_retention.sh` | v16 保持补测（gsm500/pre/l45 + arith-none） |

## 二、目录

| 路径 | 内容 | 入库 |
|---|---|---|
| `data/` | TIR 数据（见 `data/README_数据索引.md`） | ❌（仅索引 md） |
| `results/` | 评测 jsonl（~116M）+ 采样统计 json（~600K）+ md | jsonl ❌ / json+md ✅ |
| `logs/` | 运行日志 | ❌ |
| `exp/` | LoRA adapter / merged 缓存 | ❌ |
| `archive_*/`、`reserve_*.py` | 历史归档代码、实验室 GPU 预约脚本 | ❌（留在服务器） |

## 三、当前状态（v16.3，2026-12-24）

**协议**：V3 = full-python（`math_py_full`，含 sympy/numpy）；1.5B base + `exp/qwen1.5b_untied` LoRA SFT。
**测试床**：`data/tooltasks_v3/`（arith_chain：train 800 / dev 200 / test 200 / probe 60；easy/mid/hard 各 200 + easy_train800）。

**阶段结论（详见 `results/RESULTS_v16_SFT.md`）**
1. v14 探针：仅 arith_chain PASS（none 0 → forced 49%）；enum 0.06 FAIL；lin 心算 79% 非必需。
2. v15 三臂冷启动（T1/T2/T3，各 789 ep）：arith test tool-on 97–100%（none 0%）；T1 灾难遗忘（L13 −16 / L45 −12pp）；T2/T3 保持、call 2–12%。
3. 过度调用：T2/T3 在同格式 easy 上 call 98%（EM 100）→ R0 奖励无“不调”信号。
4. v16 Gate1（T2e/T3e）：easy **call 0%、EM 100%**；arith/hard EM 100%；mid 心算 89–93%；**跨域保持有代价**（T2e：GSM500 62.2/65.8 vs base 68.4、L13 71.5/78.0 vs base 74.0、Pre 68.5/66.0、L45 65.5/59.0；GSM 上白调用 21–30%）。

**下一步**：RL 两臂（rl_cost_r1 / rl_r0_r1，A3 起点，pool_r1）结果与评测；然后 D3 打包（README/结果总表）。更详细见 `results/RESULTS_v17_SFT2.md`。

## 四、整理规则
- 新脚本命名带版本/用途；一次性脚本不留顶层；备份 `*.bak_*`（gitignore）；
- 产物不入库：`exp/ data/ logs/ results/*.jsonl`；
- 只通过 `lora_resolve.py` / eval 的 `--model exp/xxx/final` 使用 adapter，不手工 merge。
