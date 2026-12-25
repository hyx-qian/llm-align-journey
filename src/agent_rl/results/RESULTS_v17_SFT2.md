# 阶段三：多教师离线蒸馏（TIR-SFT）结果（2026-12-24 ~ 12-25）

> 术语：这里的 “教师蒸馏 / TIR-SFT” 是 **教师 rollout + 过滤 + 离线 SFT**（teacher-RFT），**不是**严格 on-policy distillation（GKD 式：学生 rollout + 教师逐 token logprob/reverse KL）。严格 OPD 的实现另见 `src/opd_gkd.py`（GSM8K 项目）与文末进展。

## 1. 动机：边界探针（2026-12-25）

152 道弱题（v15 mental 池里 natural pass@8 ≤2/8 的题：GSM 55 + L13 97），三模式（none/natural/forced，doc=`math_py_full`）：

| 模型 | none | natural | forced | 逐题（forced vs none） |
|---|---|---|---|---|
| 1.5B (v13s) | **21.5** | 11.4 | 16.7 | 救回 12 / 弄砸 17 / 都对 75 / 都错 48 |
| 7B-Instruct | **53.1** | 42.6 | 29.4 | 救回 5 / 弄砸 30 |

- 对这 152 道“对 1.5B 难”的题，**不给工具（none）反而最好**；带工具文档的 prompt 把 1.5B 从 21.5 压到 11.4（−10pp）。
- 可用工具轨迹（≥1 次 correct&called）：1.5B 36/152、7B 82/152。
- → 结论：光给工具/文档不会让 1.5B 在应用题上学到“怎么用”；要先用强教师**离线蒸馏**教会“推理 + 写程序 + 读 tool_result”，再谈路由。

## 2. 教师探针（100 题池 `data/rl_v16/probe_teacher.jsonl`：arith20 + easy20 + gsm30 + l13_30，G=4）

| 教师 | 文档 | none EM | natural EM / call% | forced EM / call% | valid_traj% |
|---|---|---|---|---|---|
| 7B-Instruct | `math_py_full` | 73.0 | 42.5 / 29.8 | 56.0 / 64.2 | 19.2 |
| **7B-Instruct** | **`math_py_full_fs`**（few-shot） | 73.0 | **84.8 / 61.5** | — | **55.2** |
| Math-7B-Instruct | `math_py_full` | 70.2 | 68.5 / **0** | 59.2 / **0** | 0 |
| 32B-Instruct-AWQ | `math_py_full` | 74.0 | 25.8 / 22.0 | 38.0 / 41.8 | 20.0 |
| 32B-Instruct-AWQ | `math_py_full_fs` | 74.0 | 44.8 / 41.2 | — | 37.0 |

- `math_py_full_fs` = `math_py_full` + 一段完整 worked example（`<tool_call>…</tool_call>` → `<tool_result>` → `\boxed`）+ “必须包标签”提示。
- **7B + few-shot 可用**：natural EM 42.5→84.8、valid 19.2→55.2（分源 EM：arith 88 / easy 94 / gsm 85 / l13 77）。
- Math-7B 从不调用（call=0），只适合做纯文本 mental 教师；32B-AWQ 仍写裸 `code_runner(...)`（natural 213/400 无 boxed），要救需容错解析器。

## 3. 数据构建

| 数据 | 来源/参数 | 结果 |
|---|---|---|
| R1 TIR | 7B+fs，natural，G4，GSM500+L13 500=1000 题 | 4000 行 → 工具有效题 **503**（GSM 344 / L13 159） |
| R2 TIR | 7B+fs，natural，G4，GSM2000+L13 1100+L45 1599=4699 题 | 18796 行 → 有效题 **1937**（em 4447 / bridge 803 / nocall 9197 丢弃） |
| Math-7B mental | Math-7B，none，G2，GSM1000+L13 500 | 3000 行 → 有效 1416（em=1，含 boxed），与 T1 去重后 1122 |
| **mixA3** | T2e 789 + TIR_r2 1500 + Math-7B mental 800 | **3089 ep**（工具占比 ~61%）；manifest：`data/sft_tir_r2/mixA3_manifest.json` |

## 4. 主结果（greedy，doc=`math_py_full`；EM% / call%）

| 测试集 | T2e（v16 对照） | A1 = TIR-only 503 | A2 = T2e789+TIR503 | **A3 = 3089（TIR1500+mental800+T2e789）** |
|---|---|---|---|---|
| gsm500 | 62.2 / 20.8 | 69.2 / 89.2 | 64.6 / 91.0 | **72.0 / 29.8** |
| l13 IID | 71.5 / 8.5 | 62.5 / 68.0 | 66.5 / 57.5 | **75.5 / 23.5** |
| l45 | 65.5 / 5.5 | 46.0 / 45.0 | 47.0 / 40.5 | **62.5 / 9.0** |
| mid | 90.5 / 0 | 100 / 100 | 91.5 / 0 | 91.5 / 0 |
| hard | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| easy (strict) | 100 / 0 | 100 / 100 | 100 / 0.5 | **100 / 0.0** |
| arith test | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

（A1/A2 的 easy 为 strict 重评；A1/A2/A3 的 AIME42 分别为 2.4 / 2.4 / 0.0，且 AIME 已弃用）

**关键观察**
1. **A1（TIR-only）**：GSM 62.2→**69.2（+7.0）**，`calls≥1` EM 69.7 ≥ `calls=0` 64.8 —— 工具在 GSM 上终于"有益"；但 easy 调用 100%、mid 也改调用（路由丢了）、L13/L45 掉。
2. **A2（小 mix，1292）**：路由回来了（easy 0.5%、mid 心算 91.5），但 GSM 只 +2.4、L45 仍 47（TIR 数据量太小且无 L45 数据）。
3. **A3（大 mix，3089）**：**两全** —— GSM **72.0（+9.8 over T2e）** 且工具变有益（calls≥1 75.2 > calls=0 70.7）、L13 **75.5（+4.0）**、L45 回到 **62.5**、easy 调用 **0%**、mid 心算 91.5、arith/hard 100%。
4. 规模效应：503 → 1937 条 TIR 轨迹 + 800 条 Math-7B mental（并含 L45 训练题）是把 A1/A2 的“偏科”修成 A3 的主因。

## 5. AIME 探针与弃用（2026-12-25 21:30）

| 教师 | 模式 | AIME train 200 题 EM | call% | 备注 |
|---|---|---|---|---|
| 7B+fs | natural/forced | 19.2 / 19.1 | 1.9 / 7.4 | 几乎不调用 |
| Math-7B | none | 26.0 | 0 | 不写协议 |
| 32B-AWQ | none/natural/forced | 24.9 / 15.6 / 10.2 | 0 / 7.4 / 11.6 | natural 342/800 无 boxed |

教师 AIME 上限 ~25%，TIR 轨迹几乎产不出 → **AIME 不进 SFT/RL，也不做评测**（A1/A2 2.4、A3 0，无信息量）。

## 6. frontier 测量与 RL 池（2026-12-25 晚）

用 **A3** 在 1700 题（`rl_cand_r2`: mid200 + gsm500 + l13 500 + l45 500）上 natural G=8（temp 0.9）：

| 源 | nq | EM% | call% | pass@8=0 | 1–7/8（可入 RL） | 8/8 |
|---|---|---|---|---|---|---|
| gsm_train 500 | 500 | 72.8 | 57.1 | 21 | **323** | 156 |
| l13_train 500 | 500 | 65.5 | 33.5 | 47 | **329** | 124 |
| l45_train 500 | 500 | 35.0 | 19.6 | 191 | **279** | 30 |
| mid 200（仅参考，eval 之用） | 200 | 80.7 | 16.9 | 1 | 135 | 64 |

**RL pool r1**（`data/rl_v17/pool_r1.jsonl`，shuffle，700 题）：gsm/l13/l45 frontier 各 150 + easy 锚点 150 + arith 锚点 100；`seen` 标记（SFT 见过）272/700 = 39%。
**RL 两臂**（起点 `exp/a3_tir_s101/final`，`grpo_multiturn.py --iters 100 --batch 1 --g 8 --lr 2e-6 --beta 0.04 --sync-every 1 --reward-mode R0_outcome --doc math_py_full`）：
- `rl_cost_r1`：`--cost-calls 0.05`（r' = r − 0.05·calls）
- `rl_r0_r1`：`--cost-calls 0`（纯 R0 对照）
- 评测固定 7 套：gsm500 / l13 / l45 / mid / hard / easy(strict) / arith。

## 7. 数据卫生（2026-12-25 核对）
- 评测 vs 训练：gsm_test500、l13_test200、l45_eval(first200)、arith/mid/hard test、aime_test 与对应 train **overlap=0**；唯一 `easy_test200` 与 `easy_train800` 撞 3 题（easy_26/33/150）→ 已换新题成 `easy_arith_test200_strict.jsonl`（overlap=0，旧版备份 `_v1`），A3 起用 strict。
- SFT 题（T2e+TIR_r1+r2+Math-7B mental，union 4332）在各 train 池的覆盖：gsm 34%、l13 53%、l45 9%、arith 49%、easy 50%；frontier 候选中 gsm 75%、l13 55% 在 SFT 里 → RL 池按 A3 的 pass@8 重新挑（饱和题出局）+ `seen` 标记分开报告。

## 8. 下一步
- **RL 两臂结果**（`rl_cost_r1` / `rl_r0_r1` + 14 个评测）→ 看 easy call / GSM / L13 / meanCalls / 调用是否更省。
- 可选：A3 多 seed；GKD 严格 OPD 对照（GSM8K 项目 `src/opd_gkd.py`）；32B 容错解析器；S(q) 观测依赖探针。
