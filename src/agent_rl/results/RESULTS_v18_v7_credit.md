# RL v3–v7：replay 锚、工具路由诊断与 v7b 信用修复

> 对应代码：`grpo_multiturn.py`（v3–v6）、`grpo_route.py`（v7）、`route_probe.py` / `route_report.py` /
> `build_route_data_start.py` / `route_sft.py` / `run_route_ddp.sh`；评测协议同 SFT（7 域 1700 题，greedy）。
> 数据大盘：`results/P0_ANALYSIS.md`（McNemar / 误差类型 / CoT 长度 / pass@k）。

## 1. 七域 EM（%）与调用率

| arm | gsm500 | l13 | l45 | mid | hard | easy | arith | 总EM | 调用率 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| base15 | 60.8 | 77.0 | 63.5 | 21.5 | 0.0 | 13.5 | 0.0 | 38.53 | 0.0 | 1700 |
| A3s101 | 72.0 | 75.5 | 62.5 | 91.5 | 100.0 | 100.0 | 100.0 | 83.47 | 36.1 | 1700 |
| A3s202 | 73.2 | 77.0 | 66.5 | 91.0 | 100.0 | 100.0 | 100.0 | 84.41 | 33.9 | 1700 |
| rl4_cost_replay | 71.0 | 80.5 | 62.0 | 90.0 | 100.0 | 100.0 | 100.0 | 83.53 | 33.7 | 1700 |
| **rl5_r0** | 73.2 | **81.0** | 63.0 | **92.0** | 100.0 | 100.0 | 100.0 | **84.59** | 35.5 | 1700 |
| rl6_tv | 73.0 | 78.5 | 65.0 | 92.0 | 100.0 | 100.0 | 100.0 | 84.47 | 35.3 | 1700 |
| rl7a | 73.4 | 76.5 | 63.5 | 90.0 | 100.0 | 100.0 | 100.0 | 83.94 | 44.2 | 1700 |
| rl7b | 72.2 | 76.5 | 64.0 | 85.5 | 100.0 | 100.0 | 100.0 | 83.12 | 35.0 | 1700 |
| route_start | 72.4 | 77.0 | 63.0 | 92.5 | 100.0 | 100.0 | 100.0 | 83.94 | 46.2 | 1700 |

- base15 = `exp/qwen1.5b_untied`（无 SFT）在同一 `--doc math_py_full` 协议下 38.53（gsm 60.8 / l13 77.0 / l45 63.5 / mid 21.5 / easy 13.5 / hard 0 / arith 0，调用率 0%）：它不遵循工具协议（hard/arith 不会调用、easy/mid 直接猜），仅作“同 harness 基座”参照；同一 base 在 main 的纯数学提示（eval_gsm 协议）下 gsm500 = 73.0。
- v3（无 replay）总 EM 71.88、合成域（hard/arith）崩溃；v4 加 SFT 锚 replay（w=0.3）+ 合成护栏后回到 83.5；v5 用难度配额池（pool_r5，replay w=0.2）取得当前最佳 84.59。
- v6 TV 路由奖励（Δq 探针）84.47 无增益：Δq 方向与自然行为矛盾、信号弱（见 v6 记录）。
- v7a route-first 83.94（= route_start 83.94，McNemar p=1）；相对 A3s101 +0.47pp（p=0.60）；代价是调用率高（44.2% vs rl5 35.5%）。

## 2. 显式路由评估（clean 标签 = A3 强制分支探针，1700 题）

标签：Δ = EM(forced tool) − EM(forced mental)，G=4；Δ≥0.25 → should_tool（681），Δ≤−0.25 → should_mental（326），
其余 neutral（693）。oracle EM = 每題取两分支较大值 = 0.8294。

| arm | 总 EM | should_tool 调用 | should_tool EM | should_mental 误调(route) | should_mental 实际误调(calls>0) | rAcc | F1 |
|---|---|---|---|---|---|---|---|
| A3s101 | 83.5 | 69.3% | 89.0 | 18.7% | 18.7% | 73.2 | 77.8 |
| rl5_r0 | 84.6 | 69.3% | 90.5 | 16.6% | 16.6% | 73.9 | 78.2 |
| route_start | 83.9 | 81.5% | 89.6 | 59.2% | 33.7% | 68.3 | 77.7 |
| rl7a | 83.9 | 80.6% | 89.3 | 54.6% | 29.0% | 69.2 | 78.0 |
| **rl7b** | 83.1 | 68.1% | 89.3 | **12.0%** | **6.0%** | **74.6** | **78.4** |

- should_mental 实际误调（calls>0）：route_start 33.7% → rl7a 29% → rl7b 6%（A3 18.7%、rl5 16.6%）；rl7b 把误调压到低于基线水平，但 should_tool 调用也降到 63%（rl5 69%、rl7a 74%）。
- base15 的 act 全 0（不会调用），不入路由表；所有臂 7 域全覆盖后 route_start 总 EM 83.94（rAcc 68.3）。
- rl7a 的 should_tool 召回（80.6%）高于 A3/rl5（69.3%），但 should_mental 误调也高，rAcc 仍低于 A3/rl5（McNemar：rl7a vs rl5 −4.67pp，p=0.0039）。
- rl7b vs rl7a：路由决策 rAcc +5.36pp（234/180，McNemar p=0.0091，显著），总 EM −0.82pp（p=0.30，ns）；vs route_start：rAcc +6.26pp（p=0.0029）；vs rl5：EM −1.47pp（p=0.063），rAcc +0.70pp（p=0.69 ns）。

## 3. 误调率上升的归因：route-SFT 标签先验（不是信用代码把模型推向 tool）

- 奖励方向正确：在 should_mental 题上强制探针 vt=0.485 vs vm=0.822（gsm500：0.44 vs 0.78）→ 奖励明确支持 mental。
- SFT 标签来源：`mixA3` 的 route 标签 = 「教师轨迹里有没有 `<tool_call>`」，tool 1894/3089 = 61.3%；按来源域匹配 2667 题：
  gsm 1658 题 **67.6% tool**、l13 536 题 51.1%、l45 106 题 100%、arith 208 题 100%、easy 159 题 0%。
  而 eval gsm500 的探针桶为 should_tool 133 / should_mental 156 / neutral 211（should_tool 仅 26.6%）→ SFT 在 gsm 上把大量“该心算”题标成了 tool。
- 误调跳变发生在 route-SFT（route_start 33.7%）而非 RL；rl7a 拉到 29%、rl7b 到 6%，但仍受下面的信用/池问题限制。

## 4. 信用分配自检（`grpo_route.py`）

核对通过：段切分与 offset 标签、`tok(prompt+prefix) == tok(prompt)+tok(prefix)`（0 mismatch）、route=mental 0 调用、
route=tool 77.2% 真调用、DDP 梯度等价、KL 公式、无 NaN/崩溃。**三个设计级问题（非崩溃 bug）**：

1. **决策梯度被稀释 ~30×**：route 段仅 7 token（`<`,`route`,`>`,`tool`,`</`,`route`,`>\n`），轨迹 out_tok 中位 235（3.0–3.4%）；
   loss 按整条轨迹 `n_tok` 归一 → A_route 在梯度里只占 ~3%（pre/post 97%）。400 iter×4 题 = 1600 题（pool 一遍），每题 4 条自然采样，决策几乎学不动。
2. **强制分支 route token 被掩码（A=0）**：决策梯度只来自自然采样；SFT 先验把 gsm should_mental 自然 tool 率推到 81% → mental 正样本稀缺；
   每题 2 条强制 tool + 2 条强制 mental 只用于估 `b_T/b_M`，不对 route token 产生梯度。
3. **`exec_ok` 空转**：eval 820 条 tool 消息仅 49 条（6.0%）以 ERROR 开头；分支内标准化后 `a_exec` std≈0 → `w_code` 调用内容信用实际为 0。

小项：KL 含强制前缀 route token（β=0.04 影响小）；`b_T/b_M` 仅 2 条强制样本（二值 EM）方差大；自然轨迹 route=mental 后仍可能调用（eval 0/726）；
`route=tool` 但未调用占 22.8%（会污染 V_T 估计并被教“标 tool 不调”）。

## 5. v7b 修复与结果

在 v7a 命令上加以下开关（默认参数保持 v7a 行为，可复现旧结果）：
- `--seg-norm --w-dec 0.3`：`loss = -[0.3·mean_route(A_route·logp) + 0.7·mean_rest(A·logp)] + β·KL_k3(非 route)`；route 段占 30% 梯度份额；KL 只算非 route；
- `--cf-route`：强制分支 route token 也给 `A_route`（反事实路由信用；2 强制 tool + 2 强制 mental + 4 自然均有 route 梯度）；
- `--call-q grounded`：`call_q = 1 iff calls>0 且 tool_valid 且 grounded`（答案数字∩非 ERROR 工具结果数字；探针 tool 轨迹 grounded 率 88.6%，
  `em|g=1` 87.8% vs `em|g=0` 20.5%）；
- `--cons-penalty 0.05`：route 与动作不一致（route=tool 但 calls=0 / route=mental 但 calls>0）扣 0.05。

CPU 单测（`/tmp/test_route_v7b.py`，monkeypatch `resp_logprobs` 手算对照）9 项全过：优势公式、call_quality/cons_adjust、自然/强制/cf_route/多轮/缺 route 的 seg_norm loss、legacy 还原、梯度符号。

**结果（rl7b，单卡 400 iter，17:56→03:14，83.4s/iter，0 报错；7 域 eval 34min）**：
- 训练动态：rew 0.549→0.613、call 0.33→0.24（路由向 mental 迁移）、kept 3.06/4、ce 均值 0.224（仅 it92 一次 2.23 = replay 锚第 2960 行退化轨迹，见 §6 备注）。
- 总 EM 83.12（gsm 72.2 / l13 76.5 / l45 64.0 / mid 85.5 / hard·easy·arith 100）；vs rl7a −0.82pp（p=0.30）、vs rl5 −1.47pp（p=0.063）、vs A3s101 −0.35pp（p=0.71）、vs route_start −0.82pp（p=0.30）。
- 路由：rAcc **74.6**（全场最高；rl5 73.9 / A3 73.2 / rl7a 69.2），F1 78.4；should_mental 误调 route 54.6%→**12.0%**（实际 calls 29%→**6%**）；should_tool 调用 80.6%→68.1%（实际 calls 74%→63%）。vs rl7a 路由决策 +5.36pp（McNemar p=0.0091，显著）。
- **学到的是“按域/模板”规则而非逐题判断**：gsm route=mental 493/500、l13 179/200、l45 190/200；mid/easy/hard/arith route=tool 100%。对应地：gsm should_tool（133 题）调用仅 2%、l13 7%、l45 2%（漏调）；mid 全部 route=tool 但只有 23% 真调用（route 与动作不一致 154/200），EM 85.5（rl5 92.0）；easy 调用 54%（EM 仍 100，属浪费）。
- 归因：pool_r5 的域级分支值就是 应用题（gsm 0.63<0.66、l13 0.54<0.66、l45 0.41<0.45）→ mental、合成算术（mid 0.84>0.73、arith 0.91>0）→ tool；反事实路由信用把这一域级先验学满，但每题只有 2 条强制样本（EM 二值）→ 逐题信号噪声大，学不出域内区分（41% 题探针 Δ 落 neutral）。
- 结论：信用修复按设计生效（误调大幅下降、rAcc 最高、且显著优于 rl7a），但 EM 未超 rl5（83.12 vs 84.59），且路由退化为域级门控；下一步候选：mix 2,3,3 降 V 估计方差、池子补 should_tool/should_mental 难例、或把 pool_r5 的 probe 标签作 route 辅助监督（v7c）。

## 6. P0-2 统计摘要（详见 `P0_ANALYSIS.md`）

- **McNemar（全部 1700 题，7 域全覆盖）**：rl5 vs A3s101 +1.12pp（60/41，p=0.073）；rl5 vs A3s202 +0.18pp（p=0.87）；rl7a vs A3s101 +0.47pp（p=0.60）；
  rl7a vs rl5 −0.65pp（p=0.42）；rl7a vs route_start 0.00（p=1）；rl7b vs rl7a −0.82pp（p=0.30）；rl7b vs rl5 −1.47pp（p=0.063）；rl7b vs route_start −0.82pp（p=0.30）。
- **路由决策 McNemar（should_tool∪should_mental，1007 题）**：rl5 vs A3s101 +0.70pp（p=0.46）；rl7a vs A3s101 −3.97pp（p=0.013）；
  rl7a vs rl5 −4.67pp（p=0.0039）；rl7a vs route_start +0.89pp（p=0.31）；rl5 vs route_start +5.56pp（p=0.00068）；
  rl7b vs rl7a +5.36pp（p=0.0091）；rl7b vs route_start +6.26pp（p=0.0029）；rl7b vs rl5 +0.70pp（p=0.69）。
- **误差类型**：rl7b 错-未调 15.5%、错-调用无效 0.1%、错-调用后答错 1.3%、无 boxed 1.8%；rl7a 对应 11.5 / 0.7 / 3.9 / 2.4；rl5 12.4 / 0.4 / 2.6 / 1.6；
  过调/漏调：rl7b 5.8% / 36.6%、rl7a 28.8% / 26.1%、rl5 16.6% / 30.7%、route_start 33.7% / 25.3%。
- **CoT 长度**：各臂中位 230–235 token；错答显著更长（均值 489–538 vs 对答 ~252）；调用轨迹更短（210–224 vs 未调 330–355）。
- **pass@k（仅 A3 强制分支 G=4）**：all tool p@1 76.5 / p@4 91.6，mental 56.2 / 68.4，oracle@4 94.4；
  should_mental 子集 tool 48.5 / 85.6、mental 82.2 / 100；should_tool 子集 tool 87.0 / 100、mental 20.2 / 34.9。
  自然策略的 pass@k 需多次采样评测（当前只有 greedy 单条），未算。
