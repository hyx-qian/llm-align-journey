# GSM8K 单轮项目（gsm8k-plus）最终结果

> Qwen2.5-1.5B-Instruct + LoRA(r8, α16) / GSM8K；统一评测 `src/eval_gsm.py`（test 1319 题，贪心解码，
> `math_em.extract_boxed` 平衡花括号判分，`--base agent_rl/exp/qwen1.5b_untied` 合并 adapter）。
> 全部数字均为同一评测协议、同一环境（align）下测得；结果 jsonl 在 `src/results/gsm8kplus/`（不入库）。

## 1. 主结果表（GSM8K test, 1319 题）

| 实验 | 训练规模 / 设置 | EM (%) | 说明 |
|---|---|---|---|
| base 1.5B-Instruct | — | **70.89** | 起点 |
| naive SFT (3 seeds) | 全训练集 3ep, lr1e-4 | 60.35 ± 0.58 | s42 59.89 / s101 59.97 / s202 61.18；灾难性遗忘典型 |
| RFT-SFT (3 seeds) | 教师采样过滤轨迹（`rft`），3ep | 74.68 ± 0.75 | s42 74.30 / s101 74.15 / s202 75.59 |
| teacher-RFT 离线蒸馏 trft (3 seeds) | 7B 教师（Qwen2.5-7B-Instruct）采样 + 过滤，8784 条，3ep lr1e-4 | 75.29 ± 0.54 | s42 75.74 / s101 75.44 / s202 74.68；相对 RFT +0.61 |
| strict GKD (reverse KL) `gkd_r1` | 学生自采样 3000 题，1ep，lr5e-5（超参未对齐） | 73.01 | **协议缺陷**：缺 `\boxed{}` 指令，boxed 率仅 39.4% |
| strict GKD (reverse KL) `gkd_r1b` | 同 3000 样本，3ep，lr1e-4 | 73.01 | 同上协议缺陷 |
| strict GKD `gkd_full` | 全部 7473 题，2ep，lr1e-4 | 74.83 | 同上协议缺陷（boxed 50.6%） |
| **strict GKD `gkd_inst` (reverse KL)** | **7473 题 × 1ep，lr1e-4，加 `\boxed{}` 系统指令** | **76.72** | **boxed 率 97.3%**；协议修复后为 GKD 最高 |
| strict GKD `gkd_inst_fwd` (forward KL) | 同 `gkd_inst`，只换 KL 方向 | 75.36 | 方向消融：reverse 比 forward +1.36pp |
| GRPO from RFT (`grpo_rft`) | 4000q × G8 × 2ep，format + 正确性 reward | 75.89 | 起点 74.30 → +1.59 |
| GRPO from trft (`grpo_trft`) | 同上，起点 trft s42 | 76.19 | 起点 75.74 → +0.45 |
| **GRPO from gkd_inst (`grpo_gkd`)** | **同上，起点 `gkd_inst`（76.72）** | **77.10** | **当前最佳（boxed 97.6%）** |

主链：**base 70.89 → naive 60.35 → RFT 74.68 → trft 75.29 → gkd_inst 76.72 → grpo_gkd 77.10**。

## 2. epoch 曲线（SFT 迭代对比，规则同评测）

- trft：ep1 74.60 → **ep2 75.97** → ep3 75.74（3ep 略过拟合，2ep 峰）
- rft：ep1 74.07 → ep2 74.15 → ep3 74.30（3 项里稳步）
- 结论：教师蒸馏轨迹的收益主要在 ep2 到位；直接用 ep3 final 会略低于 best ckpt。

## 3. strict GKD（on-policy KL 蒸馏，不是离线教师蒸馏）

实现 `src/opd_gkd.py`：
1. 学生（当前 LoRA）用 vLLM 在 7473 道训练题上自采样（temp 1.0, k=1），每样本 1 条；
2. 对每条样本计算 **reverse KL(p_student || p_teacher)** 的 token logprob（学生 policy logits，教师为
   Qwen2.5-7B-Instruct 的 logits，按学生 vocab 截断：1.5B 151936 vs 7B 152064，实际 vocab 完全一致）；
3. 以 KL 为目标更新学生 LoRA（`--kl-mode reverse|forward`）。

关键事故与修复（**协议对齐教训**）：
- 早期 `opd_gkd.py` 未给学生系统提示加 `\boxed{}` 要求（RFT/trft 都有），导致模型输出格式漂移
  （boxed 率 39–50% vs 97%），分数虚低 2–4pp —— 错把「格式协议不一致」归因为「GKD 方法不行」。
- 修复：加 `--system "You are a helpful math assistant. Solve the problem step by step, and put the final answer inside \\boxed{}."`，
  `gkd_inst` 即追到 76.72（高于 trft 75.29、也是 GRPO 前最佳起点）。
- 方向消融：forward KL（mass-covering）75.36 < reverse KL 76.72 → 本题 GKD 用 reverse 更优。

## 4. GRPO（`src/gsm_grpo.py`）

- TRL `GRPOTrainer` + colocate vLLM；4000 题 × G=8 × 2 epochs；lr 1e-5，β 0.04；
  reward = 正确性 1.0 + format 0.1；起点 = 上表对应 SFT adapter（同 seed 42）。
- 三条 GRPO 结果（75.89 / 76.19 / 77.10）均与对应起点同 seed、同设置，可直接比较。

## 5. 复现（服务器 `huyx@10.181.9.166`，cwd=`src/`）

```bash
# 评测任一 ckpt
python eval_gsm.py --model exp/gsm_gkd_inst/final --out results/gsm8kplus/eval_gkd_inst.jsonl --gpu-mem 0.85
# 教师离线蒸馏数据（trft）
python tdistill_data.py ...            # → data/gsm8k_trft.jsonl（结果统计 results/opd_stats.json）
# strict GKD
python opd_gkd.py --n 7473 --k 1 --epochs 1 --lr 1e-4 --kl-mode reverse \
  --system "You are a helpful math assistant. Solve the problem step by step, and put the final answer inside \\boxed{}." \
  --out exp/gsm_gkd_inst --samples-cache exp/gsm_gkd_inst/samples.jsonl
# GRPO
python gsm_grpo.py --init exp/gsm_gkd_inst/final --out exp/gsm_grpo_gkd_s42 --seed 42
```

## 6. 文件索引

| 文件 | 作用 |
|---|---|
| `src/eval_gsm.py` | 统一评测（贪心，1319 题，输出 jsonl） |
| `src/gsm8k_eval.py` | 判分（已升级：`math_em.extract_boxed` 平衡花括号 + 数字兜底） |
| `src/tdistill_data.py` | 7B 教师采样 + 过滤 + 去重 → trft 数据（离线教师蒸馏，非 OPD） |
| `src/opd_gkd.py` | 学生自采样 + 教师 token 级 KL（`--kl-mode reverse/forward`，`--system`） |
| `src/train_sft_gsm.py` | 统一 SFT/LoRA 训练脚本（naive / rft / trft 复用） |
| `src/gsm_grpo.py` | GRPO（TRL GRPOTrainer colocate vLLM） |
| `src/results/gsm8kplus/*.jsonl` | 全部评测/ckpt 曲线原始逐题结果（47MB，不入库） |

## 7. 待办 / 未完成

- McNemar 配对检验（trft vs rft、gkd_inst vs trft、grpo_gkd vs gkd_inst）与误差类型细分（CoT 长度、pass@k）；
- 如果继续：gkd_inst 2ep / lr5e-5 小迭代、grpo_gkd 第 2 seed；
- 现有结论足够支撑简历叙事：**「侵蚀 → RFT 修复 → 教师蒸馏 → on-policy GKD（发现并修协议 bug）→ GRPO」** 主线。
## 8. 补充统计：配对 McNemar / 误差类型 / CoT 长度（CPU，2026-12-31）

> 数据：`src/results/gsm8kplus/eval_*.jsonl`（GSM8K test 1319，贪心，`\boxed{}` 严格判分，按题号 idx 配对）。`trft_s42` = `eval_opd_s42.jsonl`（旧名 legacy）。pass@k 需多次采样，本协议只有贪心单条，未算。

### 8.1 配对 McNemar（exact binomial，双侧）

| A vs B | n | A EM | B EM | Δ(pp) | A胜/B胜 | p |
|---|---|---|---|---|---|---|
| naive_s42 vs base | 1319 | 59.89 | 70.89 | -10.99 | 128/273 | 3.58e-13 |
| rft_s42 vs naive_s42 | 1319 | 74.30 | 59.89 | +14.40 | 290/100 | 1.463e-22 |
| trft_s42 vs rft_s42 | 1319 | 75.74 | 74.30 | +1.44 | 104/85 | 0.1903 |
| gkd_inst vs base | 1319 | 76.72 | 70.89 | +5.84 | 146/69 | 1.627e-07 |
| gkd_inst vs trft_s42 | 1319 | 76.72 | 75.74 | +0.99 | 77/64 | 0.3122 |
| gkd_inst vs rft_s42 | 1319 | 76.72 | 74.30 | +2.43 | 111/79 | 0.02426 |
| gkd_inst_fwd vs gkd_inst | 1319 | 75.36 | 76.72 | -1.36 | 61/79 | 0.1505 |
| grpo_rft vs rft_s42 | 1319 | 75.89 | 74.30 | +1.59 | 67/46 | 0.05943 |
| grpo_trft vs trft_s42 | 1319 | 76.19 | 75.74 | +0.45 | 50/44 | 0.6063 |
| grpo_gkd vs gkd_inst | 1319 | 77.10 | 76.72 | +0.38 | 53/48 | 0.6908 |
| grpo_gkd vs base | 1319 | 77.10 | 70.89 | +6.22 | 145/63 | 1.277e-08 |

### 8.2 误差类型（错题中无 `\boxed{}` 比例）与 CoT 长度（预测字符数）

| arm | n | EM% | 错题数 | 错题无boxed% | 均值字符 | 正确均值 | 错误均值 |
|---|---|---|---|---|---|---|---|
| base | 1319 | 70.89 | 384 | 40.4 | 963 | 914 | 1081 |
| naive_s42 | 1319 | 59.89 | 529 | 3.4 | 255 | 219 | 307 |
| rft_s42 | 1319 | 74.30 | 339 | 8.6 | 957 | 911 | 1091 |
| trft_s42 | 1319 | 75.74 | 320 | 8.4 | 1015 | 967 | 1163 |
| gkd_inst | 1319 | 76.72 | 307 | 10.1 | 1015 | 974 | 1150 |
| gkd_inst_fwd | 1319 | 75.36 | 325 | 12.9 | 1014 | 966 | 1160 |
| grpo_rft | 1319 | 75.89 | 318 | 8.2 | 963 | 919 | 1101 |
| grpo_trft | 1319 | 76.19 | 314 | 6.7 | 993 | 951 | 1126 |
| grpo_gkd | 1319 | 77.10 | 302 | 9.9 | 1007 | 962 | 1159 |
