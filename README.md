# LLM 后训练全流程研究：单轮 RLVR（GSM8K）

> **Qwen2.5-1.5B-Instruct ｜ SFT → RFT → 离线教师蒸馏(TSFT) → GKD → GRPO ｜ GSM8K 客观评测 ｜ 全程排障留档**
> 一个从零手写底层到完整后训练闭环的项目：先搭 SFT / RFT / DPO / GRPO 管线，再用可验证奖励把方法逐一对比——
> 完整实验数据见 [`src/results/RESULTS_gsm8k_plus.md`](src/results/RESULTS_gsm8k_plus.md)，早期结果见 [`results/RESULTS.md`](results/RESULTS.md) 与 [`results/FAILURE_ANALYSIS.md`](results/FAILURE_ANALYSIS.md)。

## 🎯 主结果：GSM8K-plus 训练链（统一评测协议：test 1319，贪心，`\boxed{}` 严格判分）

| 阶段 | 训练数据 / 设置 | GSM8K test EM (%) | Δ vs base |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct (base) | — | 70.89 | — |
| naive SFT (3 seeds) | 官方短 CoT（7473 条）× 3ep，lr1e-4 | 60.35 ± 0.58 | −10.54 **侵蚀** |
| RFT-SFT (3 seeds) | 自产判对数据（5463 条）× 3ep | 74.68 ± 0.75 | +3.79 |
| teacher-RFT / TSFT（3 seeds） | 7B 教师采样+过滤（8784 条）× 3ep | 75.29 ± 0.54 | +4.40 |
| **strict GKD `gkd_inst`（reverse KL）** | 学生自采样 7473 题 × 1ep，加 `\boxed{}` 系统指令 | **76.72** | +5.83 |
| strict GKD forward KL `gkd_inst_fwd` | 同上，仅换 KL 方向 | 75.36 | +4.47 |
| GRPO from RFT | 4000 题 × G=8 × 2ep，format+正确性 reward | 75.89 | +5.00 |
| GRPO from trft | 同上，起点 trft s42 | 76.19 | +5.30 |
| **GRPO from gkd_inst** | 同上，起点 `gkd_inst` | **77.10** | **+6.21** |

主链：**base 70.89 → naive 60.35 → RFT 74.68 → trft 75.29 → gkd_inst 76.72 → grpo_gkd 77.10**（boxed 合规率 97%+）。

> 早期（2026-10）用旧协议（旧评测集/旧抽取）得到的 base 68.16 / naive 60.58 / RFT 73.46 / GRPO 75.21 保留在 `results/RESULTS.md`，与上表不可直接对比。

## 🔍 四个核心发现

**1. 朴素 SFT 侵蚀强基座（−10.54）**
官方短 CoT（短、浅、风格单一）3 epoch 后系统性退化；r8 与 r16 结果完全一致 → 对照实验排除秩因素，定位数据因素。

**2. 数据质量决定 SFT 成败（RFT +3.79 / TSFT +4.40）**
训练管线、超参、评测协议全部不变，唯一变量是数据来源——换成本模型自采样 + 可验证 reward 过滤的数据（RFT）或 7B 教师过滤轨迹（TSFT）后回升并超过 base。

**3. 严格 GKD（reverse KL）是本项目最强单步 SFT（76.72）**
学生 on-policy 自采样 + 教师逐 token 监督（reverse KL，`src/opd_gkd.py`）；方向消融 forward KL 75.36 < reverse 76.72。
**协议对齐教训**：早期未给学生 `\boxed{}` 指令 → boxed 率仅 39–50%，分数虚低 2–4pp，被误归因为“GKD 不行”；补上系统指令后追到 76.72。

**4. GRPO 接力：从最强蒸馏起点继续 RLVR 效果最好（77.10）**
同一 GRPO 配方下：from RFT 75.89、from trft 76.19、**from gkd_inst 77.10**；RL 奖励 = 正确性 1.0 + format 0.1。

## 🧯 排障档案（工程能力证据）

- `merge_and_unload()` 权重损坏 → 决定性对照实验（同一 adapter：vLLM 原生加载 69% vs 合并后 44%）→ 评测全面改走原生 LoRA 路径
- 评测协议一致性：tokenizer 序列化/读取端错位 → 权重与 tokenizer 分离加载
- vLLM 依赖地狱（transformers 被自动降级）→ 训练/推理环境分离 → GRPO colocate 场景下的受控合并 SOP
- GKD 协议事故：缺少 `\boxed{}` 指令导致格式漂移，被误判为方法失败 → 加系统指令后 76.72（`src/results/RESULTS_gsm8k_plus.md` §3）
- 共享服务器资源事件（sshd 假死 / OOM 查案 / swap 风暴）→ 自保三件套流程化

## 📁 仓库结构

```
├── src/                      # 全部管线代码（运行时 cwd=src）
│   ├── gsm8k_sft_data.py     # 官方 CoT → SFT 格式（\boxed 契约）
│   ├── sft_lora.py           # SFT（r8/r16，W2 历史版）
│   ├── rft_data.py           # 拒绝采样数据管线
│   ├── sft_lora_rft.py       # RFT 训练（历史版）
│   ├── dpo_data.py           # 偏好对构建（native-boxed 过滤）
│   ├── tdistill_data.py      # 教师离线蒸馏（TSFT）数据：7B 采样+过滤 → SFT jsonl
│   ├── opd_gkd.py            # 严格 GKD：学生自采样 + reverse/forward KL
│   ├── train_sft_gsm.py      # 统一 SFT 入口（naive / rft / trft / gkd）
│   ├── gsm_grpo.py           # GRPO（GRPOTrainer + colocate vLLM）
│   ├── eval_gsm.py           # 统一评测（GSM8K test 1319，greedy，\boxed 严格判分）
│   ├── gsm8k_eval.py         # 判分与抽取（math_em.extract_boxed）
│   ├── math_em.py / lora_resolve.py   # 从 agent 项目复用的判分、adapter 合并工具
│   ├── results/RESULTS_gsm8k_plus.md  # 全表 + epoch 曲线 + GKD 复盘 + 复现命令
│   └── results/opd_stats.json
├── results/                  # 早期（旧协议）评测明细 + RESULTS.md + 失败分析
└── exp/                      # checkpoint（不进 git）
```

## ⚡ 快速复现

```bash
# 环境：align（训练 + colocate rollout）
cd src
# 0) 数据（需自备 data/gsm8k_*.jsonl 与 exp/qwen1.5b_untied，见 RESULTS_gsm8k_plus.md）
python tdistill_data.py --n 7473 --k 2 --temp 0.6 --out data/gsm8k_opd_raw.jsonl --keep-out data/gsm8k_trft.jsonl
python train_sft_gsm.py --data data/gsm8k_trft.jsonl --out exp/gsm_trft_s42 --seed 42
# 1) 严格 GKD（reverse KL）
python opd_gkd.py --n 7473 --k 1 --out exp/gsm_gkd_inst --kl-mode reverse \
  --system "You are a helpful math assistant. Solve the problem step by step, and put the final answer inside \\boxed{}."
# 2) GRPO from GKD
python gsm_grpo.py --init exp/gsm_gkd_inst/final --out exp/gsm_grpo_gkd_s42 --seed 42
# 3) 评测
python eval_gsm.py --model exp/gsm_grpo_gkd_s42/final --out results/gsm8kplus/eval_grpo_gkd.jsonl --gpu-mem 0.85
```

## 环境

- align：训练 + colocate vLLM rollout（TRL 1.12 / transformers 5.16.1 / peft 0.20.0 / torch 2.11+cu128）
- align-eval：评测专用栈（vLLM 0.20.1 + transformers 4.57.6，跨 run 协议一致性）
- 硬件：RTX 5090 32G（单卡训练 + colocate）

> 多轮工具调用 Agent（TIR / Agent RL）项目在分支 **`agent-rl-tir`** 上开发（SFT 冷启动/路由/多教师离线蒸馏 + GRPO v5 84.59 + route-first v7）。
