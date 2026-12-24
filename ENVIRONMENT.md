# 环境（双环境分离：训练 / 评测）

本项目的硬性约定：**训练与推理评测用两个独立 conda 环境**，避免 vLLM 依赖把训练栈的 transformers 降级（踩过的坑见 `results/FAILURE_ANALYSIS.md`）。
评测（greedy）必须与训练后模型的 tokenizer 序列化协议一致；跨环境对齐后才有可比性。

## align（训练 + colocate vLLM rollout + 采样）

| 包 | 版本 |
|---|---|
| python | 3.11 |
| torch | 2.11.0+cu128 |
| transformers | 5.16.1 |
| trl | 1.12.0 |
| peft | 0.20.0 |
| accelerate | 1.14.0 |
| datasets | 5.0.1 |
| vllm | 0.20.1 |
| sympy | 1.14.0 |
| numpy | 2.4.6 |

## align-eval（仅评测）

| 包 | 版本 |
|---|---|
| torch | 2.11.0 |
| transformers | 4.57.6 |
| vllm | 0.20.1 |
| datasets | 5.0.1 |

## 硬件

- 单卡 RTX 5090 32G 可跑完整 SFT（LoRA）与评测；采样 / GRPO colocate 可用 `--gpu-mem` 控显存。
- 4 个 SFT 臂 + 20 套评测在单卡上约 78 分钟（见 `run_v16_gate1.sh` 日志）。

## 路径约定

- 脚本内的 `PY=${PY:-python}`、相对 `cd "$(dirname "$0")"`：先 `conda activate align` 再跑脚本即可。
- 基座模型：`Qwen/Qwen2.5-1.5B-Instruct`（本地 HF cache）；SFT 基座用 `exp/qwen1.5b_untied`
  （`lm_head = embed.clone()` 解除 tied 权重，规避 peft merge 的 tied 损坏；见 `src/agent_rl/env_rollout.py` 与 FAILURE_ANALYSIS）。
- LoRA merge 缓存：`exp/_merged_cache/`（由 `lora_resolve.py` 自动维护，评测/采样无需手工合并）。
