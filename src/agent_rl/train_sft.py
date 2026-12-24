# -*- coding: utf-8 -*-
"""T1 冷启动 SFT（v9 双场景版，2026-11-30 加 CLI）。

【改动】只加命令行参数（data/out/model/epochs/lr），训练逻辑不变。
【用法】
  python train_sft.py --data data/sympy_traj_400.jsonl --out exp/t1_sympy --epochs 3
"""
import argparse

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/sympy_traj_400.jsonl")
parser.add_argument("--out", default="exp/t1_sympy_untied")
parser.add_argument("--model", default="exp/qwen1.5b_untied")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--grad-accum", type=int, default=4)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

from transformers import set_seed as _set_seed
_set_seed(args.seed)

peft_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    modules_to_save=["embed_tokens", "lm_head"],
    task_type="CAUSAL_LM",
)

train_ds = load_dataset("json", data_files=args.data, split="train")
print(f"[data] {len(train_ds)} 条 <- {args.data}")

cfg = SFTConfig(
    output_dir=args.out,
    save_strategy="no",
    save_steps=1000000,
    save_total_limit=10,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    num_train_epochs=args.epochs,
    bf16=True,
    logging_steps=2,
    eos_token="<|im_end|>",
    assistant_only_loss=True,
    packing=False,
    max_length=6144,
    report_to="none",
    seed=args.seed,
)

trainer = SFTTrainer(
    model=args.model,
    args=cfg,
    train_dataset=train_ds,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model(args.out + "/final")

# 训练指标落盘（loss/entropy 曲线，便于事后分析）
import json as _json
hist = getattr(trainer.state, "log_history", [])
with open(args.out + "/train_metrics.json", "w", encoding="utf-8") as _f:
    _json.dump(hist, _f, ensure_ascii=False, indent=1)
print(f"[metrics] -> {args.out}/train_metrics.json")
print(f"[done] -> {args.out}/final")

def _mask_tool_turns(example, tokenizer):
    """把 completion 里 role=="tool" 的 token 置 -100（不算 loss），防模型学编造工具结果。"""
    prompt_msgs = example["prompt"]
    comp = example.get("completion") or []
    if not comp:
        return {"labels": [], "input_ids": [], "attention_mask": []}

    # 拼完整 chat
    full = prompt_msgs + comp
    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, tokenize=True)
    full_ids = tokenizer.apply_chat_template(
        full, add_generation_prompt=False, tokenize=True)

    labels = list(full_ids)
    # prompt 部分不算 loss
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100

    # 逐段标记 role=="tool" 的 token 为 -100
    # 通过逐段渲染定位：先渲染 prompt+asst/tool 前缀，比较长度
    cur = list(prompt_msgs)
    for seg in comp:
        cur.append(seg)
        end_ids = tokenizer.apply_chat_template(cur, add_generation_prompt=False, tokenize=True)
        if seg.get("role") == "tool":
            prev_ids = tokenizer.apply_chat_template(cur[:-1], add_generation_prompt=False, tokenize=True)
            start = min(len(prev_ids), len(labels))
            end = min(len(end_ids), len(labels))
            for i in range(start, end):
                labels[i] = -100
    return {"input_ids": full_ids, "labels": labels,
            "attention_mask": [1] * len(full_ids)}
