# -*- coding: utf-8 -*-
"""Route-token 格式 SFT 热身（从 A3 adapter 继续训练，保留其 LoRA 权重）。

用法：
  python route_sft.py --data data/rl_v17/sft_route_mixA3.jsonl --out exp/route_sft_a3 --epochs 1 --lr 5e-5
"""
import argparse, json, os, shutil
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTTrainer, SFTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/rl_v17/sft_route_mixA3.jsonl")
ap.add_argument("--base", default="exp/qwen1.5b_untied")
ap.add_argument("--init", default="exp/a3_tir_s101/final", help="起始 adapter（继续训练）")
ap.add_argument("--out", default="exp/route_sft_a3")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--seed", type=int, default=101)
ap.add_argument("--max-length", type=int, default=6144)
args = ap.parse_args()
set_seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

train_ds = load_dataset("json", data_files=args.data, split="train")
print(f"[data] {len(train_ds)} rows <- {args.data}", flush=True)

cfg = SFTConfig(
    output_dir=args.out,
    save_strategy="no",
    save_steps=1000000,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    num_train_epochs=args.epochs,
    bf16=True,
    logging_steps=2,
    eos_token="<|im_end|>",
    assistant_only_loss=True,
    packing=False,
    max_length=args.max_length,
    report_to="none",
    seed=args.seed,
)

trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=train_ds,
    processing_class=tok,
)
trainer.train()
os.makedirs(args.out, exist_ok=True)
trainer.save_model(os.path.join(args.out, "final"))
# 复制 tokenizer 文件（lora_resolve/AutoTokenizer 需要）
for fn in ["tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"]:
    src = os.path.join(args.out, "final", fn)
    if not os.path.exists(src):
        for cand in [os.path.join(args.init, fn), os.path.join(args.base, fn)]:
            if os.path.exists(cand):
                shutil.copy(cand, src); break
json.dump(getattr(trainer.state, "log_history", []), open(os.path.join(args.out, "train_metrics.json"), "w"), ensure_ascii=False, indent=1)
print(f"[done] -> {args.out}/final", flush=True)
