# -*- coding: utf-8 -*-
"""GSM8K-plus SFT：与旧 sft_lora.py 同超参，加 argparse + --seed；基座默认用 untied（merge 无损）。

用法（src/ 下，align 环境）：
  python train_sft_gsm.py --data data/gsm8k_sft_train.jsonl --out exp/gsm_naive_s42 --seed 42
  python train_sft_gsm.py --data data/gsm8k_opd.jsonl        --out exp/gsm_opd_s101 --seed 101
"""
import argparse
import os

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="agent_rl/exp/qwen1.5b_untied")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    args = ap.parse_args()

    train_ds = load_dataset("json", data_files=args.data, split="train")
    peft_config = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                             task_type="CAUSAL_LM")
    cfg = SFTConfig(
        output_dir=args.out,
        save_strategy="epoch",
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        bf16=True,
        logging_steps=10,
        eos_token="<|im_end|>",
        completion_only_loss=True,
        packing=False,
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=train_ds, peft_config=peft_config)
    trainer.train()
    out_final = os.path.join(args.out, "final")
    os.makedirs(out_final, exist_ok=True)
    trainer.model.save_pretrained(out_final)
    tok = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    if tok is not None:
        tok.save_pretrained(out_final)
    print("TRAIN_DONE ->", out_final, flush=True)


if __name__ == "__main__":
    main()
