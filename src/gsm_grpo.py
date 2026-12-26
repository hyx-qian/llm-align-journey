# -*- coding: utf-8 -*-
"""GSM8K 补强：GRPO（旧 grpo_smoke_v2 的参数化版）。

- 起点：任意 SFT adapter（--init exp/gsm_rft_s42/final）；基座 = agent_rl/exp/qwen1.5b_untied（untied）
- 数据：data/gsm8k_grpo_train_4k.jsonl（prompt + gold_answer；不存在自动生成）
- 奖励：reward_correct(1.0) + reward_format(0.1)（旧 v2 设置）
- 训练：GRPOTrainer + colocate vLLM，num_generations=8, beta=0.04, lr 1e-5, epochs 2
用法（src/ 下，align 环境）：
  CUDA_VISIBLE_DEVICES=0 python gsm_grpo.py --init exp/gsm_rft_s42/final --out exp/gsm_grpo_rft_s42 --seed 42
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

BASE = "agent_rl/exp/qwen1.5b_untied"


def build_dataset(n, path):
    if os.path.exists(path):
        from datasets import load_dataset
        return load_dataset("json", data_files=path, split="train")
    rows = []
    for l in open("data/gsm8k_sft_train.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        rows.append({"prompt": r["prompt"], "gold_answer": r["completion"][0]["content"]})
        if n and len(rows) >= n:
            break
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from datasets import load_dataset
    return load_dataset("json", data_files=path, split="train")


def _to_text(c):
    return "".join(m.get("content", "") for m in c) if isinstance(c, list) else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="SFT adapter dir, e.g. exp/gsm_rft_s42/final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/gsm8k_grpo_train_4k.jsonl")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.25, help="vLLM colocate gpu_memory_utilization")
    args = ap.parse_args()

    import gsm8k_eval
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from trl import GRPOTrainer, GRPOConfig

    ds = build_dataset(args.n, args.data)

    def reward_correct(completions, gold_answer, **kw):
        return [1.0 if gsm8k_eval.score(_to_text(c), g) else 0.0
                for c, g in zip(completions, gold_answer)]

    def reward_format(completions, **kw):
        return [1.0 if "\\boxed" in _to_text(c) else 0.0 for c in completions]

    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.init, is_trainable=True)

    cfg = GRPOConfig(
        output_dir=args.out,
        save_strategy="steps", save_steps=100,
        num_generations=args.g,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_completions_to_print=2,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr,
        beta=args.beta,
        epsilon=0.2,
        num_iterations=1,
        use_vllm=True, vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.gpu_mem,
        reward_weights=[1.0, 0.1],
        bf16=True,
        logging_steps=5,
        num_train_epochs=args.epochs,
        seed=args.seed,
        report_to="none",
    )
    trainer = GRPOTrainer(model=model, args=cfg, train_dataset=ds,
                          reward_funcs=[reward_correct, reward_format])
    trainer.train()
    fin = os.path.join(args.out, "final")
    os.makedirs(fin, exist_ok=True)
    model.save_pretrained(fin)
    for fn in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "vocab.json", "merges.txt"]:
        src = os.path.join(BASE, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(fin, fn))
    print("GRPO_DONE ->", fin, flush=True)


if __name__ == "__main__":
    main()
