# -*- coding: utf-8 -*-
"""严格 on-policy 蒸馏（GKD 式，7B 教师 -> 1.5B 学生）for GSM8K。

流程（一轮）：
  1) 学生自己采样：用 vLLM 对 GSM8K train 前 n 题 × k 条（temp=1.0, max_tokens 512）；
  2) 教师逐 token 监督：对每条学生序列（prompt+response+eos），
     教师给 log p_t(·|prefix)，学生给 log p_s(·|prefix)，
     loss = reverse KL  mean_t sum_v p_s(v)(log p_s(v) - log p_t(v))（只算 response 位置）；
  3) LoRA 更新学生；保存 <out>/final；可把 final 作为下一轮学生再跑（迭代 on-policy）。

用法（src/ 下，align 环境）：
  CUDA_VISIBLE_DEVICES=1 python opd_gkd.py --n 3000 --k 1 --out exp/gsm_gkd_r1 --lr 5e-5 --epochs 1
  # 第二轮：--student exp/gsm_gkd_r1/final --out exp/gsm_gkd_r2
冒烟：--n 16 --max-steps 2 --out /tmp/gkd_smoke
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "agent_rl"))


def load_questions(path, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows[:n] if n else rows


def sample_student(student_path, rows, k, temp, max_tokens, gpu_mem, cache, sys_prompt=""):
    if cache and os.path.exists(cache):
        return [json.loads(l) for l in open(cache, encoding="utf-8") if l.strip()]
    from vllm import LLM, SamplingParams
    # student_path: 模型目录或 adapter（adapter -> merge via lora_resolve）
    is_ad = os.path.isfile(os.path.join(student_path, "adapter_config.json")) or \
        os.path.isfile(os.path.join(student_path, "final", "adapter_config.json"))
    if is_ad:
        from lora_resolve import resolve_model
        student_path = resolve_model(student_path, base=os.path.join(HERE, "agent_rl/exp/qwen1.5b_untied"),
                                     cache_dir=os.path.join(HERE, "agent_rl/exp/_merged_cache"))
    llm = LLM(model=student_path, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
              max_model_len=4096, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(n=k, temperature=temp, max_tokens=max_tokens)
    if sys_prompt:
        convs = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["prompt"][0]["content"]}] for r in rows]
    else:
        convs = [[{"role": "user", "content": r["prompt"][0]["content"]}] for r in rows]
    outs = llm.chat(convs, sp)
    samples = []
    for r, o in zip(rows, outs):
        q = r["prompt"][0]["content"]
        gold = r["completion"][0]["content"]
        for c in o.outputs:
            samples.append({"question": q, "gold": gold, "resp": c.text})
    del llm
    torch.cuda.empty_cache()
    if cache:
        with open(cache, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gsm8k_sft_train.jsonl")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--student", default="agent_rl/exp/qwen1.5b_untied")
    ap.add_argument("--teacher", default="/home/huyx/models/qwen2.5-7b-instruct")
    ap.add_argument("--out", default="exp/gsm_gkd_r1")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.55)
    ap.add_argument("--samples-cache", default="")
    ap.add_argument("--kl-mode", default="reverse", choices=["reverse", "forward"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--system", default="", help="optional system prompt (e.g. boxed instruction)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cache = args.samples_cache or os.path.join(args.out, "samples.jsonl")

    rows = load_questions(args.data, args.n)
    t0 = time.time()
    samples = sample_student(args.student, rows, args.k, args.temp, args.max_tokens,
                             args.gpu_mem, cache, args.system)
    print(f"[sample] {len(samples)} student rollouts in {time.time()-t0:.0f}s -> {cache}", flush=True)

    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.student if not os.path.isfile(
        os.path.join(args.student, "adapter_config.json")) else args.teacher)
    # teacher
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16).cuda()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    # student: base + LoRA
    base = AutoModelForCausalLM.from_pretrained("agent_rl/exp/qwen1.5b_untied",
                                                torch_dtype=torch.bfloat16).cuda()
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    student = get_peft_model(base, lcfg)
    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)

    def encode(s):
        msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [{"role": "user", "content": s["question"]}]
        prompt = tok.apply_chat_template(msgs,
                                         add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tok(s["resp"], add_special_tokens=False)["input_ids"]
        eos = tok.eos_token_id if tok.eos_token_id is not None else 151645
        ids = (p_ids + r_ids + [eos])[: args.max_len]
        if len(ids) <= len(p_ids) + 1:
            return None
        return ids, len(p_ids)

    # 准备编码
    enc = []
    for s in samples:
        e = encode(s)
        if e:
            enc.append(e)
    print(f"[data] encoded {len(enc)}/{len(samples)} samples; total response toks ~{sum(len(x[0])-x[1] for x in enc)}", flush=True)

    import random
    rng = random.Random(args.seed)
    idx = list(range(len(enc)))
    step = 0
    losses = []
    kl_inds = []
    for ep in range(int(max(1, round(args.epochs)))):
        rng.shuffle(idx)
        opt.zero_grad()
        for bi, i in enumerate(idx):
            ids, plen = enc[i]
            x = torch.tensor([ids], device="cuda")
            T = len(ids)
            with torch.no_grad():
                lt = teacher(input_ids=x).logits[0, plen - 1:T - 1].float()  # [L,V]
                log_pt = F.log_softmax(lt, dim=-1)
                del lt
            ls = student(input_ids=x).logits[0, plen - 1:T - 1].float()
            log_ps = F.log_softmax(ls, dim=-1)
            # vocab 大小不同（1.5B=151936, 7B=152064）：教师已在全词表上 log_softmax，
            # 学生只在前 Vs 个 token 上有概率质量，直接截到 Vs 即为 KL 定义（补集概率乘 0）
            if log_pt.shape[-1] != log_ps.shape[-1]:
                log_pt = log_pt[:, :log_ps.shape[-1]]
            if args.kl_mode == "reverse":
                kl = (log_ps.exp() * (log_ps - log_pt)).sum(-1)
            else:
                kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1)
            loss = kl.mean()
            (loss / args.accum).backward()
            losses.append(float(loss.detach()))
            # top1 agreement between student and teacher (diagnostic)
            with torch.no_grad():
                agree = (ls.argmax(-1) == log_pt.argmax(-1)).float().mean().item()
                kl_inds.append(agree)
            if (bi + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == 1:
                    print(f"[ep{ep}] step {step} ({bi+1}/{len(idx)}) kl={sum(losses[-50:])/min(len(losses),50):.4f} agree={sum(kl_inds[-50:])/min(len(kl_inds),50):.3f}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    # 余下梯度
    opt.step()
    fin = os.path.join(args.out, "final")
    os.makedirs(fin, exist_ok=True)
    student.save_pretrained(fin)
    # copy tokenizer files (lora_resolve/eval needs tokenizer in adapter dir)
    import shutil
    for fn in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
        src_f = os.path.join("agent_rl/exp/qwen1.5b_untied", fn)
        if os.path.exists(src_f):
            shutil.copy(src_f, os.path.join(fin, fn))
    maybe_tok = getattr(student, "tokenizer", None)
    json.dump({"mode": "gkd_opd", "kl_mode": args.kl_mode, "n_samples": len(enc),
               "lr": args.lr, "epochs": args.epochs, "student_init": args.student,
               "teacher": args.teacher, "steps": step, "mean_kl": sum(losses)/max(1,len(losses)),
               "mean_agree": sum(kl_inds)/max(1,len(kl_inds)),
               "seed": args.seed}, open(os.path.join(args.out, "train_meta.json"), "w"), ensure_ascii=False, indent=1)
    print("GKD_DONE", args.out, "mean_kl", round(sum(losses)/max(1,len(losses)), 4), flush=True)


if __name__ == "__main__":
    main()
