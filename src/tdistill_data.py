# -*- coding: utf-8 -*-
"""GSM8K-plus / 教师离线蒸馏数据（teacher-RFT；不是严格 on-policy distillation/GKD）：
教师对 GSM8K train 7473 生成 CoT，按正确性过滤后 SFT。

用法（align 环境，src/ 下或任意目录，脚本自行 chdir 到 src/）：
  python gsm8k_plus/opd_teacher_gen.py --n 16 --k 1 --out data/gsm8k_opd_raw.jsonl --keep-out data/gsm8k_opd.jsonl
  python gsm8k_plus/opd_teacher_gen.py --n 7473 --k 2 --temp 0.6 --out data/gsm8k_opd_raw.jsonl --keep-out data/gsm8k_opd.jsonl

过滤规则（与 RFT 对齐）：score(pred, gold) 正确 且 含 \\boxed{}；每题去重（前 50 字符相同算重复）最多保留 MAX_KEEP 条。
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
os.chdir(SRC)
sys.path.insert(0, SRC)

import gsm8k_eval  # noqa: E402

TEACHER = "/home/huyx/models/qwen2.5-7b-instruct"
SYS = "You are a helpful math assistant. Solve the problem step by step, and put the final answer inside \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="只用前 n 题（0=全部 7473）")
    ap.add_argument("--k", type=int, default=2, help="每题采样条数")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-keep", type=int, default=2)
    ap.add_argument("--gpu-mem", type=float, default=0.60)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--data", default="data/gsm8k_sft_train.jsonl")
    ap.add_argument("--out", default="data/gsm8k_opd_raw.jsonl")
    ap.add_argument("--keep-out", default="data/gsm8k_opd.jsonl")
    ap.add_argument("--stats-out", default="results/gsm8k_plus_opd_stats.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.n:
        rows = rows[: args.n]
    print(f"questions={len(rows)} k={args.k} temp={args.temp} teacher={args.teacher}", flush=True)

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=args.teacher, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=4096, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(n=args.k, temperature=args.temp, top_p=args.top_p,
                        max_tokens=args.max_tokens)
    convs = [[{"role": "system", "content": SYS}, ex["prompt"][0]] for ex in rows]
    outs = llm.chat(convs, sp)
    print(f"generated {len(outs)} in {time.time()-t0:.1f}s", flush=True)

    kept = defaultdict(list)
    raw_f = open(args.out, "w", encoding="utf-8")
    n_ok = n_boxed = n_noboxed_ok = 0
    for qi, (ex, o) in enumerate(zip(rows, outs)):
        gold = ex["completion"][0]["content"]
        seen = set()
        for j, cand in enumerate(o.outputs):
            txt = cand.text
            ok = gsm8k_eval.score(txt, gold)
            hb = "\\boxed" in txt
            raw_f.write(json.dumps({"qid": qi, "j": j, "question": ex["prompt"][0]["content"],
                                    "gold": gold, "text": txt, "correct": bool(ok),
                                    "has_boxed": bool(hb)}, ensure_ascii=False) + "\n")
            n_ok += int(ok)
            n_boxed += int(hb)
            if ok and hb:
                sig = re.sub(r"\s+", " ", txt).strip()[:200]
                if sig in seen:
                    continue
                seen.add(sig)
                if len(kept[qi]) < args.max_keep:
                    kept[qi].append(txt)
            elif ok and not hb:
                n_noboxed_ok += 1
    raw_f.close()

    n_keep = 0
    lens = []
    with open(args.keep_out, "w", encoding="utf-8") as f:
        for qi in sorted(kept):
            ex = rows[qi]
            for txt in kept[qi]:
                f.write(json.dumps({"prompt": ex["prompt"],
                                    "completion": [{"role": "assistant", "content": txt}]},
                                   ensure_ascii=False) + "\n")
                n_keep += 1
                lens.append(len(txt))
    cov = len(kept) / len(rows)
    stats = {"n_questions": len(rows), "k": args.k, "temp": args.temp,
             "n_gen": len(rows) * args.k, "n_correct_rollouts": n_ok,
             "n_correct_has_boxed": n_boxed, "n_correct_no_boxed": n_noboxed_ok,
             "n_kept": n_keep, "coverage_questions": len(kept),
             "coverage_rate": round(cov, 4),
             "mean_chars_kept": round(sum(lens) / max(1, len(lens)), 1),
             "teacher": args.teacher, "sys": SYS}
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    json.dump(stats, open(args.stats_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
