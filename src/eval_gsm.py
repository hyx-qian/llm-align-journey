# -*- coding: utf-8 -*-
"""GSM8K-plus / 统一评测：GSM8K test 1319，vLLM 贪心，\\boxed{} 判分。

模型可以是：(a) 完整模型目录（base 或 merged），(b) LoRA adapter（exp/.../final 或 checkpoint-xxx），
adapter 会自动 merge 到缓存（agent_rl/lora_resolve.py，untied 基座），不手工 merge。

用法（align 环境）：
  python gsm8k_plus/eval_gsm.py --model exp/gsm8kplus_opd_s42/final --out results/gsm8kplus/eval_opd_s42.jsonl
  python gsm8k_plus/eval_gsm.py --model Qwen/Qwen2.5-1.5B-Instruct --n 200 --out /tmp/quick.jsonl
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
AGENT_RL = os.path.join(SRC, "agent_rl")
os.chdir(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, AGENT_RL)

import gsm8k_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/gsm8k_sft_test.jsonl")
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--base", default=os.path.join(AGENT_RL, "exp/qwen1.5b_untied"),
                    help="LoRA merge 用的基座（仅当 --model 是 adapter 目录时生效）")
    args = ap.parse_args()

    m = args.model
    is_adapter = os.path.isfile(os.path.join(m, "adapter_config.json")) or \
        os.path.isfile(os.path.join(m, "final", "adapter_config.json"))
    if is_adapter:
        from lora_resolve import resolve_model
        m = resolve_model(m, base=args.base,
                          cache_dir=os.path.join(AGENT_RL, "exp", "_merged_cache"))
        print(f"[merge] adapter -> {m}", flush=True)

    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()][: args.n]
    convs = [[ex["prompt"][0]] for ex in rows]

    t0 = time.time()
    llm = LLM(model=m, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=4096, enforce_eager=True, disable_log_stats=True)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    outs = llm.chat(convs, sp)

    res = []
    correct = 0
    for i, (ex, o) in enumerate(zip(rows, outs)):
        pred = o.outputs[0].text
        gold = ex["completion"][0]["content"]
        ok = bool(gsm8k_eval.score(pred, gold))
        correct += int(ok)
        res.append({"idx": i, "q": ex["prompt"][0]["content"], "pred": pred, "gold": gold,
                    "correct": ok})
    acc = correct / len(res)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"ACC={acc:.4f} ({correct}/{len(res)}) model={args.model} time={time.time()-t0:.0f}s -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
