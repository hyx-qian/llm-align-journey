# -*- coding: utf-8 -*-
"""Gate1：用同格式 easy 心算负样本替换跨域 mental 的 SFT 数据构建（T2e / T3e）。"""
import argparse
import json
import os
import random

from env_tool_doc import DOCS
from build_sft_data import pick_tool, pick_mental, write_jsonl


def has_tool_ep(r):
    return any(m.get("role") == "user" and "<tool_result>" in (m.get("content") or "") for m in r["completion"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool-traj", default="data/tooltasks_v3/traj_train_forced_s101_g8.jsonl")
    ap.add_argument("--easy-traj", default="data/tooltasks_v3/traj_easy_none_s101_g8.jsonl")
    ap.add_argument("--fallback-mental", default="data/tooltasks_v3/traj_mental_all_s101_g8.jsonl")
    ap.add_argument("--doc", default="math_py_full")
    ap.add_argument("--out-dir", default="data/sft_v16")
    ap.add_argument("--seed", type=int, default=15)
    args = ap.parse_args()

    sys_prompt = DOCS[args.doc]
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
    tool_eps, ts = pick_tool(load(args.tool_traj), sys_prompt)
    mental_eps, ms = pick_mental(load(args.easy_traj), sys_prompt)
    fb_eps, fms = pick_mental(load(args.fallback_mental), sys_prompt) if args.fallback_mental else ([], {})

    rng = random.Random(args.seed)
    out = {}
    meta_arms = {}
    for name, nt in [("T2e", 394), ("T3e", 263)]:
        nt_e = min(nt, len(tool_eps))
        nm_e = max(0, 789 - nt_e)
        avail = list(mental_eps)
        n_easy_used = min(nm_e, len(avail))
        rng.shuffle(avail)
        sel_mental = avail[:n_easy_used]
        if len(sel_mental) < nm_e:
            rest = [e for e in fb_eps if e["prompt"][1]["content"] not in {x["prompt"][1]["content"] for x in sel_mental}]
            rng.shuffle(rest)
            sel_mental += rest[: nm_e - len(sel_mental)]
        sel_tool = rng.sample(tool_eps, nt_e)
        eps = sel_tool + sel_mental
        rng.shuffle(eps)
        out[name] = eps
        real_tool = sum(1 for e in eps if has_tool_ep(e))
        meta_arms[name] = {
            "n": len(eps), "n_tool": real_tool, "n_mental": len(eps) - real_tool,
            "easy_mental": n_easy_used, "fallback_mental": len(sel_mental) - n_easy_used,
        }

    os.makedirs(args.out_dir, exist_ok=True)
    for k, v in out.items():
        write_jsonl(os.path.join(args.out_dir, f"{k}.jsonl"), v)
    manifest = {"tool_stats": ts, "easy_mental_stats": ms, "arms": meta_arms, "seed": args.seed, "doc": args.doc}
    with open(os.path.join(args.out_dir, "manifest_gate1.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
