# -*- coding: utf-8 -*-
"""v15 Phase 2 数据构建：从轨迹采样结果筛选并拼 T1/T2/T3 三臂 SFT 数据。

输入：
  --tool-traj   : sample_modes 输出（forced 模式）；保留 em=1 & bridge_ok=1 & calls>=1，每题 top1
  --mental-traj : sample_modes 输出（natural 模式）；保留 em=1 & calls==0，每题 top1
输出：
  <out-dir>/T1.jsonl  （全工具）
  <out-dir>/T2.jsonl  （routing 50-50，主臂）
  <out-dir>/T3.jsonl  （低工具比 1/3）
  <out-dir>/manifest.json
"""
import argparse
import json
import os
import random

from env_tool_doc import DOCS
from raft_select import to_episode


def _read(path, families=None):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if families and r.get("family") not in families:
            continue
        rows.append(r)
    return rows


def pick_tool(rows, sys_prompt, topk=1):
    by_q = {}
    n_rows = len(rows)
    drop = {"em": 0, "bridge": 0, "nocall": 0, "no_ep": 0}
    for r in rows:
        if int(r.get("em", 0)) != 1:
            drop["em"] += 1
            continue
        if int(r.get("calls", r.get("num_tool_calls", 0)) or 0) < 1:
            drop["nocall"] += 1
            continue
        if int(r.get("bridge_ok", 0)) != 1:
            drop["bridge"] += 1
            continue
        q = r.get("question", "")
        key = (int(r.get("turns_used", 9)), int(r.get("num_tool_calls", r.get("calls", 9)) or 9),
               len(str(r.get("raw_final", ""))))
        by_q.setdefault(q, []).append((key, r))
    eps = []
    for q, items in by_q.items():
        items.sort(key=lambda x: x[0])
        for key, r in items[:topk]:
            ep = to_episode(r, sys_prompt)
            if ep is None:
                drop["no_ep"] += 1
                continue
            eps.append(ep)
    eps.sort(key=lambda e: e["prompt"][1]["content"])
    stats = {"rows": n_rows, "questions_with_valid": len(by_q), "episodes": len(eps), "drop": drop}
    return eps, stats


def pick_mental(rows, sys_prompt, topk=1):
    by_q = {}
    n_rows = len(rows)
    drop = {"em": 0, "called": 0, "no_ep": 0}
    for r in rows:
        if int(r.get("calls", r.get("num_tool_calls", 0)) or 0) > 0:
            drop["called"] += 1
            continue
        if int(r.get("em", 0)) != 1:
            drop["em"] += 1
            continue
        q = r.get("question", "")
        key = (int(r.get("turns_used", 9)), len(str(r.get("raw_final", ""))))
        by_q.setdefault(q, []).append((key, r))
    eps = []
    for q, items in by_q.items():
        items.sort(key=lambda x: x[0])
        for key, r in items[:topk]:
            ep = to_episode(r, sys_prompt)
            if ep is None:
                drop["no_ep"] += 1
                continue
            eps.append(ep)
    eps.sort(key=lambda e: e["prompt"][1]["content"])
    stats = {"rows": n_rows, "questions_with_valid": len(by_q), "episodes": len(eps), "drop": drop}
    return eps, stats


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool-traj", default="")
    ap.add_argument("--mental-traj", default="")
    ap.add_argument("--doc", default="math_py_full")
    ap.add_argument("--families", default="", help="逗号分隔，仅保留这些 family；空=全部")
    ap.add_argument("--out-dir", default="data/sft_v15")
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--total-cap", type=int, default=800)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    fams = [x for x in args.families.split(",") if x] or None
    sys_prompt = DOCS[args.doc]

    tool_rows = _read(args.tool_traj, fams)
    mental_rows = _read(args.mental_traj, fams)
    tool_eps, tstat = pick_tool(tool_rows, sys_prompt)
    mental_eps, mstat = pick_mental(mental_rows, sys_prompt)
    # question overlap check
    tq = set(e["prompt"][1]["content"] for e in tool_eps)
    mq = set(e["prompt"][1]["content"] for e in mental_eps)
    overlap = tq & mq

    total = min(len(tool_eps), args.total_cap)
    rng = random.Random(args.seed)
    arms = {}
    T1 = tool_eps[:total]
    arms["T1"] = T1
    # T2 50/50
    n_tool2 = total // 2
    need2 = total - n_tool2
    if total > 0 and len(mental_eps) >= need2:
        arms["T2"] = rng.sample(tool_eps, n_tool2) + rng.sample(mental_eps, need2)
    # T3 1/3 tool
    n_tool3 = total // 3
    need3 = total - n_tool3
    if total > 0 and len(mental_eps) >= need3:
        arms["T3"] = rng.sample(tool_eps, n_tool3) + rng.sample(mental_eps, need3)

    manifest = {
        "doc": args.doc, "seed": args.seed, "total_cap": args.total_cap,
        "tool_traj": args.tool_traj, "mental_traj": args.mental_traj,
        "tool_stats": tstat, "mental_stats": mstat,
        "question_overlap_tool_mental": len(overlap),
        "arms": {k: len(v) for k, v in arms.items()},
        "arm_tool_share": {k: (sum(1 for e in v if "tool_result" in json.dumps(e)) / max(1, len(v))) for k, v in arms.items()},
    }
    print(json.dumps({k: manifest[k] for k in ["tool_stats", "mental_stats", "question_overlap_tool_mental", "arms"]}, ensure_ascii=False, indent=1))
    if args.dry_run:
        return
    os.makedirs(args.out_dir, exist_ok=True)
    for k, v in arms.items():
        write_jsonl(os.path.join(args.out_dir, f"{k}.jsonl"), v)
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"wrote arms -> {args.out_dir}")


if __name__ == "__main__":
    main()
