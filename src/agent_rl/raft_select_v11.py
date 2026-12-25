# -*- coding: utf-8 -*-
"""v11 RAFT 选择器（新，保留旧 raft_select.py 以便复现旧结果）。

默认规则（--rule v11）：
  1) 只考虑 em=1；
  2) calls>0 必须：answer_after_tool=1 且 bridge_ok=1（答案对齐最后一个非ERROR工具结果；严格代理）
     calls==0 的纯心算正确直接 eligible；
  3) 每题 eligible 中按：(calls==0优先, bridge_ok, -calls, -turns, format_ok) 排序取 top-k；
  4) --mixed-only：只在 em=1 数量 1..N-1 的题（有区分度）上训；全对/全错题跳过；
  5) --no-bridge 关闭 bridge 过滤/排序（仅 em=1 作为对照消融）。
"""
import argparse
import json
import os
from collections import defaultdict


def _diag(row):
    from reward_ledger import compute_diagnostics
    return compute_diagnostics(row, row.get("gold", ""))


def select_rows(rows, k=1, mixed_only=False, use_bridge=True, prefer_tool=False):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("question", "")].append(r)

    stats = {
        "n_candidates": len(rows), "n_questions": len(groups),
        "kept": 0, "kept_mental": 0, "kept_tool": 0, "kept_bridge": 0,
        "dropped_all_wrong": 0, "dropped_all_correct": 0, "dropped_mixed_only": 0,
        "dropped_lucky": 0, "eligible_questions": 0,
    }
    kept = []
    for q, items in groups.items():
        if not q:
            continue
        ds = [_diag(r) for r in items]
        n_correct = sum(int(d["em"]) for d in ds)
        if mixed_only and (n_correct == 0 or n_correct == len(items)):
            stats["dropped_mixed_only"] += 1
            continue
        elig = []
        for r, d in zip(items, ds):
            calls = int(d.get("calls", 0))
            b = int(d.get("bridge_ok", 0))
            if calls > 0:
                ok = int(d.get("answer_after_tool", 0)) and (b == 1 if use_bridge else True)
                if not ok and d.get("lucky_candidate", 0):
                    stats["dropped_lucky"] += 1
            else:
                ok = True
            if not ok:
                continue
            if prefer_tool:
                key = (
                    int(calls > 0),
                    int(b),
                    -int(d.get("turns", 0)),
                    int(d.get("format_ok", 0)),
                )
            else:
                key = (
                    int(calls == 0),                    # 能心算对的优先（效率/不乱调）
                    int(b),
                    -calls,
                    -int(d.get("turns", 0)),
                    int(d.get("format_ok", 0)),
                )
            elig.append((key, r, d))
        if not elig:
            if n_correct == 0:
                stats["dropped_all_wrong"] += 1
            continue
        stats["eligible_questions"] += 1
        elig.sort(key=lambda x: x[0], reverse=True)
        for key, r, d in elig[:k]:
            kept.append(r)
            stats["kept"] += 1
            if int(d.get("calls", 0)) == 0:
                stats["kept_mental"] += 1
            else:
                stats["kept_tool"] += 1
            stats["kept_bridge"] += int(d.get("bridge_ok", 0))
    return kept, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc", default="math_py")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--mixed-only", action="store_true")
    ap.add_argument("--no-bridge", action="store_true", help="消融：不做 bridge 过滤")
    ap.add_argument("--tool-first", action="store_true", help="选择规则对照：同题优先保留 grounded 工具轨迹")
    ap.add_argument("--stats-out", default="")
    ap.add_argument("--dry-run", action="store_true", help="只选不写训练集")
    args = ap.parse_args()

    from env_tool_doc import DOCS
    from raft_select import to_episode
    sys_prompt = DOCS[args.doc]
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    kept, stats = select_rows(rows, k=args.k, mixed_only=args.mixed_only,
                              use_bridge=not args.no_bridge, prefer_tool=args.tool_first)
    print(f"[v11] candidates={stats['n_candidates']} questions={stats['n_questions']} "
          f"eligible_q={stats['eligible_questions']} kept={stats['kept']} "
          f"(mental={stats['kept_mental']} tool={stats['kept_tool']} bridge={stats['kept_bridge']}) "
          f"drop_lucky={stats['dropped_lucky']} drop_all_wrong={stats['dropped_all_wrong']} "
          f"drop_mixed={stats['dropped_mixed_only']}")
    sp = args.stats_out or (args.out.rsplit(".", 1)[0] + "_stats.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    if args.dry_run:
        return
    samples = []
    for r in kept:
        ep = to_episode(r, sys_prompt)
        if ep:
            samples.append(ep)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} episodes -> {args.out}; stats -> {sp}")


if __name__ == "__main__":
    main()
