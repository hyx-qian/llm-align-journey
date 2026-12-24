# -*- coding: utf-8 -*-
"""构建混合 RL/路由池（v16）：按配额从多个题池抽样，打 domain 标签并合并。

用法：
  python build_rl_mixed_pool.py --out data/rl_v16/mixed_pool.jsonl \
    --parts "arith:data/tooltasks_v3/train.jsonl:400,easy:data/tooltasks_v3/easy_train400.jsonl:400,l13:data/math/train/math_L13_iid_train_1600.jsonl:400" \
    --delta-q data/rl_v16/delta_q.jsonl --seed 16

说明：
- 每个 part 给 (domain, 文件, 抽取数量)；不足则全取；
- 去重（question）；输出字段 question/gold/domain/delta_q(可空)；
- delta_q 可选、由外部测量脚本产出后合并，未提供则留 null；
- 评测题绝不进入（脚本只读训练题文件）。
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--delta-q", default="")
    ap.add_argument("--seed", type=int, default=16)
    args = ap.parse_args()

    delta = {}
    if args.delta_q and os.path.exists(args.delta_q):
        for l in open(args.delta_q, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if "question" in r and ("delta_q" in r or "delta" in r):
                    delta[r["question"]] = float(r.get("delta_q", r.get("delta")))
        print("delta_q loaded:", len(delta))

    rng = random.Random(args.seed)
    rows = []
    seen = set()
    for part in args.parts.split(","):
        dom, path, n = part.split(":")
        n = int(n)
        pool = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        cand = []
        for r in pool:
            q = r.get("question") or r.get("q")
            g = r.get("gold", r.get("gold_answer", ""))
            if not q or q in seen:
                continue
            seen.add(q)
            cand.append({"question": q, "gold": str(g), "domain": dom,
                         "delta_q": delta.get(q)})
        if len(cand) > n:
            cand = rng.sample(cand, n)
        rows.extend(cand)
        print(f"{dom}: available={len(pool)} taken={len(cand)}")
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("total", len(rows), "domains", dict(Counter(r["domain"] for r in rows)),
          "with_delta", sum(1 for r in rows if r["delta_q"] is not None))


if __name__ == "__main__":
    main()
