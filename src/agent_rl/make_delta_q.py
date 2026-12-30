# -*- coding: utf-8 -*-
"""由 none/forced 采样 traj jsonl 生成题级反事实工具价值 delta_q = p_forced - p_none。
输出 jsonl 每行 {question, gold, delta_q, p_forced, p_none, n_forced, n_none, source, family}。
"""
import argparse, collections, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold-src", default="", help="可选：含 question/gold/source/family 的池文件")
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args()

    meta = {}
    if args.gold_src and os.path.exists(args.gold_src):
        for l in open(args.gold_src, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                meta[r["question"]] = r
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(args.traj, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        per[(r["question"], r["gold"])][r["mode"]].append(int(r["em"]))

    out = []
    for (q, gold), mm in per.items():
        if "forced" not in mm or "none" not in mm:
            continue
        pf = sum(mm["forced"]) / len(mm["forced"])
        pn = sum(mm["none"]) / len(mm["none"])
        m = meta.get(q, {})
        out.append({"question": q, "gold": str(gold), "delta_q": round(pf - pn, 4),
                    "p_forced": round(pf, 3), "p_none": round(pn, 3),
                    "n_forced": len(mm["forced"]), "n_none": len(mm["none"]),
                    "source": m.get("source", m.get("family", "?")),
                    "family": m.get("family", m.get("source", "?"))})
    out.sort(key=lambda r: -r["delta_q"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out)
    ds = [r["delta_q"] for r in out]
    helpful = [r for r in out if r["delta_q"] >= 0.25]
    harmful = [r for r in out if r["delta_q"] <= -0.25]
    neutral = [r for r in out if -0.25 < r["delta_q"] < 0.25]
    st = {"n_questions": n,
          "mean_delta_q": round(sum(ds) / max(1, n), 4),
          "n_positive": sum(1 for d in ds if d > 0),
          "n_negative": sum(1 for d in ds if d < 0),
          "n_zero": sum(1 for d in ds if d == 0),
          "helpful(>=0.25)": len(helpful), "harmful(<=-0.25)": len(harmful),
          "neutral": len(neutral),
          "by_source": {}}
    src_all = collections.defaultdict(list)
    for r in out:
        src_all[str(r["source"])].append(r["delta_q"])
    for s, v in sorted(src_all.items()):
        st["by_source"][s] = {"n": len(v), "mean": round(sum(v) / len(v), 3),
                               "n>=0.25": sum(1 for x in v if x >= 0.25),
                               "n<=-0.25": sum(1 for x in v if x <= -0.25)}
    print(json.dumps(st, ensure_ascii=False, indent=1))
    if args.stats_out:
        json.dump(st, open(args.stats_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] {args.out} ({n} questions)")


if __name__ == "__main__":
    main()
