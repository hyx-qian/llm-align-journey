# -*- coding: utf-8 -*-
"""v7 路由评估：用 route-first 强制分支探针（eval_all_route_a3_g4.jsonl）给 1700 题打
should_tool / should_mental 标签（Δ = v_tool − v_mental），对各臂自然评测结果算：
  action 率（是否 tool）、routing acc / F1(call)、oracle、should_tool/should_mental 子集 EM。
键对齐用 (domain, idx)；route 臂用 route 字段，无 route 字段的旧臂回退 calls>0。
"""
import argparse, collections, json, os

DOMS = ["gsm500", "l13", "l45", "mid", "hard", "easy", "arith"]
ARMS = [("route_start", "results/route_start_{dom}.jsonl"),
        ("A3s101", "results/tir_a3_{dom}.jsonl"),
        ("rl4_cost_replay", "results/rl4_cost_replay_{dom}.jsonl"),
        ("rl5_r0", "results/rl5_r0_{dom}.jsonl"),
        ("rl7a", "results/rl7a_{dom}.jsonl")]


def emv(r):
    v = r.get("em", r.get("correct", 0))
    try:
        return 1 if float(v) >= 1 else 0
    except Exception:
        return 1 if v else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="results/eval_all_route_a3_g4.jsonl")
    ap.add_argument("--all", default="data/rl_v17/eval_all1700.jsonl")
    ap.add_argument("--out", default="results/route_report7.json")
    ap.add_argument("--th", type=float, default=0.25)
    ap.add_argument("--arms", default="", help="额外臂名，逗号分隔，模板 results/<name>_{dom}.jsonl")
    args = ap.parse_args()
    arms_list = list(ARMS)
    if args.arms:
        for nm in [x.strip() for x in args.arms.split(",") if x.strip()]:
            if nm not in [a[0] for a in arms_list]:
                arms_list.append((nm, "results/%s_{dom}.jsonl" % nm))
    order = collections.defaultdict(int); key2q = {}
    for l in open(args.all, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l); fam = r.get("family", "?")
        key2q[(fam, order[fam])] = r["question"].strip(); order[fam] += 1
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(args.traj, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        per[r["question"].strip()][r["mode"]].append(int(r["em"]))
    lab = {}
    for k, q in key2q.items():
        mm = per.get(q)
        if not mm or "branch_tool" not in mm or "branch_mental" not in mm:
            continue
        vt = sum(mm["branch_tool"]) / len(mm["branch_tool"])
        vm = sum(mm["branch_mental"]) / len(mm["branch_mental"])
        d = vt - vm
        lab[k] = {"vt": vt, "vm": vm, "d": d,
                  "bucket": "should_tool" if d >= args.th else ("should_mental" if d <= -args.th else "neutral")}
    n = len(lab)
    cnt = collections.Counter(v["bucket"] for v in lab.values())
    print("labels: %d  %s" % (n, dict(cnt)))
    if n:
        print("oracle=%.4f  mean vt=%.3f vm=%.3f" % (
            sum(max(v["vt"], v["vm"]) for v in lab.values()) / n,
            sum(v["vt"] for v in lab.values()) / n, sum(v["vm"] for v in lab.values()) / n))
    rep = {"labels": n, "buckets": dict(cnt), "arms": {}}
    print("\n%-18s %5s %6s | %-14s %-14s | %6s %6s %6s" % (
        "arm", "n", "em", "should_tool:act/em", "should_mental:act/em", "rAcc", "F1", "oracleGap"))
    for name, tmpl in arms_list:
        rows = {}
        for dom in DOMS:
            f = tmpl.format(dom=dom)
            if not os.path.exists(f):
                continue
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if "idx" in r:
                        rows[(dom, int(r["idx"]))] = {"em": emv(r),
                                                      "act": 1 if ((r.get("route") == "tool") or ((r.get("route") is None) and (r.get("calls", 0) or 0) > 0)) else 0}
        if not rows:
            print("%-18s (missing)" % name); continue
        rec = {"n": len(rows)}
        rec["em"] = sum(v["em"] for v in rows.values()) / len(rows)
        ks = [k for k in rows if k in lab]
        rec["labeled_n"] = len(ks)
        buckets = {}
        for b in ["should_tool", "should_mental"]:
            qs = [k for k in ks if lab[k]["bucket"] == b]
            buckets[b] = {"n": len(qs),
                          "act_rate": sum(rows[k]["act"] for k in qs) / max(1, len(qs)),
                          "em": sum(rows[k]["em"] for k in qs) / max(1, len(qs))}
        rec["buckets"] = buckets
        tp = sum(1 for k in ks if rows[k]["act"] and lab[k]["bucket"] == "should_tool")
        fp = sum(1 for k in ks if rows[k]["act"] and lab[k]["bucket"] == "should_mental")
        fn = sum(1 for k in ks if not rows[k]["act"] and lab[k]["bucket"] == "should_tool")
        tn = sum(1 for k in ks if not rows[k]["act"] and lab[k]["bucket"] == "should_mental")
        rec["routing_acc"] = (tp + tn) / max(1, tp + fp + fn + tn)
        prec = tp / max(1, tp + fp); recl = tp / max(1, tp + fn)
        rec["f1"] = 2 * prec * recl / max(1e-9, prec + recl)
        rec["conf"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        rep["arms"][name] = rec
        st, sm = buckets["should_tool"], buckets["should_mental"]
        orc = sum(max(lab[k]["vt"], lab[k]["vm"]) for k in ks) / max(1, len(ks))
        print("%-18s %5d %6.1f | %4d %.1f/%.1f | %4d %.1f/%.1f | %6.1f %6.1f %6.1f" % (
            name, rec["n"], rec["em"] * 100,
            st["n"], st["act_rate"] * 100, st["em"] * 100,
            sm["n"], sm["act_rate"] * 100, sm["em"] * 100,
            rec["routing_acc"] * 100, rec["f1"] * 100, (orc - rec["em"]) * 100))
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[done] -> %s" % args.out)


if __name__ == "__main__":
    main()
