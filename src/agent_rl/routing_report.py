# -*- coding: utf-8 -*-
"""路由诊断报告 v2（修复键匹配：eval 结果里的 q 只有前 80 字符 → 改用 (domain, idx) 对齐）。"""
import argparse, collections, json, os

DOMS = ["gsm500", "l13", "l45", "mid", "hard", "easy", "arith"]
ARMS = [("A3s101", "results/tir_a3_{dom}.jsonl"),
        ("A3s202", "results/a3s202_{dom}.jsonl"),
        ("rl3_r0", "results/rl3_r0_{dom}.jsonl"),
        ("rl3_cost", "results/rl3_cost_{dom}.jsonl"),
        ("rl4_r0_replay", "results/rl4_r0_replay_{dom}.jsonl"),
        ("rl4_cost_replay", "results/rl4_cost_replay_{dom}.jsonl"),
        ("rl5_r0", "results/rl5_r0_{dom}.jsonl"),
        ("rl6_tv", "results/rl6_tv_{dom}.jsonl")]


def emv(r):
    v = r.get("em", r.get("correct", 0))
    try:
        return 1 if float(v) >= 1 else 0
    except Exception:
        return 1 if v else 0


def callv(r):
    v = r.get("calls", r.get("num_tool_calls", 0))
    try:
        return 1 if int(v or 0) > 0 else 0
    except Exception:
        return 0


def build_lab(traj_file, all_file, th):
    order = collections.defaultdict(int)
    key2q = {}
    for l in open(all_file, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        fam = r.get("family", "?")
        key2q[(fam, order[fam])] = r["question"].strip()
        order[fam] += 1
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(traj_file, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        per[r["question"].strip()][r["mode"]].append(int(r["em"]))
    lab = {}
    for (fam, idx), q in key2q.items():
        mm = per.get(q)
        if not mm or "forced" not in mm or "none" not in mm:
            continue
        pf = sum(mm["forced"]) / len(mm["forced"])
        pn = sum(mm["none"]) / len(mm["none"])
        dq = pf - pn
        lab[(fam, idx)] = {"q": q, "pf": pf, "pn": pn, "dq": dq,
                           "bucket": "should_call" if dq >= th else ("should_not_call" if dq <= -th else "neutral")}
    return lab


def load_arm(tmpl):
    out = {}
    for dom in DOMS:
        f = tmpl.format(dom=dom)
        if not os.path.exists(f):
            return None
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if "idx" not in r:
                    continue
                out[(dom, int(r["idx"]))] = {"em": emv(r), "call": callv(r)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="results/eval_all_nf_a3_g4.jsonl")
    ap.add_argument("--all", default="data/rl_v17/eval_all1700.jsonl")
    ap.add_argument("--out", default="results/routing_report.json")
    ap.add_argument("--th", type=float, default=0.25)
    args = ap.parse_args()
    lab = build_lab(args.traj, args.all, args.th)
    cnt = collections.Counter(v["bucket"] for v in lab.values())
    print(f"probe-labeled: {len(lab)}; buckets: {dict(cnt)}")
    print(f"{'domain':8s} {'n':>4s} {'p_none':>7s} {'p_forced':>8s} {'oracle2':>7s} {'dq_mean':>7s} {'sc':>4s} {'sn':>4s} {'neu':>4s}")
    rep = {"probe": {}, "arms": {}}
    for dom in DOMS:
        vv = [v for (f, i), v in lab.items() if f == dom]
        n = len(vv)
        if not n:
            continue
        c = collections.Counter(v["bucket"] for v in vv)
        s = {"n": n, "p_none": sum(v["pn"] for v in vv) / n, "p_forced": sum(v["pf"] for v in vv) / n,
             "oracle2": sum(max(v["pn"], v["pf"]) for v in vv) / n,
             "dq_mean": sum(v["dq"] for v in vv) / n, "labels": dict(c)}
        rep["probe"][dom] = s
        print(f"{dom:8s} {n:4d} {s['p_none']:7.3f} {s['p_forced']:8.3f} {s['oracle2']:7.3f} {s['dq_mean']:7.3f} "
              f"{c['should_call']:4d} {c['should_not_call']:4d} {c['neutral']:4d}")
    print(f"\n{'arm':16s} {'em':>5s} {'call%':>6s} {'emC':>5s} {'emN':>5s} | {'sc_call%':>8s} {'sc_em':>6s} | {'sn_call%':>8s} {'sn_em':>6s} | {'rAcc':>6s} {'F1':>5s} (n)")
    for name, tmpl in ARMS:
        arm = load_arm(tmpl)
        if not arm:
            print(f"{name:16s} (incomplete)")
            continue
        n = len(arm)
        rec = {"n": n, "em": sum(v["em"] for v in arm.values()) / n,
               "call_rate": sum(v["call"] for v in arm.values()) / n}
        cm = [v for v in arm.values() if v["call"]]
        cnm = [v for v in arm.values() if not v["call"]]
        rec["em_call"] = sum(v["em"] for v in cm) / max(1, len(cm))
        rec["em_nocall"] = sum(v["em"] for v in cnm) / max(1, len(cnm))
        for b in ["should_call", "should_not_call", "neutral"]:
            ks = [k for k in arm if k in lab and lab[k]["bucket"] == b]
            rec[b] = {"n": len(ks),
                      "call_rate": sum(arm[k]["call"] for k in ks) / max(1, len(ks)),
                      "em": sum(arm[k]["em"] for k in ks) / max(1, len(ks))}
        ks = [k for k in arm if k in lab and lab[k]["bucket"] in ("should_call", "should_not_call")]
        tp = sum(1 for k in ks if arm[k]["call"] and lab[k]["bucket"] == "should_call")
        fp = sum(1 for k in ks if arm[k]["call"] and lab[k]["bucket"] == "should_not_call")
        fn = sum(1 for k in ks if not arm[k]["call"] and lab[k]["bucket"] == "should_call")
        tn = sum(1 for k in ks if not arm[k]["call"] and lab[k]["bucket"] == "should_not_call")
        rec["routing_acc"] = (tp + tn) / max(1, len(ks))
        prec = tp / max(1, tp + fp); recl = tp / max(1, tp + fn)
        rec["f1"] = 2 * prec * recl / max(1e-9, prec + recl)
        rec["conf"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        rep["arms"][name] = rec
        sc, sn = rec["should_call"], rec["should_not_call"]
        print(f"{name:16s} {rec['em']*100:5.1f} {rec['call_rate']*100:6.1f} {rec['em_call']*100:5.1f} {rec['em_nocall']*100:5.1f} | "
              f"{sc['call_rate']*100:7.1f}% {sc['em']*100:6.1f} | {sn['call_rate']*100:7.1f}% {sn['em']*100:6.1f} | "
              f"{rec['routing_acc']*100:5.1f}% {rec['f1']*100:5.1f} ({len(ks)})")
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
