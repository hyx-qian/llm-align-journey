# -*- coding: utf-8 -*-
"""涨分归因 v2（(domain, idx) 对齐）。对 RL 臂 vs A3s101 逐题配对（McNemar），拆 wrong->right：
mental / addOk(A3没调→臂调且Δq>0) / addNo(Δq<=0) / kept(都调) / drop(A3调→臂没调)；
losses: newCallBad(A3没调→臂调、对→错) / noCallNow(A3调→臂没调、对→错) / other。
"""
import argparse, collections, json, math, os

DOMS = ["gsm500", "l13", "l45", "mid", "hard", "easy", "arith"]
BASE = "results/tir_a3_{dom}.jsonl"
ARMS = [("rl3_r0", "results/rl3_r0_{dom}.jsonl"),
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
    for k, q in key2q.items():
        mm = per.get(q)
        if not mm or "forced" not in mm or "none" not in mm:
            continue
        pf = sum(mm["forced"]) / len(mm["forced"])
        pn = sum(mm["none"]) / len(mm["none"])
        dq = pf - pn
        lab[k] = {"dq": dq, "bucket": "should_call" if dq >= th else ("should_not_call" if dq <= -th else "neutral")}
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
                if "idx" in r:
                    out[(dom, int(r["idx"]))] = {"em": emv(r), "call": callv(r)}
    return out


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="results/eval_all_nf_a3_g4.jsonl")
    ap.add_argument("--all", default="data/rl_v17/eval_all1700.jsonl")
    ap.add_argument("--out", default="results/flip_report.json")
    ap.add_argument("--th", type=float, default=0.25)
    args = ap.parse_args()
    lab = build_lab(args.traj, args.all, args.th)
    base = load_arm(BASE)
    assert base
    rep = {"probe_n": len(lab), "base_n": len(base), "arms": {}}
    print(f"probe-labeled {len(lab)} | base {len(base)} | overlap {len(set(base)&set(lab))}")
    print(f"{'arm':16s} {'dEM':>6s} {'gain':>5s} | {'mental':>6s} {'addOk':>5s} {'addNo':>5s} {'kept':>4s} {'drop':>4s} | {'loss':>5s} {'newCallBad':>10s} {'noCallNow':>9s} | {'p(McN)':>9s}")
    for name, tmpl in ARMS:
        arm = load_arm(tmpl)
        if not arm:
            print(f"{name:16s} (incomplete)")
            continue
        common = sorted(set(arm) & set(base) & set(lab))
        if not common:
            print(f"{name:16s} (no common with lab)")
            continue
        g = collections.Counter(); l = collections.Counter()
        b_cnt = c_cnt = 0
        for k in common:
            be, ae = base[k]["em"], arm[k]["em"]
            bc, ac = base[k]["call"], arm[k]["call"]
            if be == 0 and ae == 1:
                c_cnt += 1
                if bc == 0 and ac == 0:
                    g["mental"] += 1
                elif bc == 0 and ac == 1:
                    g["addOk" if lab[k]["dq"] > 0 else "addNo"] += 1
                elif bc == 1 and ac == 1:
                    g["kept"] += 1
                else:
                    g["drop"] += 1
            elif be == 1 and ae == 0:
                b_cnt += 1
                if bc == 0 and ac == 1:
                    l["newCallBad"] += 1
                elif bc == 1 and ac == 0:
                    l["noCallNow"] += 1
                else:
                    l["other"] += 1
        n = len(common)
        dem = (sum(arm[k]["em"] for k in common) - sum(base[k]["em"] for k in common)) / n
        rec = {"n": n, "dEM": dem, "gains": dict(g), "losses": dict(l),
               "n_gain": sum(g.values()), "n_loss": sum(l.values()),
               "mcnemar_p": mcnemar_p(b_cnt, c_cnt)}
        rep["arms"][name] = rec
        print(f"{name:16s} {dem*100:+6.1f} {sum(g.values()):5d} | {g['mental']:6d} {g['addOk']:5d} {g['addNo']:5d} {g['kept']:4d} {g['drop']:4d} | "
              f"{sum(l.values()):5d} {l['newCallBad']:10d} {l['noCallNow']:9d} | {rec['mcnemar_p']:9.2g}")
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
