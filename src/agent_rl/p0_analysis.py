# -*- coding: utf-8 -*-
"""P0-2 显著性/误差分析（纯 CPU，从已有 jsonl 计算）：
  1) 7 域 EM 表；2) 成对 McNemar（总 EM + should_tool/should_mental 子集 EM + 路由决策正确性）；
  3) 错误类型分解（未调/调用格式失败/调用但错 + 过调/漏调）；4) CoT 长度；5) A3 强制分支 pass@k。
输出：results/P0_ANALYSIS.md
运行：cd src/agent_rl && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python p0_analysis.py
"""
import collections, json, math, os, statistics

DOMS = ["gsm500", "l13", "l45", "mid", "hard", "easy", "arith"]
ARMS = [("base15", "base15"), ("A3s101", "tir_a3"), ("A3s202", "a3s202"),
        ("rl4_cost_replay", "rl4_cost_replay"), ("rl5_r0", "rl5_r0"), ("rl6_tv", "rl6_tv"),
        ("rl7a", "rl7a"), ("rl7b", "rl7b"), ("route_start", "route_start")]
MAIN_ARMS = ["base15", "A3s101", "A3s202", "rl5_r0", "rl7a", "rl7b"]


def binom_two_sided_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        # 手算精确二项双侧
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        return min(1.0, 2 * tail)


def load_arm(prefix):
    out = {}
    for d in DOMS:
        f = "results/%s_%s.jsonl" % (prefix, d)
        if not os.path.exists(f):
            continue
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if "idx" not in r:
                continue
            out[(d, int(r["idx"]))] = r
    return out


def em1(r):
    try:
        return 1 if float(r.get("em", 0)) >= 1 else 0
    except Exception:
        return 1 if r.get("em") else 0


def act_of(r):
    rt = r.get("route")
    if rt == "tool":
        return 1
    if rt == "mental":
        return 0
    return 1 if (r.get("calls", 0) or 0) > 0 else 0


# ---------- labels ----------
order = collections.defaultdict(int); key2q = {}
for l in open("data/rl_v17/eval_all1700.jsonl", encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l); fam = r.get("family", "?")
    key2q[(fam, order[fam])] = r["question"].strip(); order[fam] += 1
per = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open("results/eval_all_route_a3_g4.jsonl", encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l); per[r["question"].strip()][r["mode"]].append(int(r["em"]))
lab = {}
for k, q in key2q.items():
    mm = per.get(q)
    if not mm or "branch_tool" not in mm or "branch_mental" not in mm:
        continue
    vt = sum(mm["branch_tool"]) / len(mm["branch_tool"]); vm = sum(mm["branch_mental"]) / len(mm["branch_mental"])
    d = vt - vm
    lab[k] = {"vt": vt, "vm": vm, "bucket": "should_tool" if d >= 0.25 else ("should_mental" if d <= -0.25 else "neutral"),
              "n_tool": len(mm["branch_tool"]), "n_mental": len(mm["branch_mental"]),
              "pass_tool": int(any(x >= 1 for x in mm["branch_tool"])),
              "pass_mental": int(any(x >= 1 for x in mm["branch_mental"]))}

arms = {name: load_arm(prefix) for name, prefix in ARMS}
arms = {k: v for k, v in arms.items() if v}

md = []
def P(s=""):
    md.append(s)

P("# P0-2 分析：7 域汇总 / McNemar / 误差类型 / CoT 长度 / pass@k")
P()
P("> 数据：`results/<arm>_<dom>.jsonl`（同一 eval_doc_baseline 协议，greedy；base15=无 SFT 基座，rl7b=v7b 单卡 400 iter）；clean 路由标签来自")
P("> `results/eval_all_route_a3_g4.jsonl`（A3 强制分支 G=4，Δ=vt−vm，≥0.25 / ≤−0.25）；pass@k 只有 A3 强制分支有多次采样。")
P()

# ---------- 1) EM table ----------
P("## 1. 7 域 EM（%）与调用率")
P()
P("| arm | " + " | ".join(DOMS) + " | 总EM | 调用率 | n |")
P("|---|" + "---|" * (len(DOMS) + 3))
for name in [n for n, _ in ARMS if n in arms]:
    rows = arms[name]
    cells = []
    for d in DOMS:
        ks = [k for k in rows if k[0] == d]
        cells.append("%.1f" % (100 * sum(em1(rows[k]) for k in ks) / len(ks)) if ks else "—")
    n = len(rows)
    tot = 100 * sum(em1(v) for v in rows.values()) / n
    call = 100 * sum(1 for v in rows.values() if (v.get("calls", 0) or 0) > 0) / n
    P("| %s | %s | %.2f | %.1f | %d |" % (name, " | ".join(cells), tot, call, n))
P()
_dom_note = []
for nm in [n for n, _ in ARMS if n in arms]:
    miss = [d for d in DOMS if not any(k[0] == d for k in arms[nm])]
    if miss:
        _dom_note.append("%s 缺 %s" % (nm, ",".join(miss)))
P("注：%s。" % ("；".join(_dom_note) if _dom_note else "所有臂 7 域全覆盖"))
P("base15 = Qwen2.5-1.5B-Instruct（exp/qwen1.5b_untied，无 SFT）；route_start = route-first SFT。")
P()

# ---------- 2) McNemar ----------
def mcnemar_pair(A, B, key_filter=None):
    ks = sorted(set(A) & set(B))
    if key_filter:
        ks = [k for k in ks if key_filter(k)]
    if not ks:
        return None
    a = [em1(A[k]) for k in ks]; b = [em1(B[k]) for k in ks]
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)   # A right, B wrong
    n01 = sum(1 for x, y in zip(a, b) if not x and y)   # A wrong, B right
    n00 = sum(1 for x, y in zip(a, b) if not x and not y)
    p = binom_two_sided_p(n10, n01)
    return {"n": len(ks), "A": sum(a) / len(ks), "B": sum(b) / len(ks), "d": (sum(a) - sum(b)) / len(ks),
            "n10": n10, "n01": n01, "n11": n11, "n00": n00, "p": p}

P("## 2. 成对 McNemar 检验（exact binomial）")
P()
P("| A vs B | 子集 | n | A EM | B EM | Δ(pp) | A胜/B胜 | p |")
P("|---|---|---|---|---|---|---|---|")
pairs = [("rl5_r0", "A3s101"), ("rl5_r0", "A3s202"), ("rl7a", "A3s101"), ("rl7a", "rl5_r0"),
         ("rl7a", "route_start"), ("rl5_r0", "route_start"), ("A3s101", "route_start"),
         ("rl4_cost_replay", "rl5_r0"), ("rl7a", "rl4_cost_replay"),
         ("rl7b", "rl7a"), ("rl7b", "rl5_r0"), ("rl7b", "A3s101"), ("rl7b", "route_start"),
         ("base15", "A3s101"), ("A3s101", "base15")]
subsets = [("all7", None),
           ("should_tool", lambda k: k in lab and lab[k]["bucket"] == "should_tool"),
           ("should_mental", lambda k: k in lab and lab[k]["bucket"] == "should_mental")]
for a, b in pairs:
    if a not in arms or b not in arms:
        continue
    for sname, filt in subsets:
        res = mcnemar_pair(arms[a], arms[b], filt)
        if res is None:
            continue
        P("| %s vs %s | %s | %d | %.1f | %.1f | %+.2f | %d/%d | %.4g |" % (
            a, b, sname, res["n"], 100 * res["A"], 100 * res["B"], 100 * res["d"], res["n10"], res["n01"], res["p"]))
P()
P("注：route_start 只 4 域，与它的配对自动落在交集题上。")
P()

# 路由决策（act vs 标签）配对 McNemar
P("### 2b. 路由决策正确性（act 与 should 标签一致；只在 should_tool/should_mental 上算）")
P()
P("| A vs B | n | A rAcc | B rAcc | Δ(pp) | A胜/B胜 | p |")
P("|---|---|---|---|---|---|---|")
def route_ok(rows, k):
    return int(act_of(rows[k]) == (1 if lab[k]["bucket"] == "should_tool" else 0))
for a, b in pairs:
    if a not in arms or b not in arms:
        continue
    ks = [k for k in (set(arms[a]) & set(arms[b])) if k in lab and lab[k]["bucket"] in ("should_tool", "should_mental")]
    if not ks:
        continue
    aa = [route_ok(arms[a], k) for k in ks]; bb = [route_ok(arms[b], k) for k in ks]
    n10 = sum(1 for x, y in zip(aa, bb) if x and not y); n01 = sum(1 for x, y in zip(aa, bb) if not x and y)
    p = binom_two_sided_p(n10, n01)
    P("| %s vs %s | %d | %.1f | %.1f | %+.2f | %d/%d | %.4g |" % (
        a, b, len(ks), 100 * sum(aa) / len(ks), 100 * sum(bb) / len(ks), 100 * (sum(aa) - sum(bb)) / len(ks), n10, n01, p))
P()

# ---------- 3) error types ----------
P("## 3. 错误类型分解（各臂在自己的 7 域/可用题集上）")
P()
P("定义：正确 = em==1；错-未调 = calls==0 & em=0；错-调了但工具无效 = calls>0 & tool_valid==0 & em=0；")
P("错-调了工具有效但答错 = calls>0 & tool_valid==1 & em=0。其中按 raw_final 是否含 `\\boxed{` 再分 格式缺失 / 有 boxed 但错。")
P("另列 **过调**（should_mental & calls>0）与 **漏调**（should_tool & calls==0）。")
P()
P("| arm | n | 正确% | 错-未调% | 错-调用无效% | 错-调用后答错% | 其中 无boxed% | 过调/应心算% | 漏调/应调% |")
P("|---|---|---|---|---|---|---|---|---|")
for name in MAIN_ARMS + ["route_start"]:
    if name not in arms:
        continue
    rows = arms[name]
    ks = [k for k in rows if k in lab]
    n = len(ks)
    correct = sum(em1(rows[k]) for k in ks)
    nocall_err = sum(1 for k in ks if em1(rows[k]) == 0 and (rows[k].get("calls", 0) or 0) == 0)
    call_inv = sum(1 for k in ks if em1(rows[k]) == 0 and (rows[k].get("calls", 0) or 0) > 0 and rows[k].get("tool_valid", 0) == 0)
    call_err = sum(1 for k in ks if em1(rows[k]) == 0 and (rows[k].get("calls", 0) or 0) > 0 and rows[k].get("tool_valid", 0) == 1)
    nobox = sum(1 for k in ks if em1(rows[k]) == 0 and ("\\boxed{" not in str(rows[k].get("raw_final") or "")))
    sm = [k for k in ks if lab[k]["bucket"] == "should_mental"]
    st = [k for k in ks if lab[k]["bucket"] == "should_tool"]
    over = sum(1 for k in sm if (rows[k].get("calls", 0) or 0) > 0)
    under = sum(1 for k in st if (rows[k].get("calls", 0) or 0) == 0)
    P("| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f (%d/%d) | %.1f (%d/%d) |" % (
        name, n, 100 * correct / n, 100 * nocall_err / n, 100 * call_inv / n, 100 * call_err / n,
        100 * nobox / n, 100 * over / max(1, len(sm)), over, len(sm), 100 * under / max(1, len(st)), under, len(st)))
P()

# ---------- 4) CoT length ----------
P("## 4. CoT / 输出长度（out_tok）")
P()
P("| arm | mean | median | p90 | 正确均值 | 错误均值 | 调用均值 | 未调均值 |")
P("|---|---|---|---|---|---|---|---|")
for name in MAIN_ARMS + ["route_start"]:
    if name not in arms:
        continue
    rows = list(arms[name].values())
    L = [float(r.get("out_tok") or r.get("out_tokens") or 0) for r in rows]
    ok = [float((r.get("out_tok") or r.get("out_tokens") or 0)) for r in rows if em1(r)]
    bad = [float((r.get("out_tok") or r.get("out_tokens") or 0)) for r in rows if not em1(r)]
    cl = [float((r.get("out_tok") or r.get("out_tokens") or 0)) for r in rows if (r.get("calls", 0) or 0) > 0]
    nc = [float((r.get("out_tok") or r.get("out_tokens") or 0)) for r in rows if (r.get("calls", 0) or 0) == 0]
    def med(x):
        return statistics.median(x) if x else 0.0
    def p90(x):
        if not x: return 0.0
        xs = sorted(x); return xs[int(0.9 * (len(xs) - 1))]
    P("| %s | %.1f | %.0f | %.0f | %.1f | %.1f | %.1f | %.1f |" % (
        name, statistics.mean(L), med(L), p90(L), statistics.mean(ok) if ok else 0,
        statistics.mean(bad) if bad else 0, statistics.mean(cl) if cl else 0, statistics.mean(nc) if nc else 0))
P()

# ---------- 5) pass@k (A3 forced branches only) ----------
P("## 5. pass@k（仅 A3 强制分支 G=4；自然策略 pass@k 需多次采样评测，当前只有贪心单条）")
P()
P("| 子集 | n | tool pass@1 | tool pass@4 | mental pass@1 | mental pass@4 | oracle@4 max |")
P("|---|---|---|---|---|---|---|")
for sname, pred in [("all", lambda k: True),
                    ("should_tool", lambda k: k in lab and lab[k]["bucket"] == "should_tool"),
                    ("should_mental", lambda k: k in lab and lab[k]["bucket"] == "should_mental"),
                    ("neutral", lambda k: k in lab and lab[k]["bucket"] == "neutral")]:
    ks = [k for k in lab if pred(k)]
    if not ks:
        continue
    n = len(ks)
    P("| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
        sname, n, 100 * sum(lab[k]["vt"] for k in ks) / n, 100 * sum(lab[k]["pass_tool"] for k in ks) / n,
        100 * sum(lab[k]["vm"] for k in ks) / n, 100 * sum(lab[k]["pass_mental"] for k in ks) / n,
        100 * sum(max(lab[k]["pass_tool"], lab[k]["pass_mental"]) for k in ks) / n))
P()

os.makedirs("results", exist_ok=True)
with open("results/P0_ANALYSIS.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))
print("\n[done] -> results/P0_ANALYSIS.md")
