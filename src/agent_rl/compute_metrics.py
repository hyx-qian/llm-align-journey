# -*- coding: utf-8 -*-
"""统一指标计算（PLAN v10 的 10 项，除 CPRP/Sub 需专门实验）。

用法：
  python compute_metrics.py results/v3_base_L45.jsonl results/v3_sft_L45.jsonl ...
  python compute_metrics.py --dir results --pattern "v3_*.jsonl"

输出：表格（markdown 友好）+ 可选 json（--json out.json）
"""
import argparse
import glob
import json
import os
import re
import statistics

BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def norm(x):
    s = str(x or "")
    s = s.replace("$", "").replace(" ", "").replace("\u00a0", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    s = s.replace("\\displaystyle", "")
    return s.strip()


def n_tok_from(traj, tokenizer=None):
    """粗估 token：字符数/3.5（无 tokenizer 时的兜底）。"""
    total = sum(len(str(c)) for _, c in (traj or []))
    return int(total / 3.5)


def metrics_of(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    n = len(rows)
    if n == 0:
        return None

    em = sum(r.get("em", 0) for r in rows) / n
    fmt = sum(1 for r in rows if r.get("format")) / n
    ok = sum(1 for r in rows if r.get("em"))
    # ExecSR：从轨迹推算（有 tool 结果且不含 ERROR）
    def _tool_ok(r):
        traj = r.get("trajectory") or []
        msgs = [c for role, c in traj if role == "tool"]
        return bool(msgs) and any("ERROR" not in str(m) for m in msgs)
    called = [r for r in rows if r.get("calls", 0) > 0]
    exec_sr = (sum(1 for r in called if _tool_ok(r)) / n) if n else 0
    # turns
    turns = [r.get("turns", 0) or r.get("turns_used", 0) or 0 for r in rows]
    # token：优先用记录，否则按轨迹字符估
    toks = []
    for r in rows:
        t = r.get("doc_tokens") or r.get("in_tokens")
        o = r.get("out_tokens")
        if t is not None and o is not None:
            toks.append(t + o)
        else:
            toks.append(n_tok_from(r.get("trajectory")))
    tok_per_q = statistics.mean(toks) if toks else 0
    # latency
    lats = [r.get("latency_ms") for r in rows if r.get("latency_ms") is not None]
    sec_per_q = statistics.mean(lats) / 1000 if lats else 0
    # Cost-of-Pass：每个正解消耗的 token
    cop = (sum(toks) / ok) if ok else float("inf")

    return {
        "n": n,
        "EM": em,
        "ExecSR": exec_sr,
        "format": fmt,
        "turns": statistics.mean(turns) if turns else 0,
        "tok/question": tok_per_q,
        "sec/question": sec_per_q,
        "Cost-of-Pass": cop,
        "calls>0": len(called) / n,
    }


def fmt_row(name, m):
    if not m:
        return f"{name:28} 未完成"
    cop = f"{m['Cost-of-Pass']:.0f}" if m["Cost-of-Pass"] != float("inf") else "inf"
    return (f"{name:28} {m['n']:4d} {m['EM']*100:6.1f}% {m['ExecSR']*100:6.1f}% "
            f"{m['format']*100:5.0f}% {m['turns']:5.2f} {m['tok/question']:7.0f} "
            f"{m['sec/question']:6.1f} {cop:>7} {m['calls>0']*100:5.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--pattern", default="*.jsonl")
    ap.add_argument("--json", default=None, help="导出 JSON 路径")
    args = ap.parse_args()

    files = list(args.files)
    if args.dir:
        files += sorted(glob.glob(os.path.join(args.dir, args.pattern)))

    header = (f"{'组':28} {'n':>4} {'EM':>7} {'ExecSR':>7} {'fmt':>6} {'turns':>6} "
              f"{'tok/题':>8} {'秒/题':>7} {'CoP':>7} {'调用率':>6}")
    print(header)
    print("-" * len(header))
    all_m = {}
    for f in files:
        name = os.path.basename(f).replace(".jsonl", "")
        m = metrics_of(f)
        all_m[name] = m
        print(fmt_row(name, m))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(all_m, fh, ensure_ascii=False, indent=1)
        print(f"\n[导出] {args.json}")


if __name__ == "__main__":
    main()
