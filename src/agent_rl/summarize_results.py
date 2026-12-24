import json, glob, os, sys

root = sys.argv[1] if len(sys.argv) > 1 else "results"
pat = sys.argv[2] if len(sys.argv) > 2 else "v16_v16_*.jsonl"
files = sorted(glob.glob(os.path.join(root, pat)))

def load(fp):
    rows = [json.loads(l) for l in open(fp) if l.strip()]
    return rows

print(f"{'arm':<12}{'bench':<8}{'n':>5}{'EM%':>8}{'call%':>8}{'meanCalls':>11}{'calls>=1 EM%':>14}{'calls==0 EM%':>14}")
agg = {}
for fp in files:
    base = os.path.basename(fp).replace("v16_v16_", "").replace(".jsonl", "")
    arm, bench = base.rsplit("_", 1)
    rows = load(fp)
    n = len(rows)
    em = sum(float(r.get("em", 0)) for r in rows) / n * 100
    calls = [int(r.get("calls", 0) or 0) for r in rows]
    callp = sum(1 for c in calls if c >= 1) / n * 100
    mc = sum(calls) / n
    withc = [float(r.get("em", 0)) for r, c in zip(rows, calls) if c >= 1]
    noc = [float(r.get("em", 0)) for r, c in zip(rows, calls) if c == 0]
    e1 = sum(withc) / len(withc) * 100 if withc else float("nan")
    e0 = sum(noc) / len(noc) * 100 if noc else float("nan")
    print(f"{arm:<12}{bench:<8}{n:>5}{em:>8.1f}{callp:>8.1f}{mc:>11.2f}{e1:>14.1f}{e0:>14.1f}")
    agg.setdefault((arm, bench), []).append((em, callp, mc))

print("\n== per bench, mean±sd over seeds ==")
print(f"{'bench':<8}{'arm':<14}{'EM% mean±sd':>18}{'call% mean±sd':>18}{'calls mean':>12}")
for bench in ["arith", "easy", "mid", "hard", "l13"]:
    for arm in ["T2e", "T3e"]:
        vals = None
        for (a, b), lst in agg.items():
            aid, b2 = a.rsplit("_s", 1)
            if aid == arm and b == bench:
                vals = lst
        if not vals:
            continue
        ems = [v[0] for v in vals]
        cps = [v[1] for v in vals]
        mcs = [v[2] for v in vals]
        def ms(x):
            if len(x) == 1:
                return f"{x[0]:.1f}"
            m = sum(x) / len(x)
            sd = (sum((t - m) ** 2 for t in x) / (len(x) - 1)) ** 0.5
            return f"{m:.1f}±{sd:.1f}"
        print(f"{bench:<8}{arm:<14}{ms(ems):>18}{ms(cps):>18}{sum(mcs)/len(mcs):>12.2f}")
