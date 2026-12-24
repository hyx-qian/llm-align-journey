# -*- coding: utf-8 -*-
"""合成「工具相关性」题池 v2（v14 Phase 1）：3 族，答案由参考代码直接算出。

v2 修正（2026-12-21）：
  - lin_sys：构造整数解 (x,y) → 答案必为整数（消除 \frac vs p/q 归一同题）；允许 sympy 但只靠四则也可
  - enum_mod：缩小范围（3k–12k 个数），题干加一句“Write a short loop to count them.”；题目结构简化
  - arith_chain：不变（探针已 PASS）
每样本带 ref_code（可直接执行得到 gold，供模板轨迹/校验用）。
"""
import argparse
import json
import os
import random
from fractions import Fraction


def _arith(rng, i):
    a = rng.randint(120000, 989999)
    b = rng.randint(1200, 9800)
    c = rng.randint(12000, 98000)
    d = rng.randint(120, 980)
    e = rng.randint(100, 900)
    val = (a * b - c) * d + e
    tpl = rng.randrange(3)
    if tpl == 0:
        q = f"Compute the exact value of $({a} \\times {b} - {c}) \\times {d} + {e}$."
    elif tpl == 1:
        q = f"What is the exact value of $({a} \\cdot {b} - {c}) \\cdot {d} + {e}$?"
    else:
        q = f"Evaluate exactly: $({a} \\times {b} - {c}) \\times {d} + {e}$."
    ref = f"print(({a}*{b}-{c})*{d}+{e})"
    return {"id": f"arith_{i}", "family": "arith_chain", "question": q,
            "gold": str(val), "ref_code": ref}


def _enum(rng, i):
    L = rng.randint(1000, 9000)
    R = L + rng.randint(3000, 12000)
    m = rng.choice([7, 9, 11, 13, 17])
    r = rng.randrange(m)
    want_even = rng.random() < 0.5
    par = "even" if want_even else "odd"
    cnt = 0
    for n in range(L, R + 1):
        if n % m == r and (sum(map(int, str(n))) % 2 == (0 if want_even else 1)):
            cnt += 1
    q = (f"How many integers $n$ with ${L} \\le n \\le {R}$ satisfy both "
         f"$n \\equiv {r} \\pmod{{{m}}}$ and the sum of the decimal digits of $n$ is {par}$? "
         "Write a short loop to count them.")
    ref = (
        "count = 0\n"
        f"for n in range({L}, {R} + 1):\n"
        f"    if n % {m} == {r} and sum(map(int, str(n))) % 2 == {0 if want_even else 1}:\n"
        "        count += 1\n"
        "print(count)"
    )
    return {"id": f"enum_{i}", "family": "enum_mod", "question": q,
            "gold": str(cnt), "ref_code": ref}


def _linsys(rng, i):
    while True:
        a = rng.choice([x for x in range(-9, 10) if x != 0])
        b = rng.choice([x for x in range(-9, 10) if x != 0])
        c = rng.choice([x for x in range(-9, 10) if x != 0])
        d = rng.choice([x for x in range(-9, 10) if x != 0])
        if a * d - b * c != 0:
            break
    x0 = rng.randint(-15, 15)
    y0 = rng.randint(-15, 15)
    if x0 == 0 and y0 == 0:
        x0 = 3
    e = a * x0 + b * y0
    f = c * x0 + d * y0
    q = (f"Solve the system ${a}x + {b}y = {e}$ and ${c}x + {d}y = {f}$ for $x$. "
         "The answer is an integer.")
    ref = ("from fractions import Fraction\n"
           f"print(Fraction({e}*{d}-{b}*{f}, {a}*{d}-{b}*{c}))")
    return {"id": f"lin_{i}", "family": "lin_sys", "question": q,
            "gold": str(x0), "ref_code": ref}


GENS = {"arith_chain": _arith, "enum_mod": _enum, "lin_sys": _linsys}


def gen(n_per_family, seed, families=None):
    rng = random.Random(seed)
    rows = []
    fams = list(families) if families else list(GENS.keys())
    for fam in fams:
        fn = GENS[fam]
        for i in range(n_per_family):
            rows.append(fn(rng, i))
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/tooltasks_v2")
    ap.add_argument("--train-per", type=int, default=200)
    ap.add_argument("--dev-per", type=int, default=66)
    ap.add_argument("--test-per", type=int, default=66)
    ap.add_argument("--probe-per", type=int, default=20)
    ap.add_argument("--families", default="", help="逗号分隔: arith_chain,enum_mod,lin_sys; 空=全部")
    args = ap.parse_args()
    fams = [x.strip() for x in args.families.split(",") if x.strip()] or None
    os.makedirs(args.out_dir, exist_ok=True)
    specs = {"probe_60": (args.probe_per, 999), "train": (args.train_per, 1),
             "dev": (args.dev_per, 2), "test": (args.test_per, 3)}
    for name, (npf, seed) in specs.items():
        rows = gen(npf, seed, fams)
        p = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows -> {p}")
    r = json.loads(open(os.path.join(args.out_dir, "probe_60.jsonl")).readline())
    print("example:", r["family"], r["question"], "| gold=", r["gold"])


if __name__ == "__main__":
    main()
