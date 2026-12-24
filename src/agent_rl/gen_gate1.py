# -*- coding: utf-8 -*-
"""Gate1 数据：easy-arith（同格式、心算可做）训练/测试 + medium/hard 难度梯测试。"""
import json, random

def easy(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        a = rng.randint(12, 49); b = rng.randint(2, 9); c = rng.randint(10, 99)
        val = a * b + c
        q = "Compute the exact value of $%d \\times %d + %d$." % (a, b, c)
        rows.append({"id": "easy_%d" % i, "family": "arith_easy", "question": q,
                     "gold": str(val), "ref_code": "print(%d*%d+%d)" % (a, b, c)})
    return rows

def medium(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        a = rng.randint(100, 999); b = rng.randint(12, 99); c = rng.randint(1000, 9999)
        val = a * b + c
        q = "Compute the exact value of $%d \\times %d + %d$." % (a, b, c)
        rows.append({"id": "med_%d" % i, "family": "arith_mid", "question": q,
                     "gold": str(val), "ref_code": "print(%d*%d+%d)" % (a, b, c)})
    return rows

def hard(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        a = rng.randint(1000000, 9899999); b = rng.randint(10000, 98999)
        c = rng.randint(100000, 989999); d = rng.randint(100, 989)
        e = rng.randint(1000, 98999)
        val = (a * b - c) * d + e
        q = "Compute the exact value of $(%d \\times %d - %d) \\times %d + %d$." % (a, b, c, d, e)
        rows.append({"id": "hard_%d" % i, "family": "arith_hard", "question": q,
                     "gold": str(val), "ref_code": "print((%d*%d-%d)*%d+%d)" % (a, b, c, d, e)})
    return rows

def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows))

if __name__ == "__main__":
    write("data/tooltasks_v3/easy_train400.jsonl", easy(400, 31))
    write("data/tooltasks_v3/easy_test200.jsonl", easy(200, 32))
    write("data/tooltasks_v3/mid_test200.jsonl", medium(200, 33))
    write("data/tooltasks_v3/hard_test200.jsonl", hard(200, 34))
