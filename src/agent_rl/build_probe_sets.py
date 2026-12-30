# -*- coding: utf-8 -*-
"""构建 eval 探针集：7 套评测集（各取前 n 行，与 eval_doc_baseline 完全同题）合并成 eval_all1700.jsonl。"""
import json, os, collections
os.chdir('/data01/huyx/study/projects/llm-align-journey/src/agent_rl')
SETS = [("gsm500", "data/tooltasks_v3/gsm8k_test500.jsonl", 500),
        ("l13", "data/math/eval/math_L13_iid_test_200.jsonl", 200),
        ("l45", "data/math/eval/math_L45.jsonl", 200),
        ("mid", "data/tooltasks_v3/mid_test200.jsonl", 200),
        ("hard", "data/tooltasks_v3/hard_test200.jsonl", 200),
        ("easy", "data/tooltasks_v3/easy_arith_test200_strict.jsonl", 200),
        ("arith", "data/tooltasks_v3/test.jsonl", 200)]
out = []
for dom, path, n in SETS:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][:n]
    assert len(rows) == n, (dom, len(rows))
    for r in rows:
        out.append({"question": r["question"], "gold": str(r["gold"]), "family": dom, "source_eval": dom})
qs = [r["question"] for r in out]
print("total", len(out), "unique", len(set(qs)), dict(collections.Counter(r["family"] for r in out)))
with open("data/rl_v17/eval_all1700.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote data/rl_v17/eval_all1700.jsonl")
