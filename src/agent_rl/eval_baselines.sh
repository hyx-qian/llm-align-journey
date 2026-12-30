#!/bin/bash
# P0-1 补基线：base 1.5B 7 域 + route_start 缺的 3 域（l13/mid/arith）
cd /data01/huyx/study/projects/llm-align-journey/src/agent_rl || exit 1
export HF_HUB_OFFLINE=1
PY=/home/huyx/miniforge3/envs/align/bin/python
run() { # model dom data n out
  echo "[eval] $1 $2 $(date +%H:%M:%S)"
  $PY eval_doc_baseline.py --model "$1" --doc math_py_full --data "$3" --n "$4" --gpu-mem 0.65 --keep-merged --out "$5" || echo "[warn] $1 $2 failed"
}
for spec in \
  "gsm500:data/tooltasks_v3/gsm8k_test500.jsonl:500" \
  "l13:data/math/eval/math_L13_iid_test_200.jsonl:200" \
  "l45:data/math/eval/math_L45.jsonl:200" \
  "mid:data/tooltasks_v3/mid_test200.jsonl:200" \
  "hard:data/tooltasks_v3/hard_test200.jsonl:200" \
  "easy:data/tooltasks_v3/easy_arith_test200_strict.jsonl:200" \
  "arith:data/tooltasks_v3/test.jsonl:200"; do
  dom=${spec%%:*}; rest=${spec#*:}; data=${rest%%:*}; n=${rest##*:}
  run exp/qwen1.5b_untied "$dom" "$data" "$n" "results/base15_${dom}.jsonl"
done
for spec in \
  "l13:data/math/eval/math_L13_iid_test_200.jsonl:200" \
  "mid:data/tooltasks_v3/mid_test200.jsonl:200" \
  "arith:data/tooltasks_v3/test.jsonl:200"; do
  dom=${spec%%:*}; rest=${spec#*:}; data=${rest%%:*}; n=${rest##*:}
  run exp/route_start_a3/final "$dom" "$data" "$n" "results/route_start_${dom}.jsonl"
done
echo "[eval] baselines done $(date +%H:%M:%S)"
