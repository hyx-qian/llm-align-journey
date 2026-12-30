#!/bin/bash
# 7-domain eval for an arm: bash eval_arm7.sh rl7b   (model = exp/<arm>_a3/final)
cd /data01/huyx/study/projects/llm-align-journey/src/agent_rl || exit 1
export HF_HUB_OFFLINE=1
PY=/home/huyx/miniforge3/envs/align/bin/python
ARM="$1"
[ -z "$ARM" ] && { echo "usage: eval_arm7.sh <arm>"; exit 2; }
MODEL="exp/${ARM}_a3/final"
[ -d "$MODEL" ] || { echo "missing $MODEL"; exit 3; }
run() { # dom data n
  echo "[eval] $ARM $1 $(date +%H:%M:%S)"
  $PY eval_doc_baseline.py --model "$MODEL" --doc math_py_full --data "$2" --n "$3" --gpu-mem 0.65 --keep-merged --out "results/${ARM}_$1.jsonl" || echo "[warn] $1 failed"
}
run gsm500 data/tooltasks_v3/gsm8k_test500.jsonl 500
run l13 data/math/eval/math_L13_iid_test_200.jsonl 200
run l45 data/math/eval/math_L45.jsonl 200
run mid data/tooltasks_v3/mid_test200.jsonl 200
run hard data/tooltasks_v3/hard_test200.jsonl 200
run easy data/tooltasks_v3/easy_arith_test200_strict.jsonl 200
run arith data/tooltasks_v3/test.jsonl 200
$PY route_report.py --traj results/eval_all_route_a3_g4.jsonl --out "results/route_report_${ARM}.json" --arms "${ARM}"
echo "[eval] done $ARM $(date +%H:%M:%S)"
