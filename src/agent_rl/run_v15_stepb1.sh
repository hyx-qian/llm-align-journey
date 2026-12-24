#!/bin/bash
# v15 Phase2 StepB GPU1: mental 负样本采样（GSM500/L13 500 natural G8）+ base 模型 arith test 基线
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
LOG=logs/v15_stepb1.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"
M=exp/v13s_l45only_s101/final
BASE=${BASE:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}
for sp in "gsm:data/tooltasks_v3/mental_gsm500.jsonl" "l13:data/tooltasks_v3/mental_l13_500.jsonl"; do
  tag=${sp%%:*}; data=${sp#*:}
  OUT="data/tooltasks_v3/traj_mental_${tag}_s101_g8.jsonl"
  if [ -s "$OUT" ]; then say "skip mental $tag"; continue; fi
  say "sample mental $tag natural G8"
  if CUDA_VISIBLE_DEVICES=$DEV $PY sample_modes.py --model "$M" --data "$data" \
       --modes natural --g 8 --temp 0.9 --doc math_py_full --keep-merged \
       --out "$OUT" --stats-out "results/v15_mental_${tag}_stats.json" \
       > "logs/v15_mental_${tag}.log" 2>&1 && [ -s "$OUT" ]; then
    say "mental $tag OK rows=$(wc -l < $OUT)"
  else
    say "mental $tag FAIL"
  fi
done
for d in math_py_full none; do
  tag=tool; [ "$d" = "none" ] && tag=none
  OUT2="results/v15_base_arith_${tag}.jsonl"
  if [ ! -s "$OUT2" ]; then
    say "eval base $d"
    if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "$BASE" --doc "$d" \
         --data data/tooltasks_v3/test.jsonl --n 200 --gpu-mem 0.65 --out "$OUT2" \
         > "logs/v15_base_arith_${tag}.log" 2>&1 && [ -s "$OUT2" ]; then
      say "eval base $tag OK"
    else
      say "eval base $tag FAIL"
    fi
  fi
done
say "ALL DONE"
