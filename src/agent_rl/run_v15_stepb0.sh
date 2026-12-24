#!/bin/bash
# v15 Phase2 StepB GPU0: arith800 forced G8 轨迹采样 + s101 arith test 基线（tool/none）
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-0}
LOG=logs/v15_stepb0.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"
M=exp/v13s_l45only_s101/final
OUT=data/tooltasks_v3/traj_train_forced_s101_g8.jsonl
if [ ! -s "$OUT" ]; then
  say "sample arith800 forced G8"
  if CUDA_VISIBLE_DEVICES=$DEV $PY sample_modes.py --model "$M" --data data/tooltasks_v3/train.jsonl \
       --modes forced --g 8 --temp 0.9 --doc math_py_full --keep-merged \
       --out "$OUT" --stats-out results/v15_arith800_forced_stats.json \
       > logs/v15_arith800_forced.log 2>&1 && [ -s "$OUT" ]; then
    say "arith800 OK rows=$(wc -l < $OUT)"
  else
    say "arith800 FAIL"
  fi
else
  say "skip arith800 (exists)"
fi
for d in math_py_full none; do
  tag=tool; [ "$d" = "none" ] && tag=none
  OUT2="results/v15_s101_arith_${tag}.jsonl"
  if [ ! -s "$OUT2" ]; then
    say "eval s101 $d"
    if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "$M" --doc "$d" \
         --data data/tooltasks_v3/test.jsonl --n 200 --gpu-mem 0.65 --keep-merged --out "$OUT2" \
         > "logs/v15_s101_arith_${tag}.log" 2>&1 && [ -s "$OUT2" ]; then
      say "eval s101 $tag OK"
    else
      say "eval s101 $tag FAIL"
    fi
  fi
done
say "ALL DONE"
