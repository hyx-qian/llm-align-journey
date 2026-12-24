#!/bin/bash
# v14 Phase1b (full-python, math_py_full) GPU0: 1.5B s101 三模式探针 + train forced 采样
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-0}
LOG=logs/v14_fullprobe0.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"
M=exp/v13s_l45only_s101/final
run() { # tag data modes g out stats
  local tag=$1 data=$2 modes=$3 g=$4 out=$5 st=$6
  if [ -s "$out" ]; then say "skip $tag"; return 0; fi
  say "run $tag"
  if CUDA_VISIBLE_DEVICES=$DEV $PY sample_modes.py --model "$M" --data "$data" --modes "$modes" \
       --g "$g" --temp 0.9 --doc math_py_full --keep-merged --out "$out" --stats-out "$st" \
       > "logs/${tag}.log" 2>&1 && [ -s "$out" ]; then
    say "done $tag"
  else
    say "FAIL $tag"
  fi
}
run v14fp_s101_probe60  data/tooltasks_v2/probe_60.jsonl      none,natural,forced 8 results/v14fp_s101_probe60.jsonl  results/v14fp_s101_probe60_stats.json
run v14fp_s101_l45dev60 data/tooltasks_v2/probe_l45dev60.jsonl none,natural,forced 8 results/v14fp_s101_l45dev60.jsonl results/v14fp_s101_l45dev60_stats.json
run v14fp_s101_gsm40    data/tooltasks/gsm8k_probe40.jsonl    none,natural,forced 8 results/v14fp_s101_gsm40.jsonl    results/v14fp_s101_gsm40_stats.json
run v14fp_train_forced  data/tooltasks_v2/train.jsonl         forced               8 data/tooltasks_v2/traj_train_forced_s101_g8.jsonl results/v14fp_train_forced_stats.json
md=$($PY lora_resolve.py --adapter "$M" --dry-run 2>/dev/null | tail -1)
case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
say "ALL DONE"
