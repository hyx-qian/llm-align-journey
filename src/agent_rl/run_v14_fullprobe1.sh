#!/bin/bash
# v14 Phase1b (full-python) GPU1: 7B natural/forced on v2 probe60 + L45 dev60
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
LOG=logs/v14_fullprobe1.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"
M7=${M7:-$HOME/models/qwen2.5-7b-instruct}
run() { # tag data modes g out stats
  local tag=$1 data=$2 modes=$3 g=$4 out=$5 st=$6
  if [ -s "$out" ]; then say "skip $tag"; return 0; fi
  say "run $tag"
  if CUDA_VISIBLE_DEVICES=$DEV $PY sample_modes.py --model "$M7" --data "$data" --modes "$modes" \
       --g "$g" --temp 0.9 --doc math_py_full --gpu-mem 0.65 --out "$out" --stats-out "$st" \
       > "logs/${tag}.log" 2>&1 && [ -s "$out" ]; then
    say "done $tag"
  else
    say "FAIL $tag"
  fi
}
run v14fp_7b_probe60  data/tooltasks_v2/probe_60.jsonl      natural,forced 4 results/v14fp_7b_probe60.jsonl  results/v14fp_7b_probe60_stats.json
run v14fp_7b_l45dev60 data/tooltasks_v2/probe_l45dev60.jsonl natural,forced 4 results/v14fp_7b_l45dev60.jsonl results/v14fp_7b_l45dev60_stats.json
say "ALL DONE"
