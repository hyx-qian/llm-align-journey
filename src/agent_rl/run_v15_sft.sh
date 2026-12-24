#!/bin/bash
# v15 Phase2: T1/T2/T3 × seeds{101,202} SFT + arith test (tool/none) 评测 —— 单卡顺序
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
LOG=logs/v15_sft_chain.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"

for arm in T1 T2 T3; do
  for seed in 101 202; do
    name=v15_${arm}_s${seed}
    if [ -f "exp/${name}/final/adapter_config.json" ]; then say "skip train $name"; continue; fi
    say "train $name <- data/sft_v15/${arm}.jsonl (seed $seed)"
    if CUDA_VISIBLE_DEVICES=$DEV $PY train_sft.py --data "data/sft_v15/${arm}.jsonl" \
         --out "exp/${name}" --model exp/qwen1.5b_untied --epochs 1 --batch 2 --grad-accum 4 --seed $seed \
         > "logs/${name}_sft.log" 2>&1 && [ -f "exp/${name}/final/adapter_config.json" ]; then
      say "train $name OK"
    else
      say "train $name FAIL"
    fi
  done
done

for arm in T1 T2 T3; do
  for seed in 101 202; do
    name=v15_${arm}_s${seed}
    if [ ! -f "exp/${name}/final/adapter_config.json" ]; then say "no model $name"; continue; fi
    for d in math_py_full none; do
      tag=tool; [ "$d" = "none" ] && tag=none
      OUT="results/${name}_arith_${tag}.jsonl"
      if [ -s "$OUT" ]; then say "skip eval $name $tag"; continue; fi
      say "eval $name $tag"
      if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "exp/${name}/final" --doc "$d" \
           --data data/tooltasks_v3/test.jsonl --n 200 --gpu-mem 0.65 --keep-merged --out "$OUT" \
           > "logs/${name}_arith_${tag}.log" 2>&1 && [ -s "$OUT" ]; then
        say "eval $name $tag OK"
      else
        say "eval $name $tag FAIL"
      fi
    done
    md=$($PY lora_resolve.py --adapter "exp/${name}/final" --dry-run 2>/dev/null | tail -1)
    case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
  done
done
say "ALL DONE"
