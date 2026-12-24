#!/bin/bash
# v15 保持/路由评测：MODELS="a b c" 逐个模型跑 5 个集（tool-on math_py_full）
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
TAGLOG=${TAGLOG:-logs/v15_retention_${DEV}.log}
MODELS=${MODELS:-"v15_T1_s101 v15_T2_s101 v15_T3_s101"}
: > "$TAGLOG"
say(){ echo "[$(date +%H:%M:%S)] $*" >> "$TAGLOG"; }
say "START CUDA=$DEV MODELS=$MODELS"

for m in $MODELS; do
  case "$m" in
    v13s_l45only_s101) MP="exp/v13s_l45only_s101/final" ;;
    *) MP="exp/${m}/final" ;;
  esac
  [ -f "$MP/adapter_config.json" ] || { say "MISSING $MP"; continue; }
  for sp in "gsm500:data/tooltasks_v3/gsm8k_test500.jsonl:500" "l13:data/math/eval/math_L13_iid_test_200.jsonl:200" "pre:data/math/eval/math_L13_holdout.jsonl:200" "l45:data/math/eval/math_L45.jsonl:200" "easy:data/tooltasks_v3/easy_arith_test200.jsonl:200"; do
    set=${sp%%:*}; rest=${sp#*:}; data=${rest%:*}; n=${rest##*:}
    OUT="results/v15ret_${m}_${set}.jsonl"
    if [ -s "$OUT" ]; then say "skip $m $set"; continue; fi
    say "eval $m $set n=$n"
    if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "$MP" --doc math_py_full \
         --data "$data" --n "$n" --gpu-mem 0.65 --keep-merged --out "$OUT" \
         > "logs/v15ret_${m}_${set}.log" 2>&1 && [ -s "$OUT" ]; then
      say "done $m $set"
    else
      say "FAIL $m $set"
    fi
  done
  md=$($PY lora_resolve.py --adapter "$MP" --dry-run 2>/dev/null | tail -1)
  case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
done
say "ALL DONE"
