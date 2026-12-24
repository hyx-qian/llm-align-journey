#!/bin/bash
# v16 保持补测：GSM500 / Precalc / L45（tool-on math_py_full）+ arith test none 模式
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
TAGLOG=${TAGLOG:-logs/v16_retention_${DEV}.log}
MODELS=${MODELS:-"v16_T2e_s101 v16_T3e_s101"}
: > "$TAGLOG"
say(){ echo "[$(date +%H:%M:%S)] $*" >> "$TAGLOG"; }
say "START CUDA=$DEV MODELS=$MODELS"

for m in $MODELS; do
  MP="exp/${m}/final"
  [ -f "$MP/adapter_config.json" ] || { say "MISSING $MP"; continue; }
  for sp in "gsm500:data/tooltasks_v3/gsm8k_test500.jsonl:500" "pre:data/math/eval/math_L13_holdout.jsonl:200" "l45:data/math/eval/math_L45.jsonl:200" "arithnone:data/tooltasks_v3/test.jsonl:200"; do
    set=${sp%%:*}; rest=${sp#*:}; data=${rest%:*}; n=${rest##*:}
    if [ "$set" = "arithnone" ]; then DOC=none; else DOC=math_py_full; fi
    OUT="results/v16ret_${m}_${set}.jsonl"
    if [ -s "$OUT" ]; then say "skip $m $set"; continue; fi
    say "eval $m $set n=$n"
    if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "$MP" --doc "$DOC" \
         --data "$data" --n "$n" --gpu-mem 0.65 --keep-merged --out "$OUT" \
         > "logs/v16ret_${m}_${set}.log" 2>&1 && [ -s "$OUT" ]; then
      say "done $m $set"
    else
      say "FAIL $m $set"
    fi
  done
  md=$($PY lora_resolve.py --adapter "$MP" --dry-run 2>/dev/null | tail -1)
  case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
done
say "ALL DONE"
