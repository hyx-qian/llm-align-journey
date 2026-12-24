#!/bin/bash
# v16 Gate1（GPU1 单卡）：easy_train800 none G8 采样 → T2e/T3e 数据 → 4 次 SFT → 5 套评测
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export HF_HUB_OFFLINE=1
DEV=${CUDA_VISIBLE_DEVICES:-1}
LOG=logs/v16_gate1_chain.log
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
say "START CUDA=$DEV"

# 1) 生成 easy_train800（不同 seed，避免与评测重叠）
$PY - <<'PY'
import json
from gen_gate1 import easy
rows = easy(800, 71)
with open("data/tooltasks_v3/easy_train800.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("easy_train800", len(rows))
PY

M=exp/v13s_l45only_s101/final
TR="data/tooltasks_v3/traj_easy_none_s101_g8.jsonl"
if [ ! -s "$TR" ]; then
  say "sample easy mental (none G8)"
  if CUDA_VISIBLE_DEVICES=$DEV $PY sample_modes.py --model "$M" --data data/tooltasks_v3/easy_train800.jsonl \
       --modes none --g 8 --temp 0.9 --doc math_py_full --keep-merged \
       --out "$TR" --stats-out results/v16_easy_none_stats.json \
       > logs/v16_easy_none.log 2>&1 && [ -s "$TR" ]; then
    say "easy sample OK rows=$(wc -l < $TR)"
  else
    say "easy sample FAIL"; exit 1
  fi
else
  say "skip easy sample"
fi

# 2) 构建 T2e/T3e
if $PY build_gate1_sft.py > logs/v16_build_gate1.log 2>&1; then
  say "build T2e/T3e OK"
else
  say "build FAIL"; exit 1
fi

# 3) 4 次 SFT
for arm in T2e T3e; do
  for seed in 101 202; do
    name=v16_${arm}_s${seed}
    if [ -f "exp/${name}/final/adapter_config.json" ]; then say "skip train $name"; continue; fi
    say "train $name"
    if CUDA_VISIBLE_DEVICES=$DEV $PY train_sft.py --data "data/sft_v16/${arm}.jsonl" --out "exp/${name}" \
         --model exp/qwen1.5b_untied --epochs 1 --batch 2 --grad-accum 4 --seed $seed \
         > "logs/${name}_sft.log" 2>&1 && [ -f "exp/${name}/final/adapter_config.json" ]; then
      say "train $name OK"
    else
      say "train $name FAIL"
    fi
  done
done

# 4) 评测 5 套
for arm in T2e T3e; do
  for seed in 101 202; do
    name=v16_${arm}_s${seed}
    [ -f "exp/${name}/final/adapter_config.json" ] || continue
    for sp in "arith:data/tooltasks_v3/test.jsonl:200" "easy:data/tooltasks_v3/easy_arith_test200.jsonl:200" "mid:data/tooltasks_v3/mid_test200.jsonl:200" "hard:data/tooltasks_v3/hard_test200.jsonl:200" "l13:data/math/eval/math_L13_iid_test_200.jsonl:200"; do
      set=${sp%%:*}; rest=${sp#*:}; data=${rest%:*}; n=${rest##*:}
      OUT="results/v16_${name}_${set}.jsonl"
      if [ -s "$OUT" ]; then say "skip eval $name $set"; continue; fi
      say "eval $name $set"
      if CUDA_VISIBLE_DEVICES=$DEV $PY eval_doc_baseline.py --model "exp/${name}/final" --doc math_py_full \
           --data "$data" --n "$n" --gpu-mem 0.65 --keep-merged --out "$OUT" \
           > "logs/v16_${name}_${set}.log" 2>&1 && [ -s "$OUT" ]; then
        say "done $name $set"
      else
        say "FAIL $name $set"
      fi
    done
    md=$($PY lora_resolve.py --adapter "exp/${name}/final" --dry-run 2>/dev/null | tail -1)
    case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
  done
done
md=$($PY lora_resolve.py --adapter "$M" --dry-run 2>/dev/null | tail -1)
case "$md" in */exp/_merged_cache/*) rm -rf "$md" ;; esac
say "ALL DONE"
