#!/bin/bash
# RL 测速：grad-ckpt 开/关 各 3 iter（同步频率 sync-every 12 下不计重建；看 roll/grad/rep 拆分）
cd /data01/huyx/study/projects/llm-align-journey/src/agent_rl || exit 1
PY=/home/huyx/miniforge3/envs/align/bin/python
LOG=/data01/huyx/study/auto/logs/rl4_speedtest_inner.log
COMMON="--data data/rl_v17/pool_r4.jsonl --model exp/a3_tir_s101/final --iters 3 --batch 4 --g 8 --lr 1e-5 --beta 0.04 --sync-every 12 --reward-mode R0_outcome --doc math_py_full --gpu-mem 0.32 --replay-data data/sft_tir_r2/mixA3.jsonl --replay-weight 0.3 --replay-batch 4 --cost-calls 0 --keep-merged"
echo "=== BASE grad-ckpt ON ===" > "$LOG"
$PY grpo_multiturn.py $COMMON --out exp/rl4_speed_base >> "$LOG" 2>&1
echo "=== NOCKPT ===" >> "$LOG"
$PY grpo_multiturn.py $COMMON --out exp/rl4_speed_nockpt --no-grad-ckpt >> "$LOG" 2>&1
