#!/bin/bash
# 2-GPU DDP launcher for grpo_route.py (each rank sees its own single GPU as cuda:0)
cd /data01/huyx/study/projects/llm-align-journey/src/agent_rl || exit 1
PY=/home/huyx/miniforge3/envs/align/bin/python
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29537 WORLD_SIZE=2
LOGDIR=/data01/huyx/study/auto/logs
TAG="${DDP_TAG:-rl7a}"
CUDA_VISIBLE_DEVICES=0 RANK=0 LOCAL_RANK=0 $PY grpo_route.py --ddp "$@" > ${LOGDIR}/${TAG}_r0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 RANK=1 LOCAL_RANK=1 $PY grpo_route.py --ddp "$@" > ${LOGDIR}/${TAG}_r1.log 2>&1 &
P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
echo "ddp done rank0=$R0 rank1=$R1"
if [ $R0 -ne 0 ] || [ $R1 -ne 0 ]; then exit 1; fi
exit 0
