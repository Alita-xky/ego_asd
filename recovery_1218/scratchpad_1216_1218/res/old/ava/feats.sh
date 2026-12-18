#!/bin/bash
# AVA frozen features on NPU 4-7 only (each process sees only its own card via ASCEND_RT_VISIBLE_DEVICES).
# 11-27 third start: DOLPHIN now runs faces in chunks of 32 (bounded memory), 8 procs (2 per card); (split, shard) pairs
# with a done file are skipped; Whisper only for what is missing. Arrays were created with --init at 13:05.
. /home/ma-user/modelarts/user-job-dir/ego_asd/ava/env.sh
P=$R/base_pipeline.log; L=$A/logs; D=$A/dfeat; W=$A/wfeat
for i in $(seq 0 7); do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i % 4))
    for s in test train val; do
      [ -f $D/${s}_done_$i.txt ] && continue
      python -m avsl.dolphin_feats --split $s --mode pre --shard $i --nshards 8 --device npu:0 --bs 16 --out $D --workers 6 > $L/dfeat_${s}_$i.log 2>&1
    done ) &
done
for i in 0 1 2 3; do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
    for s in test train val; do
      [ -f $W/${s}_done_$i.txt ] && continue
      python -m avsl.whisper_feats --split $s --shard $i --nshards 4 --device npu:0 --out $W > $L/wfeat_${s}_$i.log 2>&1
    done ) &
done; wait
nd=$(ls $D/*_done_*.txt | wc -l); nw=$(ls $W/*_done_*.txt | wc -l)
echo "$(date +%m-%d_%H:%M) AVA_FEATS_DONE dolphin $nd/24 whisper $nw/12" >> $P
