#!/bin/bash
# 2026-12-19 m3 relay: wait for the Ego4D AV download + checksum check, then REBUILD_COMMANDS stage 9
# (prep 24 shards, full --meta once, DOLPHIN + Whisper on cards 4-7). Log lines go to $R/pipeline.log.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log
log() { echo "$(date +%m-%d_%H:%M) after_e4d_m3: $*" >> $LOG; }
log "waiting for EGO4D_DL_DONE"
while true; do
  grep -q EGO4D_DL_DONE $R/ego4d_logs/dl.log 2>/dev/null && break
  grep -q EGO4D_DL_FAIL $R/ego4d_logs/dl.log 2>/dev/null && { log "EGO4D_DL_FAIL, stop"; exit 1; }
  sleep 60
done
. $R/ego4d/env.sh > /dev/null 2>&1; L=$E/logs; D=$E/dfeat; W=$E/wfeat; mkdir -p $L $D $W; export OMP_NUM_THREADS=2
log "stage 9 prep start"
for i in $(seq 0 23); do ( ASCEND_RT_VISIBLE_DEVICES=$((4 + i % 4)) EGO_DEV=npu:0 python -m avsl.ego4d_prep --shard $i --nshards 24 > $L/prep_$i.log 2>&1 ) & done; wait
n=$(ls $E/meta/parts/*.json 2>/dev/null | wc -l)
[ "$n" = 439 ] || { log "stage 9 prep parts $n (want 439), stop"; exit 1; }
python -m avsl.ego4d_prep --meta > $L/meta_all.log 2>&1 || { log "stage 9 meta failed, stop"; exit 1; }
log "E4D_PREP_DONE parts $n + meta"
python -m avsl.dolphin_feats --init --init_splits train,val,test --out $D > $L/dinit.log 2>&1 && \
python -m avsl.whisper_feats --init --init_splits train,val,test --out $W > $L/winit.log 2>&1 || { log "stage 9 feat init failed, stop"; exit 1; }
for i in 0 1 2 3; do ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
  for s in test val train; do python -m avsl.dolphin_feats --split $s --mode pre --shard $i --nshards 4 --device npu:0 --bs 16 --out $D --workers 6; done ) > $L/dfeat_$i.log 2>&1 & done
for i in 0 1 2 3; do ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
  for s in test val train; do python -m avsl.whisper_feats --split $s --shard $i --nshards 4 --device npu:0 --out $W; done ) > $L/wfeat_$i.log 2>&1 & done
wait
nd=$(ls $D/*_done_* 2>/dev/null | wc -l); nw=$(ls $W/*_done_* 2>/dev/null | wc -l)
[ "$nd" = 12 ] && [ "$nw" = 12 ] && log "E4D_STAGE9_DONE dfeat $nd wfeat $nw" || log "stage 9 feats done marks dfeat $nd wfeat $nw (want 12/12)"
