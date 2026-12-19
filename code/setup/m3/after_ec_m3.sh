#!/bin/bash
# 2026-12-19 m3 relay: wait for the EasyCom re-extraction, then REBUILD_COMMANDS stages 6 (prep, 12 sessions),
# 7 (DOLPHIN + Whisper, AVSL_K=5) and 8 (ec_split9) on cards 4-7. Log lines go to $R/pipeline.log.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log
log() { echo "$(date +%m-%d_%H:%M) after_ec_m3: $*" >> $LOG; }
log "waiting for EasyCom extraction"
while true; do
  t=$(sed -n '/EXTRACT_START EasyComDataset (part 019 re-fetched)/,$p' $R/dl/dl.log)
  echo "$t" | grep -q "EXTRACT_OK EasyComDataset" && break
  echo "$t" | grep -q "EXTRACT_FAIL EasyComDataset" && { log "EXTRACT_FAIL, stop"; exit 1; }
  sleep 60
done
. $R/zhao_env.sh > /dev/null 2>&1; E=$R/ec; mkdir -p $E/logs
export EGO_MODELS=$R/models ASD_CACHE=$E/asd_cache AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta \
       EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out EASYCOM=$R/easycom/data AVSL_K=5 DOLPHIN_DIR=$R/third_party/dolphin \
       HF_HOME=$R/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
cd $R/code

# stage 6: prep, one process per session, cards 4-7
log "stage 6 prep start"
for s in $(seq 1 12); do ASCEND_RT_VISIBLE_DEVICES=$((4 + s % 4)) EGO_DEV=npu:0 python -m avsl.easycom_prep --session $s > $E/logs/prep_$s.log 2>&1 & done; wait
n=$(grep -l SESSION_DONE $E/logs/prep_*.log | wc -l)
[ "$n" = 12 ] || { log "stage 6 only $n/12 sessions done, stop"; exit 1; }
python -m avsl.easycom_prep --meta > $E/logs/meta.log 2>&1 || { log "stage 6 meta failed, stop"; exit 1; }
log "EC_STAGE6_DONE 12/12 + meta"

# stage 7: DOLPHIN (no --sep) + Whisper, 4 shards on cards 4-7
python -m avsl.dolphin_feats --init --out $E/dfeat > $E/logs/dinit.log 2>&1 && python -m avsl.whisper_feats --init --out $E/wfeat > $E/logs/winit.log 2>&1 \
  || { log "stage 7 init failed, stop"; exit 1; }
f() { for s in train val test; do ASCEND_RT_VISIBLE_DEVICES=$((4 + $1)) python -m avsl.dolphin_feats --split $s --mode pre --shard $1 --nshards 4 --device npu:0 --out $E/dfeat --workers 6 --dolphin_dir $DOLPHIN_DIR; done
      for s in train val test; do ASCEND_RT_VISIBLE_DEVICES=$((4 + $1)) python -m avsl.whisper_feats --split $s --shard $1 --nshards 4 --device npu:0 --out $E/wfeat; done; }
for i in 0 1 2 3; do f $i > $E/logs/feat_$i.log 2>&1 & done; wait
nd=$(ls $E/dfeat/*_done_* 2>/dev/null | wc -l); nw=$(ls $E/wfeat/*_done_* 2>/dev/null | wc -l)
[ "$nd" = 12 ] && [ "$nw" = 12 ] || { log "stage 7 done marks dfeat $nd wfeat $nw (want 12/12), stop"; exit 1; }
log "EC_STAGE7_DONE dfeat $nd wfeat $nw"

# stage 8: 9-session split
EGO_META=$E/meta python -m avsl.ec_split9 > $E/logs/split9.log 2>&1
grep -q "SPLIT9 OK" $E/logs/split9.log && log "EC_STAGE8_DONE SPLIT9 OK" || { log "stage 8 split9 failed"; exit 1; }
