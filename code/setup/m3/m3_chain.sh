#!/bin/bash
# 2026-12-19 19:10 m3 chain (user: all 8 cards allowed, as fast as possible). Replaces the after_ec / after_e4d relays.
# Three branches in parallel, each ends with its features on cards 0-7 (8 shards):
#   ec   : wait for the running EasyCom prep (stage 6) -> meta -> stage 7 -> stage 8 split9 -> stage 16 trackgt + az labels
#   e4d  : wait for the running Ego4D prep (stage 9)   -> meta -> DOLPHIN + Whisper
#   ego  : wait for the EgoCom labels batch (stage 3)   -> stage 4 dircheck (CPU) + stage 11 dfeat_pre --sep / wfeat
# then preflight_m3.py, a 30-step smoke of both trainings, then C2 (card 0) and C2_np15 (card 1).
# Log lines: $R/pipeline.log (m3_chain: ...). Branch flags: $R/chain/<branch>.ok
R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log; NS=8; F=$R/chain; mkdir -p $F
log() { echo "$(date +%m-%d_%H:%M) m3_chain: $*" >> $LOG; }
waitp() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }     # wait until no process matches
SS=$R/recovery_1218/server_scripts

feats() {   # feats <dfeat out> <wfeat out> <log dir> <order> [dolphin extra args...]: init + NS shards on cards 0..NS-1
  local D=$1 W=$2 L=$3 ORDER=$4; shift 4
  python -m avsl.dolphin_feats --init "$@" --out $D > $L/dinit.log 2>&1 || return 1
  python -m avsl.whisper_feats --init --out $W > $L/winit.log 2>&1 || return 1
  for i in $(seq 0 $((NS - 1))); do
    ( export ASCEND_RT_VISIBLE_DEVICES=$i
      for s in $ORDER; do python -m avsl.dolphin_feats --split $s --mode pre "$@" --shard $i --nshards $NS --device npu:0 --out $D --workers 6; done ) > $L/dfeat_$i.log 2>&1 &
    ( export ASCEND_RT_VISIBLE_DEVICES=$i
      for s in $ORDER; do python -m avsl.whisper_feats --split $s --shard $i --nshards $NS --device npu:0 --out $W; done ) > $L/wfeat_$i.log 2>&1 &
  done; wait
  local nd=$(ls $D/*_done_* 2>/dev/null | wc -l) nw=$(ls $W/*_done_* 2>/dev/null | wc -l)
  echo "done marks dfeat $nd wfeat $nw"; [ "$nd" = $((3 * NS)) ] && [ "$nw" = $((3 * NS)) ]
}

ec() {
  . $R/zhao_env.sh > /dev/null 2>&1; E=$R/ec
  export EGO_MODELS=$R/models ASD_CACHE=$E/asd_cache AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta \
         EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out EASYCOM=$R/easycom/data AVSL_K=5 DOLPHIN_DIR=$R/third_party/dolphin \
         HF_HOME=$R/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
  waitp "avsl.easycom_prep --session"
  n=$(grep -l SESSION_DONE $E/logs/prep_*.log | wc -l); [ "$n" = 12 ] || { log "ec: prep only $n/12 sessions, stop"; return 1; }
  if [ "$(ls $E/dfeat/*_done_* 2>/dev/null | wc -l)" = $((3 * NS)) ] && [ "$(ls $E/wfeat/*_done_* 2>/dev/null | wc -l)" = $((3 * NS)) ]; then
    log "ec: stage 6 meta + stage 7 already done, resume at split9"     # never rebuild the meta under finished features
  else
    python -m avsl.easycom_prep --meta > $E/logs/meta.log 2>&1 || { log "ec: meta failed, stop"; return 1; }
    log "ec: EC_STAGE6_DONE 12/12 + meta"
    m=$(feats $E/dfeat $E/wfeat $E/logs "train val test" --dolphin_dir $DOLPHIN_DIR) || { log "ec: stage 7 $m, stop"; return 1; }
    log "ec: EC_STAGE7_DONE $m"
  fi
  export E    # ec_split9 reads $E
  EGO_META=$E/meta python -m avsl.ec_split9 > $E/logs/split9.log 2>&1
  grep -q "SPLIT9 OK" $E/logs/split9.log || { log "ec: split9 failed, stop"; return 1; }
  log "ec: EC_STAGE8_DONE $(grep SPLIT9 $E/logs/split9.log)"
  export EGO_META=$E/meta9 EGO_OUT=$R/labels_out; mkdir -p $E/trackgt $R/s1x/J4E9_W3_s1/idx
  python -m avsl.ec_track_gt --split test --idx $R/s1x/J4E9_W3_s1/idx > $E/logs/trackgt.log 2>&1 || { log "ec: ec_track_gt failed, stop"; return 1; }
  python -m avsl.ec_az_labels > $E/logs/az_labels.log 2>&1 || { log "ec: ec_az_labels failed, stop"; return 1; }
  log "ec: EC_STAGE16_DONE $(grep -h -E "CALIB|TRACKGT" $E/logs/trackgt.log | tr '\n' ' ' | cut -c1-300) | $(tail -1 $E/logs/az_labels.log | cut -c1-200)"
  touch $F/ec.ok
}

e4d() {
  . $R/ego4d/env.sh > /dev/null 2>&1; L=$E/logs; mkdir -p $L; export OMP_NUM_THREADS=2
  waitp "avsl.ego4d_prep --shard"
  n=$(ls $E/meta/parts/*.json 2>/dev/null | wc -l); [ "$n" = 439 ] || { log "e4d: prep parts $n (want 439), stop"; return 1; }
  python -m avsl.ego4d_prep --meta > $L/meta_all.log 2>&1 || { log "e4d: meta failed, stop"; return 1; }
  log "e4d: E4D_PREP_DONE parts $n + meta"
  m=$(feats $E/dfeat $E/wfeat $L "test val train" --bs 16 --init_splits train,val,test) || { log "e4d: feats $m, stop"; return 1; }
  log "e4d: E4D_FEATS_DONE $m"
  touch $F/e4d.ok
}

ego() {
  . $R/zhao_env.sh > /dev/null 2>&1
  export DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 EGO_MODELS=$R/models \
         ASD_CACHE=$R/asd_cache EGO_WORK=$R/work EGO_OUT=$R/out EGO_KEEP=$R/labels_out
  waitp "labels.batch --workers"
  st=$(tail -1 $R/batch/STATUS); echo "$st" | grep -qE "ok=63 fail=(0|\[\])" || { log "ego: labels batch not clean: $(echo $st | cut -c1-120), stop"; return 1; }
  ls $R/avsl_cache/*/DONE > /dev/null 2>&1 || { log "ego: avsl_cache has no DONE marks, stop"; return 1; }
  log "ego: EGO_LABELS_DONE $(echo $st | cut -c1-80)"
  L=$R/feat_logs; mkdir -p $L
  ( python -m labels.overlapcheck > $L/overlapcheck.log 2>&1; python -m labels.dircheck --procs 40 > $L/dircheck.log 2>&1 ) &
  dpid=$!
  m=$(feats $R/dfeat_pre $R/wfeat $L "train val test" --sep) || { log "ego: stage 11 $m, stop"; return 1; }
  wait $dpid
  [ -f $R/labels_out/_qa/dircheck.npz ] || { log "ego: dircheck.npz missing, stop"; return 1; }
  log "ego: EGO_STAGE11_DONE $m | dircheck $(grep -i -E "windows|spearman" $L/dircheck.log | tail -2 | tr '\n' ' ' | cut -c1-200)"
  touch $F/ego.ok
}

# usage: m3_chain.sh [branch ...]  (default ec e4d ego); a branch not named is waited for through its flag file
RUN=${*:-ec e4d ego}
log "start (cards 0-$((NS - 1))) run: $RUN"
for b in $RUN; do $b > $F/$b.log 2>&1 & done
for b in ec e4d ego; do case " $RUN " in *" $b "*) ;; *)
  ( while [ ! -f $F/$b.ok ]; do grep -q "m3_chain: $b: .*stop$" $LOG && exit 1; sleep 60; done ) & ;; esac; done
wait
for b in ec e4d ego; do [ -f $F/$b.ok ] || { log "branch $b not ok, no training started"; exit 1; }; done

. $R/zhao_env.sh > /dev/null 2>&1
python $R/code/setup/m3/preflight_m3.py $R $NS > $F/preflight.log 2>&1 || { log "$(tail -1 $F/preflight.log | cut -c1-400)"; exit 1; }
log "PREFLIGHT_OK"
bash $SS/clean_C2.sh 0 30 & bash $SS/clean_C2v.sh 1 C2_np15 15 30 &
wait
for j in C2 C2_np15; do grep -q '"val_smoke"' $R/percep/$j/smoke.json 2>/dev/null || { log "smoke $j failed (see $R/percep/$j/train.log), no training started"; exit 1; }; done
log "SMOKE_OK both"
setsid nohup bash $SS/clean_C2.sh 0 > /dev/null 2>&1 < /dev/null &
setsid nohup bash $SS/clean_C2v.sh 1 C2_np15 15 > /dev/null 2>&1 < /dev/null &
log "TRAIN_STARTED C2 card 0, C2_np15 card 1"
