#!/bin/bash
# 2026-12-19 21:00 m3: data the C2 eval chain needs (REBUILD_COMMANDS stages 14, 12, 13, 15, 10), on cards 2-7 and CPU
# while C2 / C2_np15 train on cards 0 / 1. Stage 17 (EgoCom test GT, yaw) is separate (needs a model export).
# Log lines: $R/pipeline.log (evalprep: ...). Flags: $R/chain/ep_<step>.ok
R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log; F=$R/chain; mkdir -p $F
CARDS=(2 3 4 5 6 7); NC=${#CARDS[@]}
log() { echo "$(date +%m-%d_%H:%M) evalprep: $*" >> $LOG; }
base() { . $R/zhao_env.sh > /dev/null 2>&1; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin OMP_NUM_THREADS=2; }

idx() {   # stage 14: identity index (data only, CPU)
  base; I=$R/s1x/J4E9_W3_s1/idx; mkdir -p $I; L=$R/feat_logs; mkdir -p $L
  python -m avsl.ident_gt --srcs egocom,easycom9,ego4d --splits test --idx $I > $L/ident_gt_test.log 2>&1 && \
  python -m avsl.ident_gt --srcs egocom,easycom9,ego4d --splits train,val --idx $I > $L/ident_gt_trval.log 2>&1 || { log "stage 14 ident_gt failed, stop"; return 1; }
  log "EP14_DONE $(ls $I/*_ident.json | wc -l) ident json; $(python3 -c "
import json,glob
for f in sorted(glob.glob('$I/*_ident.json')):
    d=json.load(open(f)); print(f.split('/')[-1][:-11], d.get('views'), d.get('windows'), end='; ')" 2>/dev/null)"
  touch $F/ep_idx.ok
}

spk() {   # stage 12: WavLM speaker features for the three sources, 6 shards each on cards 2-7
  base
  run() { local out=$1 splits=$2; mkdir -p $out
    python -m avsl.spk_feats --init --init_splits $splits --out $out > $out/init.log 2>&1 || return 1
    for s in ${splits//,/ }; do
      for i in $(seq 0 $((NC - 1))); do ( ASCEND_RT_VISIBLE_DEVICES=${CARDS[$i]} python -m avsl.spk_feats --split $s --shard $i --nshards $NC --device npu:0 --out $out > $out/${s}_$i.log 2>&1 ) & done; wait
    done; [ "$(ls $out/*_done_*.txt 2>/dev/null | wc -l)" = $((3 * NC)) ]; }
  ( run $R/sfeat train,val,test ) & p1=$!
  ( E=$R/ec; export EGO_ROOT=$E/root EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out AVSL_K=5 AVSL_CACHE=$E/avsl_cache EGO_META=$E/meta9
    run $E/sfeat9 train,val,test ) & p2=$!
  ( . $R/ego4d/env.sh > /dev/null 2>&1; run $R/ego4d/sfeat train,val,test ) & p3=$!
  ok=1; for p in $p1 $p2 $p3; do wait $p || ok=0; done
  [ $ok = 1 ] || { log "stage 12 sfeat failed ($(ls $R/sfeat/*_done_* $R/ec/sfeat9/*_done_* $R/ego4d/sfeat/*_done_* 2>/dev/null | wc -l) done marks), stop"; return 1; }
  log "EP12_DONE sfeat egocom/easycom9/ego4d"; touch $F/ep_spk.ok
}

arc() {   # stage 13: ArcFace arc.npz per view, CPU as originally (egocom from faces npz, easycom9 + ego4d re-detect)
  base; export EGO_DEV=cpu EGO_OUT=$R/ec/labels_out; L=$R/feat_logs/arc; mkdir -p $L
  python -m avsl.arc_feats --src egocom > $L/egocom.log 2>&1 || { log "stage 13 arc egocom failed, stop"; return 1; }
  for i in $(seq 0 5); do python -m avsl.arc_feats --src easycom9 --shard $i --nshards 6 > $L/ec_$i.log 2>&1 & done
  for i in $(seq 0 23); do python -m avsl.arc_feats --src ego4d --shard $i --nshards 24 > $L/e4d_$i.log 2>&1 & done; wait
  n1=$(ls $R/avsl_cache/*/P*/arc.npz 2>/dev/null | wc -l); n2=$(ls $R/ec/avsl_cache/*/P*/arc.npz 2>/dev/null | wc -l); n3=$(ls $R/ego4d/avsl_cache/*/P*/arc.npz 2>/dev/null | wc -l)
  log "EP13_DONE arc egocom $n1 (want 175) easycom $n2 (want 24) ego4d $n3 (want 439)"
  [ $n1 = 175 ] && [ $n3 = 439 ] && touch $F/ep_arc.ok
}

det() {   # stage 10: Ego4D test with our own detected faces (CPU), then its features on cards 2-7
  . $R/ego4d/env.sh > /dev/null 2>&1; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
  L=$E/logs/det; mkdir -p $L
  for i in $(seq 0 24); do EGO_DEV=cpu OMP_NUM_THREADS=2 python -m avsl.ego4d_det --shard $i --nshards 25 > $L/det_$i.log 2>&1 & done; wait
  n=$(grep -h DET_DONE $L/det_*.log | wc -l); [ "$n" = 25 ] || { log "stage 10 ego4d_det $n/25 shards, stop"; return 1; }
  python -m avsl.ego4d_det --meta > $L/meta.log 2>&1 || { log "stage 10 det meta failed, stop"; return 1; }
  export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det AVSL_K=8
  python -m avsl.dolphin_feats --init --init_splits test --out $E/dfeat_det --mode pre > $L/dinit.log 2>&1
  python -m avsl.whisper_feats --init --init_splits test --out $E/wfeat_det > $L/winit.log 2>&1
  python -m avsl.spk_feats --init --init_splits test --out $E/sfeat_det > $L/sinit.log 2>&1
  for i in 0 1; do
    ( ASCEND_RT_VISIBLE_DEVICES=${CARDS[$i]} python -m avsl.dolphin_feats --split test --shard $i --nshards 2 --device npu:0 --out $E/dfeat_det --mode pre ) > $L/dfeat_$i.log 2>&1 &
    ( ASCEND_RT_VISIBLE_DEVICES=${CARDS[$((i + 2))]} python -m avsl.whisper_feats --split test --shard $i --nshards 2 --device npu:0 --out $E/wfeat_det ) > $L/wfeat_$i.log 2>&1 &
    ( ASCEND_RT_VISIBLE_DEVICES=${CARDS[$((i + 4))]} python -m avsl.spk_feats --split test --shard $i --nshards 2 --device npu:0 --out $E/sfeat_det ) > $L/sfeat_$i.log 2>&1 &
  done; wait
  m="$(ls $E/dfeat_det/*_done_* $E/wfeat_det/*_done_* $E/sfeat_det/*_done_* 2>/dev/null | wc -l)"
  log "EP10_DONE ego4d_det shards $n, det feature done marks $m (want 6)"; [ "$m" = 6 ] && touch $F/ep_det.ok
}

proj() {  # stage 15: speaker projection (needs 14 + 12)
  while [ ! -f $F/ep_idx.ok ] || [ ! -f $F/ep_spk.ok ]; do grep -qE "evalprep: stage 1[24] .*stop$" $LOG && return 1; sleep 60; done
  base; mkdir -p $R/ident
  ASCEND_RT_VISIBLE_DEVICES=${CARDS[0]} python -m avsl.ident_train --out $R/ident/proj1 --device npu:0 > $R/feat_logs/proj1.log 2>&1 || { log "stage 15 ident_train failed, stop"; return 1; }
  log "EP15_DONE proj1 $(grep -iE "early|best|val" $R/feat_logs/proj1.log | tail -2 | tr '\n' ' ' | cut -c1-250)"; touch $F/ep_proj.ok
}

log "start: cards ${CARDS[*]} + CPU"
idx > $F/ep_idx.log 2>&1 & spk > $F/ep_spk.log 2>&1 & arc > $F/ep_arc.log 2>&1 & det > $F/ep_det.log 2>&1 & proj > $F/ep_proj.log 2>&1 &
wait
log "end: $(ls $F/ep_*.ok 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
