#!/bin/bash
# 11-28 Ego4D AV (user OK for steps 1+2): prep all 439 clips (24 shards, NPU 4-7, SCRFD only; av_val clips first)
# -> as soon as the 50 av_val clips are prepped: test-only meta, oracle check, test features (DOLPHIN + Whisper, 1 + 1 per card)
# -> after JOINT_DONE: zero-shot on av_val (direction input zeroed: Ego4D audio is mono) for the 4 joint models and,
#    for comparison, the 4 AVA-only models (same zero-direction training input), official AVA script
# -> after all prep: full meta + train/val features (for a later Ego4D training, not started here)
. /home/ma-user/modelarts/user-job-dir/ego_asd/ego4d/env.sh
P=$R/base_pipeline.log; L=$E/logs; D=$E/dfeat; W=$E/wfeat; A=$R/ava; J=$R/joint; mkdir -p $L $E/runs $D $W
export OMP_NUM_THREADS=2
log() { echo "$(date +%m-%d_%H:%M) $*" >> $P; }
PREP=()
for i in $(seq 0 23); do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i % 4)); EGO_DEV=npu:0 python -m avsl.ego4d_prep --shard $i --nshards 24 > $L/prep_$i.log 2>&1 ) &
  PREP+=($!)
done
ntest() { grep -l '"split": "test"' $E/meta/parts/*.json 2>/dev/null | wc -l; }
until [ $(ntest) -ge 50 ]; do
  sleep 60
  pgrep -f 'avsl.ego4d_prep --shard' > /dev/null || { [ $(ntest) -ge 50 ] || { log "EGO4D_FAIL prep test parts $(ntest)/50"; exit 1; }; }
done
python -m avsl.ego4d_prep --meta > $L/meta_test.log 2>&1
python -m avsl.ego4d_eval --oracle --name oracle > $L/oracle.log 2>&1
log "EGO4D_TEST_PREPPED $(grep '^test' $L/meta_test.log | cut -c1-300) oracle $(tail -n 1 $L/oracle.log | cut -c1-120)"
python -m avsl.dolphin_feats --init --init_splits test --out $D > $L/dinit_test.log 2>&1
python -m avsl.whisper_feats --init --init_splits test --out $W > $L/winit_test.log 2>&1
TF=()
for i in 0 1 2 3; do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
    python -m avsl.dolphin_feats --split test --mode pre --shard $i --nshards 4 --device npu:0 --bs 16 --out $D --workers 6 > $L/dfeat_test_$i.log 2>&1 ) &
  TF+=($!)
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
    python -m avsl.whisper_feats --split test --shard $i --nshards 4 --device npu:0 --out $W > $L/wfeat_test_$i.log 2>&1 ) &
  TF+=($!)
done
wait "${TF[@]}"
nd=$(ls $D/test_done_*.txt 2>/dev/null | wc -l); nw=$(ls $W/test_done_*.txt 2>/dev/null | wc -l)
log "EGO4D_TEST_FEATS dolphin $nd/4 whisper $nw/4"
[ $nd = 4 ] && [ $nw = 4 ] || { log "EGO4D_FAIL test features"; exit 1; }

zs() {  # zero-shot of one trained model on av_val: card name ckpt speech(0/1)
  card=$1; name=$2; ck=$3; sp=$4; [ -f "$ck" ] || { log "EGO4D_ZS $name skipped (no ckpt $ck)"; return; }
  mkdir -p $E/runs/$name; SPA=""; [ $sp = 1 ] && SPA="--speech $W"
  echo "{\"loss\": 0, \"epoch\": 0, \"ckpt\": \"$ck\"}" > $E/runs/$name/log.jsonl
  AVSL_ZERO_GCC=1 ASCEND_RT_VISIBLE_DEVICES=$card python -m avsl.analyze --run $E/runs/$name --ck $ck --device npu:0 --workers 8 \
    --model dolphin --feats $D --fdims 0:1536 --aux 2 --face 1 $SPA > $E/runs/$name/analyze.log 2>&1
  python -m avsl.ego4d_eval --run $E/runs/$name --name $name > $E/runs/$name/eval.log 2>&1
  log "EGO4D_ZS $name $(tail -n 1 $E/runs/$name/eval.log | cut -c1-200)"; }
ck() { python3 -c "import json;print(json.load(open('$1'))['ckpt'])" 2>/dev/null; }
(
  until grep -q -E 'JOINT_DONE' $P; do sleep 120; done
  ( zs 4 J_W3_s1 "$(ck $J/W3_s1/test.json)" 1; zs 4 AVA_W3_s1 "$(ck $A/runs/W3_ava_s1/test.json)" 1 ) &
  ( zs 5 J_W3_s2 "$(ck $J/W3_s2/test.json)" 1; zs 5 AVA_W3_s2 "$(ck $A/runs/W3_ava_s2/test.json)" 1 ) &
  ( zs 6 J_G3_s1 "$(ck $J/G3_s1/test.json)" 0; zs 6 AVA_G3_s1 "$(ck $A/runs/G3_ava_s1/test.json)" 0 ) &
  ( zs 7 J_G3_s2 "$(ck $J/G3_s2/test.json)" 0; zs 7 AVA_G3_s2 "$(ck $A/runs/G3_ava_s2/test.json)" 0 ) &
  wait; log "EGO4D_ZS_DONE"
) &
ZS=$!
wait "${PREP[@]}"
np=$(ls $E/meta/parts/*.json | wc -l)
python -m avsl.ego4d_prep --meta > $L/meta_all.log 2>&1
log "EGO4D_PREP_DONE parts $np/439 $(grep -E '^(train|our)' $L/meta_all.log | tr '\n' ' ' | cut -c1-400)"
python -m avsl.dolphin_feats --init --init_splits train,val --out $D > $L/dinit_trval.log 2>&1
python -m avsl.whisper_feats --init --init_splits train,val --out $W > $L/winit_trval.log 2>&1
for i in $(seq 0 7); do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i % 4))
    for s in val train; do
      [ -f $D/${s}_done_$i.txt ] && continue
      python -m avsl.dolphin_feats --split $s --mode pre --shard $i --nshards 8 --device npu:0 --bs 16 --out $D --workers 6 > $L/dfeat_${s}_$i.log 2>&1
    done ) &
done
for i in 0 1 2 3; do
  ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
    for s in val train; do
      [ -f $W/${s}_done_$i.txt ] && continue
      python -m avsl.whisper_feats --split $s --shard $i --nshards 4 --device npu:0 --out $W > $L/wfeat_${s}_$i.log 2>&1
    done ) &
done
wait
log "EGO4D_FEATS_DONE dolphin $(ls $D/*_done_*.txt | wc -l)/20 whisper $(ls $W/*_done_*.txt | wc -l)/12"
