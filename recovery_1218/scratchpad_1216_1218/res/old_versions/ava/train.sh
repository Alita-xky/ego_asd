#!/bin/bash
# AVA-only training (train 108 movies, epoch choice on our 12 held-out train movies), test = AVA val (33 movies, official
# mAP). Same recipe as EgoCom G3 / W3 except: direction input zeroed (film audio, AVSL_ZERO_GCC=1), no direction labels,
# K = 8 faces. Runs: G3_ava s1/s2 and W3_ava (+ Whisper) s1/s2, one per card on NPU 4-7 (each sees only its card).
. /home/ma-user/modelarts/user-job-dir/ego_asd/ava/env.sh
export AVSL_ZERO_GCC=1
P=$R/base_pipeline.log; L=$A/logs; RUNS=$A/runs; mkdir -p $RUNS
until grep -q AVA_FEATS_DONE $P; do sleep 60; done
grep AVA_FEATS_DONE $P | tail -1 | grep -q 'dolphin 24/24 whisper 12/12' || { echo "$(date +%m-%d_%H:%M) AVA_TRAIN_FAIL features incomplete" >> $P; exit 1; }
C="--workers 12 --model dolphin --feats $A/dfeat --fdims 0:1536 --face 1 --lam 0.1 --aux 2"
SP="--speech $A/wfeat"
# smoke: both configs, 30 steps + a short eval
for cfg in G W; do sp=""; [ $cfg = W ] && sp="$SP"
  ASCEND_RT_VISIBLE_DEVICES=4 python -m avsl.train_zhao --device npu:0 $C $sp --smoke 30 --out $RUNS/smoke_$cfg > $L/smoke_$cfg.log 2>&1 \
    || { echo "$(date +%m-%d_%H:%M) AVA_TRAIN_FAIL smoke $cfg" >> $P; exit 1; }
done
g() { card=$1; name=$2; seed=$3; sp=$4; mkdir -p $RUNS/$name
  export ASCEND_RT_VISIBLE_DEVICES=$card
  python -m avsl.train_zhao --device npu:0 $C --seed $seed $sp --out $RUNS/$name > $RUNS/$name/train.log 2>&1
  ck=$(python3 -c "import json;print(json.load(open(\"$RUNS/$name/test.json\"))[\"ckpt\"])")
  python -m avsl.analyze --run $RUNS/$name --ck $ck --device npu:0 --workers 12 --model dolphin --feats $A/dfeat --fdims 0:1536 --aux 2 --face 1 $sp > $RUNS/$name/analyze.log 2>&1
  python -m avsl.ava_eval --run $RUNS/$name --name $name > $RUNS/$name/ava_eval.log 2>&1
  echo "$(date +%m-%d_%H:%M) AVA $name $(tail -1 $RUNS/$name/ava_eval.log)" >> $P; }
g 4 G3_ava_s1 1234 "" & g 5 G3_ava_s2 2345 "" & g 6 W3_ava_s1 1234 "$SP" & g 7 W3_ava_s2 2345 "$SP" &
wait
echo "$(date +%m-%d_%H:%M) AVA_TRAIN_DONE" >> $P
