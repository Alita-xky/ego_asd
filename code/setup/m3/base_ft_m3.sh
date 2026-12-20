#!/bin/bash
# 12-21 baseline rebuild on m3, step 2: re-fine-tune Light-ASD and TalkNet on our three train splits (checkpoints were lost
# with the old box), then score every test face. Same recipe as the 12-01 ft_joint.sh (TalkSet init, Light-ASD lr 1e-4,
# TalkNet lr 1e-5, selection on EgoCom + Ego4D val AP) EXCEPT the budget: max 50 epochs, patience 10 = the same budget as
# our model (12-01 used 15 / 3: Light-ASD hit the 15-epoch cap still improving).
# usage: bash base_ft_m3.sh <card>   (waits for base_crops; log lines "base_ft ..." in $R/pipeline.log)
CARD=${1:-0}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; P=$R/pipeline.log; A=$R/base/runs; L=$R/base/logs; E=$R/ego4d
mkdir -p $A $L
say() { echo "$(date +%m-%d_%H:%M) base_ft: $*" >> $P; }
sleep 60; while pgrep -f "avsl.asd_crops" > /dev/null; do sleep 120; done; sleep 60   # (+60 s: the rc line is written just after the process ends)
for s in egocom easycom9 ego4d ego4d_det; do       # the first Ego4D crop runs failed (rc=1 lines): the LAST line of each source must be rc=0
  grep "base_crops: $s rc=" $P | tail -1 | grep -q "rc=0" || { say "FAIL crops $s"; exit 1; }
done
say "crops ok, training on card $CARD"
LA=$R/models/Light-ASD-main/weight/finetuning_TalkSet.model; TA=$R/models/weights/talknet_talkset.model
train() {  # name arch init lr
  ( . $R/zhao_env.sh >/dev/null 2>&1; export EGO_MODELS=$R/models; mkdir -p $A/$1
    ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.asd_finetune --out $A/$1 --device npu:0 --arch $2 --init $3 --lr $4 \
      --sources egocom,easycom9,ego4d --val_sources egocom,ego4d --epochs 50 --patience 10 --workers 24 > $A/$1/train.log 2>&1 )
}
infer() {  # name arch
  w=$A/$1/best.model
  ( . $R/zhao_env.sh >/dev/null 2>&1; export EGO_MODELS=$R/models
    ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.asd_infer --name $1 --arch $2 --weights $w --device npu:0 --split test > $L/infer_$1_egocom.log 2>&1 )
  ( . $R/zhao_env.sh >/dev/null 2>&1; export EGO_MODELS=$R/models AVSL_CACHE=$R/ec/avsl_cache EGO_META=$R/ec/meta9 EGO_ROOT=$R/ec/root ASD_CACHE=$R/ec/asd_cache EASYCOM=$R/easycom/data
    ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.asd_infer --name $1 --arch $2 --weights $w --device npu:0 --split test > $L/infer_$1_easycom9.log 2>&1 )
  ( . $E/env.sh >/dev/null 2>&1; export ASD_CACHE=$E/asd_cache
    ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.asd_infer --name $1 --arch $2 --weights $w --device npu:0 --split test > $L/infer_$1_ego4d.log 2>&1
    python -m avsl.ego4d_eval --asd $1 --name $1 > $L/eval_$1.log 2>&1; say "$1 ego4d official $(tr -d '\n' < $E/eval/$1/result.json 2>/dev/null | cut -c1-200)" )
  ( . $E/env.sh >/dev/null 2>&1; export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det ASD_CACHE=$E/asd_cache_det AVSL_K=8
    ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.asd_infer --name $1 --arch $2 --weights $w --device npu:0 --split test > $L/infer_$1_ego4d_det.log 2>&1 )
  ( . $R/zhao_env.sh >/dev/null 2>&1; EGO_OUT=$R/labels_out python -m avsl.asd_table --srcs egocom,easycom9,ego4d --names $1 --out $A/asd_table_$1.json > $L/asd_table_$1.log 2>&1
    say "$1 $(grep ^ASD $L/asd_table_$1.log | tr '\n' ';' | cut -c1-300)" )
}
one() {  # name arch init lr
  train $1 $2 $3 $4 && [ -f $A/$1/best.model ] || { say "FAIL train $1 $(grep -v Warn $A/$1/train.log | tail -1 | cut -c1-150)"; return 1; }
  say "$1 trained $(cat $A/$1/best.json)"; infer $1 $2; say "$1 infer done"
}
one lightasd_ft_m3 lightasd $LA 1e-4 &
one talknet_ft_m3 talknet $TA 1e-5 &
wait; say end
