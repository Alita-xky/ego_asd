#!/bin/bash
# 12-18 avsl.stream variants: train only. usage: clean_C2v.sh <card> <name> <NP past windows> [smoke_steps]   (C2 = NP 30 = 6 s; NP 15 = 3 s)
CARD=$1; NAME=$2; NPW=$3; SMOKE=${4:-0}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66 AVSL_NP=$NPW
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
J=$R/percep/$NAME; mkdir -p $J; P=$R/percep/clean_chain.log
echo "$(date +%m-%d_%H:%M) $NAME start card $CARD NP=$NPW smoke=$SMOKE" >> $P
ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.stream --mode train --out $J --srcs egocom,easycom9,ego4d --speech 1 \
  --lam_cand 1 --lam_dir 0 --lam_spk 1 --bs 8 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed 1234 --workers 24 \
  --smoke $SMOKE --device npu:0 > $J/train.log 2>&1; rc=$?
echo "$(date +%m-%d_%H:%M) $NAME end rc=$rc NP=$NPW $(grep -o "\"ckpt\": \"[^\"]*\"" $J/test.json 2>/dev/null)" >> $P
