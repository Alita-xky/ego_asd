#!/bin/bash
# 12-18 one causal model (avsl.stream): train only. usage: clean_C2.sh <card> [smoke_steps]
CARD=$1; SMOKE=${2:-0}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
J=$R/percep/C2; mkdir -p $J; P=$R/percep/clean_chain.log
echo "$(date +%m-%d_%H:%M) C2 start card $CARD smoke=$SMOKE" >> $P
ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.stream --mode train --out $J --srcs egocom,easycom9,ego4d --speech 1 \
  --lam_cand 1 --lam_dir 0 --lam_spk 1 --bs 8 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed 1234 --workers 24 \
  --smoke $SMOKE --device npu:0 > $J/train.log 2>&1; rc=$?
echo "$(date +%m-%d_%H:%M) C2 end rc=$rc smoke=$SMOKE $(grep -o "\"ckpt\": \"[^\"]*\"" $J/test.json 2>/dev/null)" >> $P
