#!/bin/bash
# 12-20 C2L = C2 (one causal model, past 6 s) + per-face lag evidence (stream.py --lage 1); everything else as clean_C2v.sh.
# usage: clean_C2L.sh <card> <name> <seed> [smoke_steps]    e.g. clean_C2L.sh 0 C2L 1234
# lines "<name> start / end rc=" in $R/percep/clean_chain.log (same format as clean_C2.sh, so m3_after_train.sh picks them up)
CARD=$1; NAME=$2; SEED=$3; SMOKE=${4:-0}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code
export AVSL_LAGS=66 AVSL_NP=30 EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
J=$R/percep/$NAME; [ "$SMOKE" != 0 ] && J=$R/percep/${NAME}_smoke; mkdir -p $J; P=$R/percep/clean_chain.log
echo "$(date +%m-%d_%H:%M) $NAME start card $CARD lage=1 seed=$SEED smoke=$SMOKE" >> $P
ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.stream --mode train --out $J --srcs egocom,easycom9,ego4d --speech 1 --lage 1 \
  --lam_cand 1 --lam_dir 0 --lam_spk 1 --bs 8 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed $SEED --workers 24 \
  --smoke $SMOKE --device npu:0 > $J/train.log 2>&1; rc=$?
echo "$(date +%m-%d_%H:%M) $NAME end rc=$rc smoke=$SMOKE $(grep -o "\"ckpt\": \"[^\"]*\"" $J/test.json 2>/dev/null)" >> $P
