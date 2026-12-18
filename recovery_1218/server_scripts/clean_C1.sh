#!/bin/bash
# 12-17 clean version, single seed, TRAIN ONLY (no export / eval yet). usage: clean_C1.sh <card> [smoke]
CARD=$1; SMOKE=$2
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
J=$R/percep/C1${SMOKE:+_smoke}; mkdir -p $J; P=$R/percep/clean_chain.log
echo "$(date +%m-%d_%H:%M) C1 start card $CARD smoke=${SMOKE:-0}" >> $P
ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.perception --mode train --out $J --srcs egocom,easycom9,ego4d \
  --speech 1 --cfg 0 --chdrop 0 --lam_cand 1 --lam_dir 0 --dir_mode none --lage 0 --spk_head 1 --lam_spk 1 \
  --bs 64 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed 1234 --workers 16 --device npu:0 \
  ${SMOKE:+--smoke $SMOKE} > $J/train.log 2>&1
rc=$?; echo "$(date +%m-%d_%H:%M) C1 end rc=$rc smoke=${SMOKE:-0} $(grep -o '"ckpt": "[^"]*"' $J/test.json 2>/dev/null)" >> $P
