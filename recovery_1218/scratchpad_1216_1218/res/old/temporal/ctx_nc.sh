#!/bin/bash
# 12-02: context half-width test for the rescoring stage on the main model's exports: +-6 s (NC=30, card 4) and +-10 s (NC=50, card 5).
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh; cd $R/code
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin
P=$R/base_pipeline.log; S1=$R/s1x/P1_s1; ALL=egocom,easycom9,ego4d
for NC in 30 50; do
  if [ $NC = 30 ]; then card=4; else card=5; fi
  CTX=$R/temporal/P1_ctx_nc$NC; mkdir -p $CTX
  nohup setsid bash -c "export AVSL_NC=$NC; ASCEND_RT_VISIBLE_DEVICES=$card python -m avsl.temporal --s1 $S1 --srcs $ALL --test_srcs $ALL --targets both --spk 0 --ident 0 --gident 0 --fl_drop 0.5 --fl_drop_ctx 0.5 --max_train 600000 --out $CTX --device npu:0 --workers 8 > $CTX/train.log 2>&1 && echo \"\$(date +%m-%d_%H:%M) CTX P1 NC$NC \$(grep ^TEST $CTX/train.log | cut -c1-300 | tr '\n' ';')\" >> $P || echo \"\$(date +%m-%d_%H:%M) CTX_FAIL NC$NC\" >> $P" > /dev/null 2>&1 < /dev/null &
done
echo "$(date +%m-%d_%H:%M) LAUNCH CTX NC30 card4 NC50 card5 (temporal AVSL_NC, P1_s1 exports)" >> $P
