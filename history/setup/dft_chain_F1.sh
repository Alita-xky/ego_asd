#!/bin/bash
# 12-03 DOLPHIN fine-tune chain (user: 唇读模型的微调 做一下). Waits for avsl.dolphin_ft run F1 -> re-extracts the DOLPHIN
# features of all three sources with the fine-tuned weights (egocom -> dfeat_ft, easycom9 -> ec/dfeat9_ft, ego4d ->
# ego4d/dfeat_ft; the old dirs stay; 2 shards per split on cards 4 + 5) -> perception P5 = P1 args on the new features
# (AVSL_FEATS_* env, card 4) -> after_P5.sh (same chain as P4). Lines DFT_FT_DONE / DFT_FEATS / LAUNCH P5 / DFT_FAIL in base_pipeline.log.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; P=$R/base_pipeline.log; FT=$R/dft/F1; W=$FT/best_dm.pt
while ! grep -q "^FT_DONE" $FT/train.log 2>/dev/null; do
  grep -qE "Traceback|Killed" $FT/train.log 2>/dev/null && { echo "$(date +%m-%d_%H:%M) DFT_FAIL fine-tune crashed" >> $P; exit 1; }
  sleep 300
done
[ -f $W ] || { echo "$(date +%m-%d_%H:%M) DFT_FAIL no best_dm.pt" >> $P; exit 1; }
echo "$(date +%m-%d_%H:%M) DFT_FT_DONE $(grep ^FT_DONE $FT/train.log) $(tr -d '\n' < $FT/best.json | cut -c1-250)" >> $P
. $R/zhao_env.sh; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out OMP_NUM_THREADS=2
L=$R/dft/feat_logs; mkdir -p $L

extract() {   # $1 = out dir; source env (AVSL_CACHE, EGO_META, AVSL_K) already exported; 2 shards per split, cards 4 and 5
  local D=$1 n=$(basename $1); mkdir -p $D
  python -m avsl.dolphin_feats --init --init_splits train,val,test --out $D > $L/${n}_init.log 2>&1 || return 1
  for s in test val train; do
    for i in 0 1; do
      ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
        python -m avsl.dolphin_feats --split $s --mode pre --weights $W --shard $i --nshards 2 --device npu:0 --bs 16 --workers 6 --out $D > $L/${n}_${s}_$i.log 2>&1 ) &
    done
    wait
    [ -f $D/${s}_done_0.txt ] && [ -f $D/${s}_done_1.txt ] || return 1
  done
}
( extract $R/dfeat_ft ) || { echo "$(date +%m-%d_%H:%M) DFT_FAIL egocom feats" >> $P; exit 1; }
( export AVSL_CACHE=$R/ec/avsl_cache EGO_META=$R/ec/meta9 EGO_ROOT=$R/ec/root AVSL_K=5; extract $R/ec/dfeat9_ft ) || { echo "$(date +%m-%d_%H:%M) DFT_FAIL easycom9 feats" >> $P; exit 1; }
( . $R/ego4d/env.sh; export OMP_NUM_THREADS=2; extract $R/ego4d/dfeat_ft ) || { echo "$(date +%m-%d_%H:%M) DFT_FAIL ego4d feats" >> $P; exit 1; }
echo "$(date +%m-%d_%H:%M) DFT_FEATS done $(cat $R/dfeat_ft/*_done_*.txt $R/ec/dfeat9_ft/*_done_*.txt $R/ego4d/dfeat_ft/*_done_*.txt | awk '{f+=$4; s+=$6} END {print f" faces "s" card-seconds"}')" >> $P

# perception P5 = P1 args on the fine-tuned features
export AVSL_FEATS_EGOCOM=$R/dfeat_ft AVSL_FEATS_EASYCOM9=$R/ec/dfeat9_ft AVSL_FEATS_EGO4D=$R/ego4d/dfeat_ft
sed -e 's/P4/P5/g' -e 's/P1 args + Ego4D loss weight 2/P1 args + fine-tuned DOLPHIN features (dft F1)/' $R/percep/after_P4.sh > $R/percep/after_P5.sh
sed -i "5a export AVSL_FEATS_EGOCOM=$R/dfeat_ft AVSL_FEATS_EASYCOM9=$R/ec/dfeat9_ft AVSL_FEATS_EGO4D=$R/ego4d/dfeat_ft   # 12-03 fine-tuned features" $R/percep/after_P5.sh
mkdir -p $R/percep/P5; cd $R/code
ASCEND_RT_VISIBLE_DEVICES=4 nohup setsid python -m avsl.perception --out $R/percep/P5 --srcs egocom,easycom9,ego4d --speech 1 --cfg 0 --chdrop 0 --lam_cand 1.0 --lam_dir 0.1 --dir_mode bins \
  --bs 64 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed 1234 --workers 16 --test_degraded 1 --device npu:0 > $R/percep/P5/train.log 2>&1 < /dev/null &
echo "$(date +%m-%d_%H:%M) LAUNCH P5 card4: P1 args on fine-tuned DOLPHIN features ($W); chain after_P5.sh" >> $P
nohup setsid bash $R/percep/after_P5.sh > $R/percep/after_P5.log 2>&1 < /dev/null &
