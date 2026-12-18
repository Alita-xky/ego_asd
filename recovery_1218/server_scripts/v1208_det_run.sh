#!/bin/bash
# 12-08: Ego4D av_val with faces from OUR detector + tracker (source ego4d_det) for the FINAL method (P7 + S2 + arcvoice + voice memory),
# its w/o ablations and the ASD baselines -> official-style DER (reference = official annotation, independent of faces).
# mAP stays on the annotated boxes (official ASD protocol). NPU 6 only. Lines DET8_* in $O/log.txt.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code
export AVSL_LAGS=66 EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
E=$R/ego4d; O=$R/ident/v1208_det; L=$O/logs; mkdir -p $L; S1=$R/s1x/P7_s1; CTX=$R/temporal/P7_ctx; I=$S1/idx; LOG=$O/log.txt
say() { echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
[ -d $CTX.bak_1208 ] || cp -a $CTX $CTX.bak_1208
cp -a $I $O/idx_backup_1208 2>/dev/null
# --- baseline crops on CPU in the background (det cache) ---
( . $E/env.sh; export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det ASD_CACHE=$E/asd_cache_det AVSL_K=8
  python -m avsl.asd_crops --procs 40 --splits test --style demo > $L/crops_demo.log 2>&1
  python -m avsl.asd_crops --procs 40 --splits test --style box > $L/crops_box.log 2>&1; echo done > $L/CROPS_DONE ) &
# --- ours ---
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $I > $L/gt.log 2>&1 || { say DET8_FAIL gt; exit 1; }
ck=$(python3 -c "import json;print(json.load(open('$R/percep/P7/test.json'))['ckpt'])")
ASCEND_RT_VISIBLE_DEVICES=6 python -m avsl.perception --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --device npu:0 --workers 8 > $L/export.log 2>&1 || { say DET8_FAIL export; exit 1; }
ASCEND_RT_VISIBLE_DEVICES=6 python -m avsl.temporal --s1 $S1 --out $CTX --test_only 1 --all_faces 1 --test_srcs ego4d_det --device npu:0 --workers 8 > $L/ctx.log 2>&1 || { say DET8_FAIL ctx; exit 1; }
python -m avsl.ident_link --srcs ego4d_det --splits test --idx $I --t_link 0.25 > $L/link.log 2>&1
say "DET8 ctx $(grep '^TEST' $L/ctx.log | cut -c1-200) LINK $(grep ^LINK $L/link.log | cut -c1-160)"
OURS="--srcs ego4d_det --split test --s1 $S1 --idx $I --s2 $CTX --win $CTX --proj $R/ident/proj1/proj.pt --link arcvoice --t_vlink 0.4 --t_sim -1.0 --t_f 0.5 --t_off 0.5 --mem voice --off_from cand --save_pred 1 --out $O"
run() { name=$1; shift; eval python3 -m avsl.ident "$@" --name $name 2>&1 | grep -E "^IDENT|Error" | tail -1 | sed "s/^/DET8 /" >> $LOG
        echo "DET8 $name $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/${name}_ego4d_det_pred.json --idx $I --split test 2>&1 | grep EGO4D_DER | tail -1)" >> $LOG; }
run FULL $OURS
run noS2 $OURS --s2 "''" --win "''"
run noLink $OURS --link track
run noVoice $OURS --mem recency
say DET8_OURS_DONE
# --- baselines on the same detected faces ---
while [ ! -f $L/CROPS_DONE ]; do sleep 60; done
say "DET8 crops $(tail -n 1 $L/crops_demo.log | cut -c1-120) / $(tail -n 1 $L/crops_box.log | cut -c1-120)"
LW=$R/models/Light-ASD-main/weight; TW=$R/models/weights
( . $E/env.sh; export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det ASD_CACHE=$E/asd_cache_det AVSL_K=8 ASCEND_RT_VISIBLE_DEVICES=6 EGO_DEV=npu:0
  python -m avsl.asd_infer --name lightasd_ava --weights $LW/pretrain_AVA_CVPR.model --device npu:0 > $L/inf_lightasd_ava.log 2>&1
  python -m avsl.asd_infer --arch talknet --name talknet_ava --weights $TW/talknet_ava.model --device npu:0 > $L/inf_talknet_ava.log 2>&1
  python -m avsl.asd_infer --name lightasd_ft_joint --arch lightasd --weights $R/avsl_runs/lightasd_ft_joint/best.model --device npu:0 > $L/inf_lightasd_ft.log 2>&1
  python -m avsl.asd_infer --name talknet_ft_joint --arch talknet --weights $R/avsl_runs/talknet_ft_joint/best.model --device npu:0 > $L/inf_talknet_ft.log 2>&1
  python -m avsl.loconet_infer --weights $R/models/weights/loconet_ava.model --device npu:0 --split test > $L/inf_loconet.log 2>&1 )
BASE="--srcs ego4d_det --split test --idx $I --s2 '' --win '' --link arc --mem none --off_from cand --t_f 0.5 --save_pred 1 --out $O"
for b in talknet_ava lightasd_ava loconet_ava talknet_ft_joint lightasd_ft_joint; do
  python3 -m avsl.asd_to_s1 --src ego4d_det --split test --score $b --ref $S1 --out $R/s1x/ASDdet_$b --asd_cache $E/asd_cache_det 2>&1 | grep -c MISSING | sed "s/^/DET8 ASD_TO_S1 $b missing views: /" >> $LOG
  run ASD_$b $BASE --s1 $R/s1x/ASDdet_$b
done
W=$R/s1x/ASDdet_talknet_ft_joint_W; mkdir -p $W
for n in fl f a s dr fvalid flabel box; do ln -sf $R/s1x/ASDdet_talknet_ft_joint/ego4d_det_test_$n.npy $W/ego4d_det_test_$n.npy; done
ln -sf $S1/ego4d_det_test_st.npy $W/ego4d_det_test_st.npy; ln -sfn $I $W/idx
run ASD_talknet_ft_joint_W $BASE --s1 $W
say DET8_DONE
