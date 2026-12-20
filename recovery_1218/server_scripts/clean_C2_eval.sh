#!/bin/bash
# 12-18 one causal model C2: export (val,test) -> face linking -> memory table -> EasyCom / EgoCom HOTA + DER, Ego4D mAP + DER
# (annotated and detected faces). No temporal stage. usage: clean_C2_eval.sh <card> [name=C2] [NP past windows=30]
# 12-20: name/NP args added for the 3 s variant (clean_C2_eval.sh <card> C2_np15 15); defaults = the original C2 run
CARD=$1; N=${2:-C2}; NPW=${3:-30}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66 AVSL_NP=$NPW
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
P=$R/percep/clean_chain.log; J=$R/percep/$N; S1=$R/s1x/${N}_s1; OLD=$R/s1x/J4E9_W3_s1/idx; ALL=egocom,easycom9,ego4d; E=$R/ego4d; O=$R/ident/$N
G=$R/ec/trackgt; TE=$R/ec/trackeval; mkdir -p $O $S1/idx $TE
say() { echo "$(date +%m-%d_%H:%M) $N $*" >> $P; }
dev() { ASCEND_RT_VISIBLE_DEVICES=$CARD "$@"; }
ck=$(python3 -c "import json;print(json.load(open('$J/test.json'))['ckpt'])") || { say "FAIL no test.json (training not finished?)"; exit 1; }
say "eval start card $CARD ck $ck"
cp $OLD/*_vi.npy $OLD/*_k.npy $OLD/*_tid.npy $OLD/*_ident.npz $OLD/*_ident.json $OLD/*_conv.npy $OLD/*_gproto.npz $OLD/ego4d_voice_*.json $S1/idx/ 2>/dev/null
[ -f $S1/ego4d_test_done.txt ] || dev python -m avsl.stream --mode export --ck $ck --srcs $ALL --splits val,test --out $S1 --bs 8 --workers 16 --device npu:0 > $J/export.log 2>&1 || { say FAIL export; exit 1; }
say "export done"
python -m avsl.ident_link --srcs egocom,ego4d --splits val,test --idx $S1/idx --t_link 0.25 > $O/link.log 2>&1
python -m avsl.ident_link --srcs easycom9 --splits test --idx $S1/idx --t_link 0.25 >> $O/link.log 2>&1
( . $E/env.sh; mkdir -p $E/runs/EA_$N; cp $S1/test_ego4d/per_sample_test.npz $E/runs/EA_$N/; python -m avsl.ego4d_eval --run $E/runs/EA_$N --name EA_$N > $E/runs/EA_$N/eval.log 2>&1 )
say "ego4d_mAP $(tr -d '\n' < $E/eval/EA_$N/result.json | cut -c1-160)"
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
for src in easycom9 egocom; do
  if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
  python3 -m avsl.memory --srcs $src --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL 2>&1 | grep "^MEMORY $src {" | sed "s/^/$N /" >> $P
  python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/${N}_$src 2>&1 | grep TRACKEVAL | sed "s/^/$N /" >> $P
done
unset AVSL_CACHE EGO_ROOT EGO_META
python3 -m avsl.memory --srcs ego4d --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --out $O --name FULL 2>&1 | grep "^MEMORY ego4d {" | sed "s/^/$N /" >> $P
say "ego4d_ann $(python3 -m avsl.ego4d_der --pred $O/FULL_ego4d_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $S1/idx > $O/gt_det.log 2>&1
[ -f $S1/ego4d_det_test_done.txt ] || dev python -m avsl.stream --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --bs 8 --workers 16 --device npu:0 > $O/export_det.log 2>&1 || { say FAIL export_det; exit 1; }
python -m avsl.ident_link --srcs ego4d_det --splits test --idx $S1/idx --t_link 0.25 > $O/link_det.log 2>&1
python3 -m avsl.memory --srcs ego4d_det --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --out $O --name FULL 2>&1 | grep "^MEMORY ego4d_det {" | sed "s/^/$N /" >> $P
say "ego4d_det $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_ego4d_det_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
say EVAL_DONE
