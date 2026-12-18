#!/bin/bash
# 12-08: extra seed of the FINAL method (P7 perception + S2 context), everything else identical (one variable = seed).
# usage: seed_chain.sh <seed> <card>. Train -> export -> Ego4D mAP -> S2 train -> link -> FULL on EasyCom/EgoCom (HOTA, DER) and
# Ego4D (annotated: mAP + DER; detected faces: DER). Lines SEED<s>_* in $R/percep/seeds_1208.log.
s=$1; CARD=$2
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
P=$R/percep/seeds_1208.log; RUN=P7s$s; J=$R/percep/$RUN; S1=$R/s1x/${RUN}_s1; CTX=$R/temporal/${RUN}_ctx; OLD=$R/s1x/J4E9_W3_s1/idx; ALL=egocom,easycom9,ego4d
E=$R/ego4d; O=$R/ident/seeds_1208/$RUN; mkdir -p $J $O $CTX
say() { echo "$(date +%m-%d_%H:%M) SEED$s $*" >> $P; }
dev() { ASCEND_RT_VISIBLE_DEVICES=$CARD "$@"; }
say start card $CARD
if [ ! -f $J/test.json ]; then
  dev python -m avsl.perception --mode train --out $J --srcs $ALL --speech 1 --cfg 0 --chdrop 0 --lam_cand 1 --lam_dir 1 --dir_mode grid \
     --bs 64 --lr 5e-5 --wd 1e-5 --epochs 50 --patience 10 --min_delta 0.001 --seed $s --workers 16 --device npu:0 > $J/train.log 2>&1 || { say FAIL train; exit 1; }
fi
ck=$(python3 -c "import json;print(json.load(open('$J/test.json'))['ckpt'])"); say "trained $ck"
mkdir -p $S1/idx; cp $OLD/*_vi.npy $OLD/*_k.npy $OLD/*_tid.npy $OLD/*_ident.npz $OLD/*_ident.json $OLD/*_conv.npy $OLD/*_gproto.npz $OLD/ego4d_voice_*.json $S1/idx/ 2>/dev/null
dev python -m avsl.perception --mode export --ck $ck --srcs $ALL --splits train,val,test --out $S1 --device npu:0 --workers 8 > $J/export.log 2>&1 || { say FAIL export; exit 1; }
dev python -m avsl.temporal --s1 $S1 --srcs $ALL --test_srcs $ALL --targets both --spk 0 --ident 0 --gident 0 --fl_drop 0.5 --fl_drop_ctx 0.5 \
   --max_train 600000 --seed $s --out $CTX --device npu:0 --workers 8 > $CTX/train.log 2>&1 || { say FAIL temporal; exit 1; }
python -m avsl.ident_link --srcs egocom,ego4d --splits val,test --idx $S1/idx --t_link 0.25 > $O/link.log 2>&1
python -m avsl.ident_link --srcs easycom9 --splits test --idx $S1/idx --t_link 0.25 >> $O/link.log 2>&1
say "s2 $(grep ^TEST $CTX/train.log | cut -c1-160 | tr '\n' ';')"
# EasyCom / EgoCom: FULL exactly as ident/v1206/run.sh
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
G=$R/ec/trackgt; TE=$R/ec/trackeval
for src in easycom9 egocom; do
  if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
  python3 -m avsl.ident --srcs $src --split test --s1 $S1 --idx $S1/idx --s2 $CTX --win $CTX --proj $R/ident/proj1/proj.pt --link arcvoice --t_vlink 0.4 --t_sim -1.0 \
     --t_f 0.5 --t_off 0.5 --mem voice --off_from cand --tracker voice --spatial video --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --save_tracks $cal --name FULL 2>&1 | grep ^IDENT | tail -1 | sed "s/^/SEED$s /" >> $P
  python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/seed1208_${RUN}_$src 2>&1 | grep TRACKEVAL | sed "s/^/SEED$s /" >> $P
done
unset AVSL_CACHE EGO_ROOT EGO_META
# Ego4D annotated boxes: mAP (S1+S2, official script) + DER
for x in s1:$S1 ctx:$CTX; do n=${x%%:*}; d=${x#*:}
  ( . $E/env.sh; mkdir -p $E/runs/EA_${RUN}_$n; cp $d/test_ego4d/per_sample_test.npz $E/runs/EA_${RUN}_$n/; python -m avsl.ego4d_eval --run $E/runs/EA_${RUN}_$n --name EA_${RUN}_$n > $E/runs/EA_${RUN}_$n/eval.log 2>&1 )
  say "EA $n $(tr -d '\n' < $E/eval/EA_${RUN}_$n/result.json | cut -c1-160)"
done
OURS="--split test --s1 $S1 --idx $S1/idx --s2 $CTX --win $CTX --proj $R/ident/proj1/proj.pt --link arcvoice --t_vlink 0.4 --t_sim -1.0 --t_f 0.5 --t_off 0.5 --mem voice --off_from cand --save_pred 1 --out $O --name FULL"
python3 -m avsl.ident --srcs ego4d $OURS 2>&1 | grep ^IDENT | tail -1 | sed "s/^/SEED$s /" >> $P
say "ego4d_ann $(python3 -m avsl.ego4d_der --pred $O/FULL_ego4d_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
# Ego4D detected faces: DER
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $S1/idx > $O/gt_det.log 2>&1
dev python -m avsl.perception --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --device npu:0 --workers 8 > $O/export_det.log 2>&1 || { say FAIL export_det; exit 1; }
dev python -m avsl.temporal --s1 $S1 --out $CTX --test_only 1 --all_faces 1 --test_srcs ego4d_det --device npu:0 --workers 8 > $O/ctx_det.log 2>&1 || { say FAIL ctx_det; exit 1; }
python -m avsl.ident_link --srcs ego4d_det --splits test --idx $S1/idx --t_link 0.25 > $O/link_det.log 2>&1
python3 -m avsl.ident --srcs ego4d_det $OURS 2>&1 | grep ^IDENT | tail -1 | sed "s/^/SEED$s det /" >> $P
say "ego4d_det $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_ego4d_det_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
say DONE
