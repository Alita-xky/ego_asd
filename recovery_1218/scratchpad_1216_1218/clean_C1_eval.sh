#!/bin/bash
# 12-17 clean version, single seed C1: export -> context model (offline C1_ctx + causal C1_ctxc) -> face linking -> memory table
# -> EasyCom / EgoCom HOTA + DER, Ego4D mAP + DER (annotated and detected faces). usage: clean_C1_eval.sh <card>
CARD=$1; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
P=$R/percep/clean_chain.log; J=$R/percep/C1; S1=$R/s1x/C1_s1; CTX=$R/temporal/C1_ctx; CTXC=$R/temporal/C1_ctxc; OLD=$R/s1x/J4E9_W3_s1/idx
ALL=egocom,easycom9,ego4d; E=$R/ego4d; O=$R/ident/C1; mkdir -p $O $CTX $CTXC $S1/idx
say() { echo "$(date +%m-%d_%H:%M) C1 $*" >> $P; }
dev() { ASCEND_RT_VISIBLE_DEVICES=$CARD "$@"; }
ck=$(python3 -c "import json;print(json.load(open('$J/test.json'))['ckpt'])") || { say "FAIL no test.json (training not finished?)"; exit 1; }
say "eval start card $CARD ck $ck"
cp $OLD/*_vi.npy $OLD/*_k.npy $OLD/*_tid.npy $OLD/*_ident.npz $OLD/*_ident.json $OLD/*_conv.npy $OLD/*_gproto.npz $OLD/ego4d_voice_*.json $S1/idx/ 2>/dev/null
[ -f $S1/ego4d_test_done.txt ] || dev python -m avsl.perception --mode export --ck $ck --srcs $ALL --splits train,val,test --out $S1 --device npu:0 --workers 8 > $J/export.log 2>&1 || { say FAIL export; exit 1; }
say "export done"
# context model: offline (+-3 s) and causal (past 6 s)
[ -f $CTX/test_ego4d.json ] || dev python -m avsl.temporal --s1 $S1 --srcs $ALL --test_srcs $ALL --targets both --spk 0 --ident 0 --gident 0 --fl_drop 0.5 --fl_drop_ctx 0.5 \
   --max_train 600000 --seed 1234 --out $CTX --device npu:0 --workers 8 > $CTX/train.log 2>&1 || { say FAIL temporal; exit 1; }
say "ctx $(grep ^TEST $CTX/train.log | cut -c1-150 | tr '\n' ';')"
[ -f $CTXC/test_ego4d.json ] || AVSL_CAUSAL=1 dev python -m avsl.temporal --s1 $S1 --srcs $ALL --test_srcs $ALL --targets both --spk 0 --ident 0 --gident 0 --fl_drop 0.5 --fl_drop_ctx 0.5 \
   --max_train 600000 --seed 1234 --out $CTXC --device npu:0 --workers 8 > $CTXC/train.log 2>&1 || { say FAIL temporal_causal; exit 1; }
say "ctx_causal $(grep ^TEST $CTXC/train.log | cut -c1-150 | tr '\n' ';')"
# face linking (op A)
python -m avsl.ident_link --srcs egocom,ego4d --splits val,test --idx $S1/idx --t_link 0.25 > $O/link.log 2>&1
python -m avsl.ident_link --srcs easycom9 --splits test --idx $S1/idx --t_link 0.25 >> $O/link.log 2>&1
# Ego4D mAP (official script) for stage 1 and both context models
for x in s1:$S1 ctx:$CTX ctxc:$CTXC; do n=${x%%:*}; d=${x#*:}
  ( . $E/env.sh; mkdir -p $E/runs/EA_C1_$n; cp $d/test_ego4d/per_sample_test.npz $E/runs/EA_C1_$n/; python -m avsl.ego4d_eval --run $E/runs/EA_C1_$n --name EA_C1_$n > $E/runs/EA_C1_$n/eval.log 2>&1 )
  say "ego4d_mAP $n $(tr -d '\n' < $E/eval/EA_C1_$n/result.json | cut -c1-160)"
done
# memory table (ops B-E) on the offline and the causal context model
G=$R/ec/trackgt; TE=$R/ec/trackeval
for cx in ctx:$CTX ctxc:$CTXC; do n=${cx%%:*}; C=${cx#*:}
  export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
  for src in easycom9 egocom; do
    if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
    python3 -m avsl.memory --srcs $src --s1 $S1 --idx $S1/idx --s2 $C --win $C --proj $R/ident/proj1/proj.pt --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL_$n 2>&1 | grep "^MEMORY $src {" | sed "s/^/C1 $n /" >> $P
    python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${n}_${src}_tracks.json --thr 20 --out $TE/C1_${n}_$src 2>&1 | grep TRACKEVAL | sed "s/^/C1 $n /" >> $P
  done
  unset AVSL_CACHE EGO_ROOT EGO_META
  python3 -m avsl.memory --srcs ego4d --s1 $S1 --idx $S1/idx --s2 $C --win $C --proj $R/ident/proj1/proj.pt --out $O --name FULL_$n 2>&1 | grep "^MEMORY ego4d {" | sed "s/^/C1 $n /" >> $P
  say "ego4d_ann $n $(python3 -m avsl.ego4d_der --pred $O/FULL_${n}_ego4d_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
done
# Ego4D with our detected faces (DER)
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $S1/idx > $O/gt_det.log 2>&1
[ -f $S1/ego4d_det_test_done.txt ] || dev python -m avsl.perception --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --device npu:0 --workers 8 > $O/export_det.log 2>&1 || { say FAIL export_det; exit 1; }
dev python -m avsl.temporal --s1 $S1 --out $CTX --test_only 1 --all_faces 1 --test_srcs ego4d_det --device npu:0 --workers 8 > $O/ctx_det.log 2>&1 || { say FAIL ctx_det; exit 1; }
AVSL_CAUSAL=1 dev python -m avsl.temporal --s1 $S1 --out $CTXC --test_only 1 --all_faces 1 --test_srcs ego4d_det --device npu:0 --workers 8 > $O/ctxc_det.log 2>&1 || { say FAIL ctxc_det; exit 1; }
python -m avsl.ident_link --srcs ego4d_det --splits test --idx $S1/idx --t_link 0.25 > $O/link_det.log 2>&1
for cx in ctx:$CTX ctxc:$CTXC; do n=${cx%%:*}; C=${cx#*:}
  python3 -m avsl.memory --srcs ego4d_det --s1 $S1 --idx $S1/idx --s2 $C --win $C --proj $R/ident/proj1/proj.pt --out $O --name FULL_$n 2>&1 | grep "^MEMORY ego4d_det {" | sed "s/^/C1 $n /" >> $P
  say "ego4d_det $n $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_${n}_ego4d_det_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
done
say EVAL_DONE
