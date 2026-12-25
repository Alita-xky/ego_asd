#!/bin/bash
# 12-25 C1 on the rebuilt box = the OFFLINE version of the method (user: "C1 不就是离线的吗"): per-window model + context
# model over past AND future 3 s, whole-track face linking, original 30 s Whisper features (offline may see the future).
# = recovery_1218/server_scripts/clean_C1_eval.sh without the causal context model (C1_ctxc), plus one offline memory
# variant (FULL_ctx_off: --turn 2 = a run of off-screen speech named by its mean voice at its end, --relabel 1 = merged
# voice-only rows rename their past). Also answers whether the 12-17 -> 12-20 drop came from the rebuild (12-17 record:
# EasyCom HOTA 72.6 / off 41.1 / DER 24.4, EgoCom 62.3 / 40.9, Ego4D mAP 69.2, DER det 52.5 / ann 60.5).
# usage: clean_C1_eval_m3.sh <card>   (waits for percep/C1/test.json; lines "C1 ..." in percep/clean_chain.log)
CARD=$1; R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
unset AVSL_SPEECH_SUFFIX AVSL_SPK_SUFFIX
P=$R/percep/clean_chain.log; J=$R/percep/C1; S1=$R/s1x/C1_s1; CTX=$R/temporal/C1_ctx; OLD=$R/s1x/J4E9_W3_s1/idx
ALL=egocom,easycom9,ego4d; E=$R/ego4d; O=$R/ident/C1; G=$R/ec/trackgt; TE=$R/ec/trackeval; mkdir -p $O $CTX $S1/idx $TE
say() { echo "$(date +%m-%d_%H:%M) C1 $*" >> $P; }
dev() { ASCEND_RT_VISIBLE_DEVICES=$CARD "$@"; }
until grep -q "C1 end rc=" $P; do sleep 300; done
ck=$(python3 -c "import json;print(json.load(open('$J/test.json'))['ckpt'])") || { say "FAIL no test.json (training failed?)"; exit 1; }
say "eval start card $CARD ck $ck"
cp $OLD/*_vi.npy $OLD/*_k.npy $OLD/*_tid.npy $OLD/*_ident.npz $OLD/*_ident.json $OLD/*_conv.npy $OLD/*_gproto.npz $OLD/ego4d_voice_*.json $S1/idx/ 2>/dev/null
[ -f $S1/ego4d_test_done.txt ] || dev python -m avsl.perception --mode export --ck $ck --srcs $ALL --splits train,val,test --out $S1 --device npu:0 --workers 8 > $J/export.log 2>&1 || { say FAIL export; exit 1; }
say "export done"
[ -f $CTX/test_ego4d.json ] || dev python -m avsl.temporal --s1 $S1 --srcs $ALL --test_srcs $ALL --targets both --spk 0 --ident 0 --gident 0 --fl_drop 0.5 --fl_drop_ctx 0.5 \
   --max_train 600000 --seed 1234 --out $CTX --device npu:0 --workers 8 > $CTX/train.log 2>&1 || { say FAIL temporal; exit 1; }
say "ctx $(grep ^TEST $CTX/train.log | cut -c1-150 | tr '\n' ';')"
python -m avsl.ident_link --srcs egocom,ego4d --splits val,test --idx $S1/idx --t_link 0.25 > $O/link.log 2>&1
python -m avsl.ident_link --srcs easycom9 --splits test --idx $S1/idx --t_link 0.25 >> $O/link.log 2>&1
( . $E/env.sh; mkdir -p $E/runs/EA_C1_ctx; cp $CTX/test_ego4d/per_sample_test.npz $E/runs/EA_C1_ctx/; python -m avsl.ego4d_eval --run $E/runs/EA_C1_ctx --name EA_C1_ctx > $E/runs/EA_C1_ctx/eval.log 2>&1 )
say "ego4d_mAP ctx $(tr -d '\n' < $E/eval/EA_C1_ctx/result.json | cut -c1-160)"
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $S1/idx > $O/gt_det.log 2>&1
[ -f $S1/ego4d_det_test_done.txt ] || dev python -m avsl.perception --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --device npu:0 --workers 8 > $O/export_det.log 2>&1 || { say FAIL export_det; exit 1; }
dev python -m avsl.temporal --s1 $S1 --out $CTX --test_only 1 --all_faces 1 --test_srcs ego4d_det --device npu:0 --workers 8 > $O/ctx_det.log 2>&1 || { say FAIL ctx_det; exit 1; }
python -m avsl.ident_link --srcs ego4d_det --splits test --idx $S1/idx --t_link 0.25 > $O/link_det.log 2>&1
for v in "ctx:" "ctx_off:--turn 2 --relabel 1"; do n=${v%%:*}; X=${v#*:}
  ( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
    for src in easycom9 egocom; do
      if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
      python3 -m avsl.memory --srcs $src --s1 $S1 --idx $S1/idx --s2 $CTX --win $CTX --proj $R/ident/proj1/proj.pt $X --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL_$n 2>&1 | grep "^MEMORY $src {" | sed "s/^/C1 $n /" >> $P
      python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${n}_${src}_tracks.json --thr 20 --out $TE/C1_${n}_$src 2>&1 | grep TRACKEVAL | sed "s/^/C1 $n /" >> $P
    done )
  for src in ego4d ego4d_det; do
    python3 -m avsl.memory --srcs $src --s1 $S1 --idx $S1/idx --s2 $CTX --win $CTX --proj $R/ident/proj1/proj.pt $X --out $O --name FULL_$n 2>&1 | grep "^MEMORY $src {" | sed "s/^/C1 $n /" >> $P
    say "$src $n $(python3 -m avsl.ego4d_der --src $src --pred $O/FULL_${n}_${src}_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
  done
done
say EVAL_DONE
