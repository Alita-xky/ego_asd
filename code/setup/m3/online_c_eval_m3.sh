#!/bin/bash
# 12-25 eval chain for C2Lc (strictly online: causal Whisper features + online voice embeddings + online face linking).
# Waits for the C2Lc training (online_c_m3.sh) and the test features, then on card 0: export -> Ego4D mAP; CPU: memory
# table (AVSL_SPK_SUFFIX=_c, --link_suffix _on) -> EasyCom / EgoCom HOTA + DER, Ego4D DER (annotated + detected faces);
# the same-chain TalkNet / Light-ASD rows rebuilt on the C2Lc export (s1x/ASDCc_*); the online DiariZen + TalkNet combo.
# Face links (ArcFace only, model-independent) and the sample index are copied from s1x/C2L_s1/idx.
# usage: bash online_c_eval_m3.sh   (lines "online_c_eval:" in pipeline.log, results "<name> ..." lines in percep/clean_chain.log)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; P=$R/pipeline.log; CL=$R/percep/clean_chain.log; F=$R/chain
N=C2Lc; J=$R/percep/$N; S1=$R/s1x/${N}_s1; E=$R/ego4d; G=$R/ec/trackgt; TE=$R/ec/trackeval; A=$R/code/audio_only
say() { echo "$(date +%m-%d_%H:%M) online_c_eval: $*" >> $P; }
. $R/zhao_env.sh > /dev/null 2>&1; cd $R/code
export AVSL_LAGS=66 AVSL_NP=30 EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
export AVSL_SPEECH_SUFFIX=_c AVSL_SPK_SUFFIX=_c
until grep -q "C2Lc end rc=[0-9]* smoke=0" $CL; do sleep 300; done
grep "C2Lc end rc=[0-9]* smoke=0" $CL | tail -1 | grep -q "rc=0" || { say "FAIL C2Lc training rc != 0"; exit 1; }
until [ -f $F/oc_test ]; do sleep 120; done
ck=$(python3 -c "import json;print(json.load(open('$J/test.json'))['ckpt'])") || { say "FAIL no test.json"; exit 1; }
say "start ck $ck"; mkdir -p $S1/idx $TE
cp -n $R/s1x/C2L_s1/idx/* $S1/idx/
dev() { ASCEND_RT_VISIBLE_DEVICES=0 "$@"; }
[ -f $S1/ego4d_test_done.txt ] || dev python -m avsl.stream --mode export --ck $ck --srcs egocom,easycom9,ego4d --splits val,test --out $S1 --bs 8 --workers 16 --device npu:0 > $J/export.log 2>&1 || { say "FAIL export"; exit 1; }
[ -f $S1/ego4d_det_test_done.txt ] || dev python -m avsl.stream --mode export --ck $ck --srcs ego4d_det --splits test --out $S1 --bs 8 --workers 16 --device npu:0 > $J/export_det.log 2>&1 || { say "FAIL export_det"; exit 1; }
say "export done"
( . $E/env.sh; mkdir -p $E/runs/EA_$N; cp $S1/test_ego4d/per_sample_test.npz $E/runs/EA_$N/; python -m avsl.ego4d_eval --run $E/runs/EA_$N --name EA_$N > $E/runs/EA_$N/eval.log 2>&1 )
echo "$(date +%m-%d_%H:%M) ${N}_on ego4d_mAP $(tr -d '\n' < $E/eval/EA_$N/result.json | cut -c1-160)" >> $CL

memchain() {  # memchain <name> <s1 dir> <out dir> <log file>: the online memory chain of online_link_m3.sh
  local n=$1 S=$2 O=$3 LG=$4; mkdir -p $O
  ( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
    for src in easycom9 egocom; do
      if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
      python3 -m avsl.memory --srcs $src --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL 2>&1 | grep "^MEMORY $src {" | sed "s/^/$n /" >> $LG
      python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/${n}_$src 2>&1 | grep TRACKEVAL | sed "s/^/$n /" >> $LG
    done )
  python3 -m avsl.memory --srcs ego4d --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d {" | sed "s/^/$n /" >> $LG
  echo "$(date +%m-%d_%H:%M) $n ego4d_ann $(python3 -m avsl.ego4d_der --pred $O/FULL_ego4d_pred.json --idx $S/idx --split test 2>&1 | grep EGO4D_DER | tail -1)" >> $LG
  python3 -m avsl.memory --srcs ego4d_det --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d_det {" | sed "s/^/$n /" >> $LG
  echo "$(date +%m-%d_%H:%M) $n ego4d_det $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_ego4d_det_pred.json --idx $S/idx --split test 2>&1 | grep EGO4D_DER | tail -1)" >> $LG
}
memchain ${N}_on $S1 $R/ident/${N}_on $CL
say "${N}_on done"

# same-chain baselines on the C2Lc export (only the visible-face score is the baseline's; base_eval_m3.sh with C = C2Lc)
glue() {  # b src asd_cache
  local b=$1 src=$2 cache=$3 S=$R/s1x/ASDCc_$1
  python3 -m avsl.asd_to_s1 --src $src --split test --score $b --ref $S1 --out $S --asd_cache $cache 2>&1 | grep ASD_TO_S1 | tail -1 | sed "s/^/ASDCc $b $src /" >> $R/base/logs/glue.log
  for f in $S1/${src}_test_*; do n=$(basename $f); [ $n = ${src}_test_fl.npy ] && continue; ln -sfn $f $S/$n; done
}
for b in talknet_ft_m3 lightasd_ft_m3; do
  mkdir -p $R/s1x/ASDCc_$b
  glue $b egocom $R/asd_cache; glue $b easycom9 $R/ec/asd_cache; glue $b ego4d $E/asd_cache; glue $b ego4d_det $E/asd_cache_det
  memchain ASDCc_$b $R/s1x/ASDCc_$b $R/ident/ASDCc_$b $P
  say "ASDCc_$b done"
done
( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
  python3 audio_only/ao_asd_combo.py --tag diarizen_on2 --online 1 --s1 $R/s1x/ASDCc_talknet_ft_m3 --name combo_on2c_diarizen_talknet --out $R/ident/combo > $R/base/logs/combo_on2c.log 2>&1
  grep ^COMBO $R/base/logs/combo_on2c.log | while read l; do say "combo_on2c $l"; done
  for src in easycom9 egocom; do
    if [ $src = easycom9 ]; then gt=$G/easycom9_test_gt.json; else gt=$G/egocom_test_gt_v3.json; fi
    python3 -m avsl.track_eval --gt $gt --pred $R/ident/combo/combo_on2c_diarizen_talknet_${src}_tracks.json --thr 20 --out $TE/combo_on2c_diarizen_talknet_$src 2>&1 | grep TRACKEVAL | sed "s/^/combo_on2c /" >> $P
  done )
say end
