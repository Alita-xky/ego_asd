#!/bin/bash
# 12-27 memory ablations on C2Lc (online linking): name_by voice (check = 67.7/28.0, 61.9/43.6), direction, none (+ fallback 0)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; G=$R/ec/trackgt; TE=$R/ec/trackeval; S=$R/s1x/C2Lc_s1; LG=$R/ident/abl_1227/abl.log
. $R/zhao_env.sh > /dev/null 2>&1; cd $R/code
export AVSL_LAGS=66 AVSL_NP=30 EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 AVSL_SPEECH_SUFFIX=_c AVSL_SPK_SUFFIX=_c
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
v=$1; shift; O=$R/ident/abl_1227/$v; mkdir -p $O
for src in easycom9 egocom; do
  if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
  python3 -m avsl.memory --srcs $src --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL "$@" > $O/$src.log 2>&1
  grep "^MEMORY $src {" $O/$src.log | sed "s/^/$v /" >> $LG
  python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/abl1227_${v}_$src 2>&1 | grep TRACKEVAL | sed "s/^/$v /" >> $LG
done
echo "$v END" >> $LG
