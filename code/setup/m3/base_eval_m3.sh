#!/bin/bash
# 12-21 baseline rebuild on m3, step 3: score the re-fine-tuned ASD baselines through EXACTLY the C2L chain (same face
# linking, memory table, calibration, video yaw, scorers). Only the visible-face speaking score is the baseline's; the wearer,
# off-screen and speech outputs and the voice memory are C2L's (the help the baseline would need anyway; 12-06/08 rows used
# a weaker step 3: --link arc --mem none, no yaw). Then the "diarization + ASD" combination (DiariZen + TalkNet).
# usage: bash base_eval_m3.sh   (waits for base_ft "infer done" lines and diarizen "end"; log lines "base_eval ..." in pipeline.log)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; P=$R/pipeline.log; E=$R/ego4d; C=$R/s1x/C2L_s1; G=$R/ec/trackgt; TE=$R/ec/trackeval
say() { echo "$(date +%m-%d_%H:%M) base_eval: $*" >> $P; }
. $R/zhao_env.sh >/dev/null 2>&1; cd $R/code
glue() {  # b src asd_cache: baseline face logits in the C2L export, everything else C2L's
  local b=$1 src=$2 cache=$3 S=$R/s1x/ASDC_$1
  python3 -m avsl.asd_to_s1 --src $src --split test --score $b --ref $C --out $S --asd_cache $cache 2>&1 | grep ASD_TO_S1 | tail -1 | sed "s/^/$b $src /" >> $R/base/logs/glue.log
  for f in $C/${src}_test_*; do n=$(basename $f); [ $n = ${src}_test_fl.npy ] && continue; ln -sfn $f $S/$n; done
}
one() {  # b
  local b=$1 S=$R/s1x/ASDC_$1 O=$R/ident/ASDC_$1; mkdir -p $S $O
  glue $b egocom $R/asd_cache; glue $b easycom9 $R/ec/asd_cache; glue $b ego4d $E/asd_cache; glue $b ego4d_det $E/asd_cache_det
  ( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
    for src in easycom9 egocom; do
      if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
      python3 -m avsl.memory --srcs $src --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL 2>&1 | grep "^MEMORY $src {" | sed "s/^/ASDC_$b /" >> $P
      python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/ASDC_${b}_$src 2>&1 | grep TRACKEVAL | sed "s/^/ASDC_$b /" >> $P
    done )
  python3 -m avsl.memory --srcs ego4d --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d {" | sed "s/^/ASDC_$b /" >> $P
  say "ASDC_$b ego4d_ann $(python3 -m avsl.ego4d_der --pred $O/FULL_ego4d_pred.json --idx $S/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
  python3 -m avsl.memory --srcs ego4d_det --s1 $S --idx $S/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d_det {" | sed "s/^/ASDC_$b /" >> $P
  say "ASDC_$b ego4d_det $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_ego4d_det_pred.json --idx $S/idx --split test 2>&1 | grep EGO4D_DER | tail -1)"
}
# 12-21 user: online face linking (avsl.ident_link --online 1 -> link_arc_on, made by online_link_m3.sh) for C2L and every row here
until grep -q "online_link: linked" $P; do grep "online_link: " $P | tail -1 | grep -q FAIL && { say "FAIL online_link"; exit 1; }; sleep 300; done
wait_one() {  # b: wait for its "infer done" line, then score it (the LAST base_ft line decides; 12-21 02:05 a false FAIL from a race, rerun)
  grep -q "base_eval: $1 done" $P && return 0       # already scored (restart)
  while ! grep -q "base_ft: $1 infer done" $P; do
    grep "base_ft: " $P | tail -1 | grep -q FAIL && ! pgrep -f "base_ft_m3.sh" > /dev/null && { say "FAIL base_ft"; exit 1; }; sleep 300; done
  say "$1 start"; one $1; say "$1 done"
}
wait_one talknet_ft_m3            # 12-21 14:02 TalkNet stopped first -> its row and the combo first, Light-ASD last
# the LAST "diarizen:" line decides (the first DiariZen launch failed 12-21 01:40 and was rerun); a FAIL with nothing running = stop
while ! grep "diarizen: " $P | tail -1 | grep -qE "diarizen: (end|scored rc=0)"; do   # 12-21 05:28 rescoring added a "scored" line after "end"
  grep "diarizen: " $P | tail -1 | grep -q FAIL && ! pgrep -f "diarizen_run_m3.sh" > /dev/null && { say "FAIL diarizen, no combo"; exit 1; }; sleep 300; done
( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
  python3 audio_only/ao_asd_combo.py --tag diarizen_v2 --s1 $R/s1x/ASDC_talknet_ft_m3 --name combo_diarizen_talknet --out $R/ident/combo > $R/base/logs/combo.log 2>&1
  grep ^COMBO $R/base/logs/combo.log | while read l; do say "$l"; done
  for src in easycom9 egocom; do
    if [ $src = easycom9 ]; then gt=$G/easycom9_test_gt.json; else gt=$G/egocom_test_gt_v3.json; fi
    python3 -m avsl.track_eval --gt $gt --pred $R/ident/combo/combo_diarizen_talknet_${src}_tracks.json --thr 20 --out $TE/combo_diarizen_talknet_$src 2>&1 | grep TRACKEVAL | sed "s/^/combo /" >> $P
  done )
wait_one lightasd_ft_m3
say end
