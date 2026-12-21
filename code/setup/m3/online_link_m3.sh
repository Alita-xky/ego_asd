#!/bin/bash
# 12-21 user chose "只用目前看到的帧": online face linking for C2L (no retraining, same export s1x/C2L_s1, t_link 0.25 as before).
# 1 causal ArcFace vectors per track on the test views (avsl.arc_online -> arc_on.npz: mean of the 8 best-scored frames so far, CPU)
# 2 avsl.ident_link --online 1 -> <src>_test_link_arc_on.npz in s1x/C2L_s1/idx  (line "online_link: linked" lets base_eval go)
# 3 the C2L memory chain of clean_C2_eval.sh with --link_suffix _on -> ident/C2L_on, trackeval C2L_on_<src>, Ego4D DER
# usage: bash online_link_m3.sh   (lines "online_link: ..." in pipeline.log, results "C2L_on ..." in percep/clean_chain.log)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; P=$R/pipeline.log; L=$R/ident/online; S1=$R/s1x/C2L_s1; O=$R/ident/C2L_on
G=$R/ec/trackgt; TE=$R/ec/trackeval; CL=$R/percep/clean_chain.log; N=C2L_on; mkdir -p $L $O
say() { echo "$(date +%m-%d_%H:%M) online_link: $*" >> $P; }
. $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export EGO_DEV=cpu EGO_MODELS=$R/models
# Ego4D: SCRFD on every 2nd frame of the 50 test clips (CPU, 25 x 4 threads, ~1 h), EgoCom / EasyCom meanwhile
export OMP_NUM_THREADS=4
for i in $(seq 0 24); do python -m avsl.arc_online --src e4d_detect --shard $i --nshards 25 > $L/arc_e4d_detect_$i.log 2>&1 & done
export OMP_NUM_THREADS=2
for s in egocom:13 easycom9:5; do
  src=${s%:*}; n=${s#*:}
  for i in $(seq 0 $((n - 1))); do python -m avsl.arc_online --src $src --shard $i --nshards $n --redo 1 > $L/arc_${src}_$i.log 2>&1 & done
done
wait
nd=$(ls $R/ident/online/e4d_det/*.npz 2>/dev/null | grep -vc tmp); say "e4d_detect clips $nd"; [ "$nd" = 50 ] || { say "FAIL e4d_detect $nd"; exit 1; }
for src in ego4d ego4d_det; do
  for i in $(seq 0 16); do python -m avsl.arc_online --src $src --shard $i --nshards 17 --redo 1 > $L/arc_${src}_$i.log 2>&1 & done
done
wait
for src in egocom easycom9 ego4d ego4d_det; do
  nv=$(python3 -c "from avsl.ident_gt import base_of; import os; b = base_of('$src', 'test'); print(sum(os.path.exists(V.dir + '/arc_on.npz') for V in b.views), len(b.views))")
  say "arc_on $src $nv"; set -- $nv; [ "$1" = "$2" ] || { say "FAIL arc_on $src"; exit 1; }
done
python -m avsl.ident_link --online 1 --srcs egocom,easycom9,ego4d,ego4d_det --splits test --idx $S1/idx --t_link 0.25 > $O/link.log 2>&1 || { say "FAIL link"; exit 1; }
grep LINK_ONLINE $O/link.log | while read l; do say "$l"; done
say linked
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
for src in easycom9 egocom; do
  if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
  python3 -m avsl.memory --srcs $src --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --save_tracks $cal --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O --name FULL 2>&1 | grep "^MEMORY $src {" | sed "s/^/$N /" >> $CL
  python3 -m avsl.track_eval --gt $gt --pred $O/FULL_${src}_tracks.json --thr 20 --out $TE/${N}_$src 2>&1 | grep TRACKEVAL | sed "s/^/$N /" >> $CL
done
unset AVSL_CACHE EGO_ROOT EGO_META
python3 -m avsl.memory --srcs ego4d --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d {" | sed "s/^/$N /" >> $CL
echo "$(date +%m-%d_%H:%M) $N ego4d_ann $(python3 -m avsl.ego4d_der --pred $O/FULL_ego4d_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)" >> $CL
python3 -m avsl.memory --srcs ego4d_det --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --link_suffix _on --out $O --name FULL 2>&1 | grep "^MEMORY ego4d_det {" | sed "s/^/$N /" >> $CL
echo "$(date +%m-%d_%H:%M) $N ego4d_det $(python3 -m avsl.ego4d_der --src ego4d_det --pred $O/FULL_ego4d_det_pred.json --idx $S1/idx --split test 2>&1 | grep EGO4D_DER | tail -1)" >> $CL
say "C2L_on eval done"
