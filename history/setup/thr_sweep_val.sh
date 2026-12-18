#!/bin/bash
# 12-03 threshold sweep for the identity step on Ego4D VAL (annotated-track source, stage-1 scores: the context model has no val
# outputs), window DER of avsl.ident with --mem voice --link arcvoice (= the main row). Picks (t_f, t_w, t_off) by pooled window
# DER; the chosen triple is then applied to the test split (ego4d_det + context scores) by hand. Logs $R/ident/thr_val/sweep.log.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh; cd $R/code
export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out OMP_NUM_THREADS=2
O=$R/ident/thr_val; mkdir -p $O; L=$O/sweep.log; : > $L
C="--srcs ego4d --split val --s1 $R/s1x/P1_s1 --idx $R/s1x/P1_s1/idx --proj $R/ident/proj1/proj.pt --mem voice --link arcvoice --t_vlink 0.4 --t_sim -1 --out $O"
run() { python -m avsl.ident $C --name t_$1_$2_$3 --t_f $1 --t_w $2 --t_off $3 2>&1 | grep ^IDENT | sed "s/^/t_f $1 t_w $2 t_off $3 /" >> $L; }
N=0
for f in 0.3 0.4 0.5 0.6; do for w in 0.3 0.4 0.5 0.6 0.7; do for o in 0.2 0.3 0.4 0.5 0.6; do
  run $f $w $o & N=$((N+1)); [ $((N % 6)) -eq 0 ] && wait
done; done; done; wait
echo "$(date +%m-%d_%H:%M) THR_SWEEP_VAL done $(wc -l < $L) runs" >> $R/base_pipeline.log
