#!/bin/bash
# 12-06 Ego4D: final method + w/o ablations + ASD baselines; official-style DER (avsl.ego4d_der) + visible ASD mAP
R=/home/ma-user/modelarts/user-job-dir/ego_asd; cd $R && . ./zhao_env.sh >/dev/null 2>&1
O=$R/ident/v1206_ego4d; I=$R/s1x/P7_s1/idx
for b in talknet_ava lightasd_ava loconet_ava talknet_ft_joint lightasd_ft_joint; do
  python3 -m avsl.asd_to_s1 --src ego4d --split test --score $b --ref $R/s1x/P7_s1 --out $R/s1x/ASD_$b --asd_cache $R/ego4d/asd_cache 2>&1 | grep -c MISSING | sed "s/^/ASD_TO_S1 $b missing views: /"
done
W=$R/s1x/ASD_talknet_ft_joint_W; mkdir -p $W               # TalkNet ft faces + our S1 wearer/off state head
for n in fl f a s dr fvalid flabel box; do ln -sf $R/s1x/ASD_talknet_ft_joint/ego4d_test_$n.npy $W/ego4d_test_$n.npy; done
ln -sf $R/s1x/P7_s1/ego4d_test_st.npy $W/ego4d_test_st.npy; ln -sfn $I $W/idx
OURS="--srcs ego4d --split test --s1 $R/s1x/P7_s1 --idx $I --s2 $R/temporal/P7_ctx --win $R/temporal/P7_ctx --proj $R/ident/proj1/proj.pt --link arcvoice --t_vlink 0.4 --t_sim -1.0 --t_f 0.5 --t_off 0.5 --mem voice --off_from cand --save_pred 1 --out $O"
BASE="--srcs ego4d --split test --idx $I --s2 '' --win '' --link arc --mem none --off_from cand --t_f 0.5 --save_pred 1 --out $O"
run() { name=$1; shift; eval python3 -m avsl.ident "$@" --name $name 2>&1 | grep -E "IDENT|Error" | tail -1
        python3 -m avsl.ego4d_der --pred $O/${name}_ego4d_pred.json --idx $I --split test 2>&1 | grep -i "der" | tail -2; }
run FULL $OURS
run noS2 $OURS --s2 "''" --win "''"
run noLink $OURS --link track
run noVoice $OURS --mem recency
for b in talknet_ava lightasd_ava loconet_ava talknet_ft_joint lightasd_ft_joint talknet_ft_joint_W; do run ASD_$b $BASE --s1 $R/s1x/ASD_$b; done
python3 - <<'PY'
import numpy as np
from sklearn.metrics import average_precision_score
from avsl.ident import load
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; I = f"{R}/s1x/P7_s1/idx"
y = np.load(f"{R}/s1x/P7_s1/ego4d_test_flabel.npy") > 0.5; v = np.load(f"{R}/s1x/P7_s1/ego4d_test_fvalid.npy").astype(bool)
d = load("ego4d", "test", f"{R}/s1x/P7_s1", I, f"{R}/temporal/P7_ctx", "", f"{R}/temporal/P7_ctx", "oracle")
print("MAP ours (S1+S2)", round(average_precision_score(y[v], np.asarray(d["pf"])[v]), 4))
for n in ["P7_s1", "ASD_talknet_ava", "ASD_lightasd_ava", "ASD_loconet_ava", "ASD_talknet_ft_joint", "ASD_lightasd_ft_joint"]:
    print("MAP", n, round(average_precision_score(y[v], np.load(f"{R}/s1x/{n}/ego4d_test_fl.npy")[v]), 4), flush=True)
PY
echo EGO4D_DONE
