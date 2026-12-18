#!/bin/bash
# 12-06 final method (voice tracker) + one-variable ablations on EasyCom and EgoCom; EgoCom baselines re-run with the sign-fixed calibration
R=/home/ma-user/modelarts/user-job-dir/ego_asd; cd $R && . ./zhao_env.sh >/dev/null 2>&1
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
O=$R/ident/v1206; G=$R/ec/trackgt; E=$R/ec/trackeval
COMMON="--split test --s1 $R/s1x/P7_s1 --idx $R/s1x/P7_s1/idx --s2 $R/temporal/P7_ctx --win $R/temporal/P7_ctx --proj $R/ident/proj1/proj.pt --link arcvoice --t_vlink 0.4 --t_sim -1.0 --t_f 0.5 --t_off 0.5 --mem voice --off_from cand --tracker voice --spatial video --video_yaw $R/ec/meta9/video_yaw_v2.json --out $O"
run() {  # src name extra-args...
  src=$1; name=$2; shift 2
  if [ $src = easycom9 ]; then cal=$G/box2az.json; gt=$G/easycom9_test_gt.json; else cal=$G/egocom_box2az_v2.json; gt=$G/egocom_test_gt_v3.json; fi
  python3 -m avsl.ident --srcs $src $COMMON --save_tracks $cal --name $name "$@" 2>&1 | grep -E "IDENT|Error|SystemExit|no video yaw" | tail -2
  python3 -m avsl.track_eval --gt $gt --pred $O/${name}_${src}_tracks.json --thr 20 --out $E/v1206_${name}_${src} 2>&1 | grep TRACKEVAL
}
for src in easycom9 egocom; do
  run $src FULL
  run $src noS2 --s2 "" --win ""
  run $src noLink --link track
  run $src noVoice --mem recency
  run $src audioDir --off_dir audio
  run $src noYaw --spatial static
done
run easycom9 oracleYaw --spatial oracle
python3 - <<'PY'
import json, subprocess
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; O = f"{R}/ident/v1206"; G = f"{R}/ec/trackgt"
for b in ["talknet_ava", "lightasd_ava", "loconet_ava", "talknet_ft_joint", "lightasd_ft_joint"]:
    a = json.load(open(f"{R}/ident/tracks/ASD_{b}_ego_egocom.json"))["args"]
    a.update(save_tracks=f"{G}/egocom_box2az_v2.json", out=O, name=f"ASD_{b}")
    cli = ["python3", "-m", "avsl.ident"] + [x for k, v in a.items() if v is not None for x in (f"--{k}", str(v))]
    print([l for l in subprocess.run(cli, capture_output=True, text=True).stdout.splitlines() if l.startswith("IDENT")][-1:], flush=True)
    r = subprocess.run(["python3", "-m", "avsl.track_eval", "--gt", f"{G}/egocom_test_gt_v3.json", "--pred", f"{O}/ASD_{b}_egocom_tracks.json", "--thr", "20", "--out", f"{R}/ec/trackeval/v1206_ASD_{b}_egocom"], capture_output=True, text=True)
    print([l for l in r.stdout.splitlines() if l.startswith("TRACKEVAL")], flush=True)
PY
echo V1206_DONE
