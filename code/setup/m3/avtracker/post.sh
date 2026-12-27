#!/bin/bash
# 12-26 m3: AVTracker masks -> tracks json (avsl.avtracker_to_tracks, old recipe) -> angle-HOTA@20 (avsl.track_eval) + window DER (audio_only/tracks_der.py)
# usage: bash post.sh ec|egocom
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/avtracker_m3; G=$R/ec/trackgt; S=$1
. $R/zhao_env.sh >/dev/null 2>&1; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9; cd $R/code
mkdir -p $A/tracks $A/trackeval $A/der
if [ $S = ec ]; then src=easycom9; gt=$G/easycom9_test_gt.json; cal=$G/box2az.json; else src=egocom; gt=$G/egocom_test_gt_v3.json; cal=$G/egocom_box2az_v2.json; fi
T=$A/tracks/AVTracker_m3_${src}_tracks
python3 -m avsl.avtracker_to_tracks --run $A/out_$S --gt $gt --cal $cal --out $T 2>&1 | grep -E "MISSING|AVTRACKER_TRACKS"
python3 -m avsl.track_eval --gt $gt --pred $T.json --thr 20 --out $A/trackeval/AVTracker_m3_$src 2>&1 | grep TRACKEVAL
python3 -c "import json; r=json.load(open('$A/trackeval/AVTracker_m3_$src.json'))['results']['20']; print('HOTA_DETAIL', {k: {m: r[k].get(m) for m in ('HOTA','DetA','AssA','IDF1','gt')} for k in ('all','visible','offscreen')}, 'ids gt/pred', r['n_gt_ids'], r['n_pred_ids'])"
python3 audio_only/tracks_der.py --src $src --tracks $T.json --s1 $R/s1x/C2Lc_s1 --out $A/der/AVTracker_m3_${src}_der 2>&1 | grep -E "TRACKS_DER|VIEW_NOT|Error"
echo POST_DONE $S
