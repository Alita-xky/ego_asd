#!/bin/bash
# 2026-12-19 m3: REBUILD_COMMANDS stage 17 (EgoCom test tracking GT v3, video yaw v2; eval only). usage: m3_stage17.sh <card>
# Part A needs no model: 17a pinhole calib, 17b view names, 17c EasyCom frames5, 17d EasyCom yaw, 17g calib half (v2 calib).
# Part B waits for C2's first checkpoint, exports EgoCom test boxes with it (boxes are data copied through the export),
# then 17h GT v3, 17e EgoCom yaw, 17f merge, 17g yaw half. Log lines: $R/pipeline.log (stage17: ...).
CARD=${1:-2}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log; export R
log() { echo "$(date +%m-%d_%H:%M) stage17: $*" >> $LOG; }
. $R/zhao_env.sh > /dev/null 2>&1; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin OMP_NUM_THREADS=8
G=$R/ec/trackgt; M=$R/ec/meta9; L=$R/feat_logs/s17; mkdir -p $G $L; cd $R/code

# 17a pinhole EgoCom calibration (hand-written on 12-04; values certain, note text not)
python3 - <<EOF
import json; json.dump({"a": 1.0, "b": 0.0, "f": 640.0, "cx": 640.0, "width": 1280, "fov_left": -45.0, "fov_right": 45.0,
                        "note": "estimated 90deg HFOV"}, open("$G/egocom_box2az.json", "w"))
EOF
# 17b view names in base_of('egocom','test') order = index_arrays vi order
python3 - > $L/view_names.log 2>&1 <<EOF || { log "17b view names failed, stop"; exit 1; }
import json, os
from avsl.ident_gt import base_of
V = base_of('egocom', 'test').views
names = [os.path.basename(os.path.dirname(v.dir)) + '/' + os.path.basename(v.dir) for v in V]
assert len(names) == 26 and len(set(names)) == 26, len(names)
json.dump(names, open('$G/egocom_test_view_names.json', 'w')); print('VIEW_NAMES', len(names), names[:3])
EOF
log "17a+17b done ($(tail -1 $L/view_names.log | cut -c1-120))"

# 17c + 17d EasyCom frames and yaw (needs ec/trackgt/box2az.json from stage 16)
( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$M EGO_OUT=$R/labels_out
  python3 $R/code/setup/m3/ec_frames5.py > $L/frames5.log 2>&1 && \
  python3 -m avsl.video_yaw --sessions 1,2,3 --out $M/video_yaw.json > $L/video_yaw.log 2>&1 ) || { log "17c/17d EasyCom frames/yaw failed, stop"; exit 1; }
log "17c+17d done: $(grep -c "frames" $L/frames5.log) runs; $(tail -1 $L/video_yaw.log | cut -c1-150)"

# 17g calibration half: sign fix -> egocom_box2az_v2.json (+az = left)
python3 - <<EOF
import json; G = "$G"
c = json.load(open(f'{G}/egocom_box2az.json')); c.update(a=-1.0, fov_left=45.0, fov_right=-45.0, note='estimated 90deg HFOV; 12-06 sign fixed to +az = left')
json.dump(c, open(f'{G}/egocom_box2az_v2.json', 'w'))
EOF

# part B: export EgoCom test boxes with C2's first checkpoint
while [ -z "$(ls $R/percep/C2/ckpt/*.pt 2>/dev/null)" ]; do sleep 120; done
ck=$(ls -t $R/percep/C2/ckpt/*.pt | head -1); S=$R/s1x/BOXEXP_s1; mkdir -p $S/idx
cp $R/s1x/J4E9_W3_s1/idx/egocom_test_* $S/idx/
export AVSL_LAGS=66 EGO_OUT=$R/labels_out
ASCEND_RT_VISIBLE_DEVICES=$CARD python -m avsl.stream --mode export --ck $ck --srcs egocom --splits test --out $S --bs 8 --workers 16 --device npu:0 > $L/export.log 2>&1 \
  && [ -f $S/egocom_test_box.npy ] || { log "box export failed (ck $ck), stop"; exit 1; }
log "boxes exported with $(basename $ck)"
python3 -m avsl.egocom_track_gt --split test --s1 $S --cal $G/egocom_box2az_v2.json --tag v3 > $L/gt_v3.log 2>&1 || { log "17h GT v3 failed, stop"; exit 1; }
log "17h $(grep EGOCOM_GT $L/gt_v3.log | cut -c1-200) (want vis 26877 ign 17102 windows 104783)"
ln -sf egocom_test_gt_v3.json $G/egocom_test_gt.json
( cd $R && python3 code/avsl/video_yaw_egocom.py > $L/yaw_egocom.log 2>&1 ) || { log "17e EgoCom yaw failed, stop"; exit 1; }
python3 - > $L/yaw_merge.log 2>&1 <<EOF
import json; M = "$M/"
a = json.load(open(M + 'video_yaw.json')); a.update(json.load(open(M + 'video_yaw_egocom.json'))); json.dump(a, open(M + 'video_yaw.json', 'w'))
out = {k: (v if k.startswith('EC_') else {f: -x for f, x in v.items()}) for k, v in a.items()}
json.dump(out, open(M + 'video_yaw_v2.json', 'w')); print('yaw views', len(out), 'egocom negated', sum(not k.startswith('EC_') for k in out))
EOF
log "17e-17g done: $(tail -1 $L/yaw_egocom.log | cut -c1-100); $(tail -1 $L/yaw_merge.log) (want 31 / 26)"
log "STAGE17_DONE"
