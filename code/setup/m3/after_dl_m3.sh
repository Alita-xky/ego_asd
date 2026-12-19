#!/bin/bash
# 12-19 (huawei-modelarts3): wait until both EgoCom archives are extracted (dl_releases.sh), check that every video and
# wav that video_info.csv names is there, then run the EgoCom labels batch on cards 4-7 (labels/run_batch_npu.sh 16 8).
# EasyCom extraction may still be running; the batch does not need it.
# 怎么用: (setsid nohup bash $R/code/setup/m3/after_dl_m3.sh > $R/after_dl_m3.out 2>&1 < /dev/null &) ; lines in $R/pipeline.log
R=/home/ma-user/modelarts/user-job-dir/ego_asd; L=$R/pipeline.log
log() { echo "$(date +%m-%d_%H:%M) $*" >> $L; }
log "after_dl_m3: waiting for EgoCom extraction"
until grep -q "EXTRACT_OK.* egocom720p" $R/dl/dl.log && grep -q "EXTRACT_OK.* egocom_audio_only" $R/dl/dl.log; do
  grep -qE "DL_FAIL|EXTRACT_FAIL egocom" $R/dl/dl.log && { log "after_dl_m3: download failed: $(grep -E 'DL_FAIL|EXTRACT_FAIL' $R/dl/dl.log | tail -n 1)"; exit 1; }
  sleep 60
done
. $R/zhao_env.sh > /dev/null 2>&1
chk=$(python - <<'PY'
import csv, glob, os
R = '/home/ma-user/modelarts/user-job-dir/ego_asd'
rows = list(csv.DictReader(open(f'{R}/meta/video_info.csv')))
mp4 = sum(bool(glob.glob(f"{R}/egocom/egocom720p/EGOCOM/720p/*/{r['video_name']}.MP4")) for r in rows)
wav = sum(os.path.exists(f"{R}/egocom/egocom_audio_only/{r['video_name']}.wav") for r in rows)
print(len(rows), mp4, wav)
PY
)
set -- $chk; log "after_dl_m3: videos in video_info $1, mp4 found $2, wav found $3"
[ "$1" = "$2" ] && [ "$1" = "$3" ] || { log "after_dl_m3: MISSING files, batch not started"; exit 1; }
log "labels batch start (cards 4-7, 16 workers)"
bash $R/code/labels/run_batch_npu.sh 16 8 > $R/batch_run.log 2>&1 < /dev/null
log "labels batch end: $(cat $R/batch/STATUS 2>/dev/null)"
