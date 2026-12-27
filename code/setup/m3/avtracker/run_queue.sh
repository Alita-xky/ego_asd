#!/bin/bash
# 12-26 m3 (old avtracker/run_queue.sh, shared queue): usage run_queue.sh <npu> <queue file: lines "data_dir name">
# each worker claims a view (mkdir lock), runs the official AVTracker (Qwen3-VL-8B, SAM3, Whisper-large-v3-turbo, ECAPA;
# agent=no_separation, 1 fps frames) into $A/out_<src>/<name>/<person_id>/frame_XXXXX.png, marker <name>.done / .failed.
# A failed view stops this worker (so a systematic error does not eat the queue).
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/avtracker_m3; DEV=$1; Q=$2
. $R/zhao_env.sh >/dev/null 2>&1; . $A/venv/bin/activate
export HF_HOME=$A/hf HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES=$DEV PYTHONPATH=$A/AVTrack
export SAM3_PATH=$A/weights/sam3 QWEN3VL_8B_PATH=$A/weights/Qwen3-VL-8B-Instruct WHISPER_LARGE_PATH=$A/weights/whisper-large-v3-turbo
cd $A/AVTrack; mkdir -p $A/logs_q
while read DATA NAME; do
  [ -z "$NAME" ] && continue
  OUT=$A/out_$(basename $DATA _data); mkdir -p $OUT
  [ -f $OUT/$NAME.done ] && continue
  mkdir $OUT/.claim_$NAME 2>/dev/null || continue
  echo $NAME > $A/logs_q/subset_$NAME.txt; L=$A/logs_q/$NAME.log; echo "$(date +%F_%T) START $NAME npu$DEV"
  AVTRACK_DATA_ROOT=$DATA python scripts/run_inference.py device=npu:0 model/vlm=qwen3vl_8b agent=no_separation inference.mode=single_gpu inference.patch_counts=1 output_dir=$OUT inference.subset_file=$A/logs_q/subset_$NAME.txt > $L 2>&1
  if grep -q "Error processing video\|Traceback" $L || [ ! -d $OUT/$NAME ]; then
    touch $OUT/$NAME.failed; rmdir $OUT/.claim_$NAME; echo "$(date +%F_%T) FAILED $NAME npu$DEV -> worker stops"; exit 1
  fi
  rm -f $OUT/$NAME.failed; touch $OUT/$NAME.done; echo "$(date +%F_%T) done $NAME npu$DEV persons $(ls $OUT/$NAME | wc -l)"
done < $Q
echo "$(date +%F_%T) QUEUE_END npu$DEV"
