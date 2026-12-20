#!/bin/bash
# 12-21 baseline rebuild on m3, step 1 (CPU only): TalkNet / Light-ASD face crops + MFCC (avsl.asd_crops, demo style)
# for every split of EgoCom / EasyCom9 / Ego4D (train+val for fine-tuning, test for scoring) and Ego4D own-detected
# test faces (for the Ego4D DER row on our detector's faces). Same command lines as the 12-01 / 12-08 runs.
# usage: bash base_crops_m3.sh   (log lines "base_crops ..." in $R/pipeline.log)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; L=$R/base/logs; mkdir -p $L; P=$R/pipeline.log
say() { echo "$(date +%m-%d_%H:%M) base_crops: $*" >> $P; }
say start
( . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export EGO_MODELS=$R/models
  python -m avsl.asd_crops --procs 48 --splits test,val,train --style demo > $L/crops_egocom.log 2>&1; say "egocom rc=$? $(tail -1 $L/crops_egocom.log | cut -c1-120)" ) &
( . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export EGO_MODELS=$R/models AVSL_CACHE=$R/ec/avsl_cache EGO_META=$R/ec/meta9 EGO_ROOT=$R/ec/root ASD_CACHE=$R/ec/asd_cache EASYCOM=$R/easycom/data
  python -m avsl.asd_crops --procs 32 --splits test,val,train --style demo > $L/crops_easycom9.log 2>&1; say "easycom9 rc=$? $(tail -1 $L/crops_easycom9.log | cut -c1-120)" ) &
( . $R/ego4d/env.sh >/dev/null 2>&1; export ASD_CACHE=$E/asd_cache
  python -m avsl.asd_crops --procs 56 --splits test,val,train --style demo > $L/crops_ego4d.log 2>&1; say "ego4d rc=$? $(tail -1 $L/crops_ego4d.log | cut -c1-120)" ) &
( . $R/ego4d/env.sh >/dev/null 2>&1; export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det ASD_CACHE=$E/asd_cache_det AVSL_K=8
  python -m avsl.asd_crops --procs 24 --splits test --style demo > $L/crops_ego4d_det.log 2>&1; say "ego4d_det rc=$? $(tail -1 $L/crops_ego4d_det.log | cut -c1-120)" ) &
wait; say end
