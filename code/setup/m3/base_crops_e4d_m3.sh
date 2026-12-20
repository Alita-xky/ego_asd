#!/bin/bash
# 12-21 rerun of the Ego4D parts of base_crops_m3.sh after linking clips into $E/root/egocom720p/EGOCOM/720p/clips
R=/home/ma-user/modelarts/user-job-dir/ego_asd; L=$R/base/logs; P=$R/pipeline.log
say() { echo "$(date +%m-%d_%H:%M) base_crops: $*" >> $P; }
( . $R/ego4d/env.sh >/dev/null 2>&1; export ASD_CACHE=$E/asd_cache
  python -m avsl.asd_crops --procs 56 --splits test,val,train --style demo > $L/crops_ego4d.log 2>&1; say "ego4d rc=$? $(tail -1 $L/crops_ego4d.log | cut -c1-120)" ) &
( . $R/ego4d/env.sh >/dev/null 2>&1; export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det ASD_CACHE=$E/asd_cache_det AVSL_K=8
  python -m avsl.asd_crops --procs 24 --splits test --style demo > $L/crops_ego4d_det.log 2>&1; say "ego4d_det rc=$? $(tail -1 $L/crops_ego4d_det.log | cut -c1-120)" ) &
wait
