#!/bin/bash
# Label all EgoCom conversations on the Ascend box (huawei-modelarts2), everything under $R (persistent disk).
# usage: bash run_batch_npu.sh [workers=16] [review_convs=8]     status: cat $R/batch/STATUS
R=${R:-/home/ma-user/modelarts/user-job-dir/ego_asd}
. $R/zhao_env.sh > /dev/null 2>&1   # 12-19: venv + CANN + proxy
export PYTHONPATH=$R/code EGO_ROOT=$R/egocom EGO_META=$R/meta EGO_WORK=$R/work EGO_OUT=$R/out EGO_KEEP=$R/labels_out \
  EGO_MODELS=$R/models EGO_BATCH=$R/batch AVSL_CACHE=$R/avsl_cache OMP_NUM_THREADS=${OMP:-6} \
  EGO_DEVS=${EGO_DEVS:-npu:4,npu:5,npu:6,npu:7} FACES_PAR=${FACES_PAR:-1}   # 12-19: cards 0-3 are not ours on huawei-modelarts3; views of a conversation in parallel
mkdir -p $R/meta $R/out
if [ ! -f $R/meta/timelines.json ]; then
  cp -r $R/egocom/repo/egocom_dataset/. $R/meta/
  python $R/code/labels/timeline.py $R/meta $R/meta > $R/meta/timeline_stats.txt
fi
cd $R/code && python -m labels.batch --workers ${1:-16} --review ${2:-8}
