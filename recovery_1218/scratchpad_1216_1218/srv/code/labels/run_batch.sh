#!/bin/bash
# Label all EgoCom conversations. usage: bash run_batch.sh [workers=4] [review_convs=8]
# Status: cat /scratch/ego_label/batch/STATUS ; per conversation: /scratch/ego_label/batch/progress.jsonl
. /scratch/envs/xpt/bin/activate; . /scratch/envs/xpt/xpu_env.sh
export HOME=/scratch/xpt/home TMPDIR=/scratch/xpt/tmp PYTHONPATH=/scratch/ego_label/code EGO_OUT=/scratch/ego_label/out
export OMP_NUM_THREADS=4
mkdir -p /scratch/ego_label/meta /scratch/ego_label/out
if [ ! -f /scratch/ego_label/meta/timelines.json ]; then
  cp -r /workspace/ego_asd/egocom_meta/. /scratch/ego_label/meta/
  python /scratch/ego_label/code/labels/timeline.py /scratch/ego_label/meta /scratch/ego_label/meta > /scratch/ego_label/meta/timeline_stats.txt
fi
cd /scratch/ego_label/code && python -m labels.batch --workers ${1:-4} --review ${2:-8}
