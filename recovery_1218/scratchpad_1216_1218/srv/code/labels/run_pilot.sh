#!/bin/bash
# Label one conversation. usage: bash run_pilot.sh <conversation_id> [stages...]   (default: audio faces assemble review)
# Works on /scratch (fast); copies the results to /workspace/ego_asd/labels_out at the end.
C=$1; shift; ST=${@:-audio faces assemble review}
. /scratch/envs/xpt/bin/activate; . /scratch/envs/xpt/xpu_env.sh
export HOME=/scratch/xpt/home TMPDIR=/scratch/xpt/tmp PYTHONPATH=/scratch/ego_label/code EGO_OUT=/scratch/ego_label/out
mkdir -p /scratch/ego_label/meta /scratch/ego_label/out
if [ ! -f /scratch/ego_label/meta/timelines.json ]; then
  cp -r /workspace/ego_asd/egocom_meta/. /scratch/ego_label/meta/
  python /scratch/ego_label/code/labels/timeline.py /scratch/ego_label/meta /scratch/ego_label/meta > /scratch/ego_label/meta/timeline_stats.txt
fi
cd /scratch/ego_label/code
for s in $ST; do
  t0=$(date +%s); python -m labels.$s $C && echo "STAGE_${s}_OK $(( $(date +%s) - t0 ))s" || { echo "STAGE_${s}_FAIL"; break; }
done
mkdir -p /workspace/ego_asd/labels_out && cp -r /scratch/ego_label/out/$C /workspace/ego_asd/labels_out/ && echo COPIED_TO_WORKSPACE
echo PILOT_DONE
