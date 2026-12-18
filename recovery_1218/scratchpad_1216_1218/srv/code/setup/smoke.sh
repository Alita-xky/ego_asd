#!/bin/bash
# functional smoke test of the three variants on the XPU (timings only indicative while labelling still runs)
. /scratch/envs/xpt/bin/activate; . /scratch/envs/xpt/xpu_env.sh
export HOME=/scratch/xpt/home TMPDIR=/scratch/xpt/tmp HF_HOME=/scratch/hf HF_HUB_OFFLINE=1 PYTHONPATH=/scratch/ego_label/code ZHAO_DIR=/scratch/ego_label/zhao DOLPHIN_DIR=/scratch/ego_label/dolphin OMP_NUM_THREADS=4
cd /scratch/ego_label/code
for m in ${MODELS:-zhao dolphin dolphin_sep}; do
  python -m avsl.train --model $m --smoke ${STEPS:-12} --bs ${BS:-16} --workers 4 --convs ${CONVS:-day_4__con_6,day_5__con_7} --out /scratch/ego_label/avsl_runs/smoke_$m > /scratch/ego_label/smoke_$m.log 2>&1 \
    && echo SMOKE_OK $m || { echo SMOKE_FAIL $m; grep -a -v SYMBOL /scratch/ego_label/smoke_$m.log | tail -4; }
done
echo SMOKE_END
