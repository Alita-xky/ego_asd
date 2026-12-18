#!/bin/bash
# Functional + cost smoke test of the three framework variants on ONE Ascend 910B2 card (same settings as the
# Kunlun test of 11-21: 2 conversations, bs 16, 12 steps, 5 eval batches). Nothing else runs on the box.
R=${R:-/home/ma-user/modelarts/user-job-dir/ego_asd}
. $R/venv/bin/activate; . /usr/local/Ascend/ascend-toolkit/set_env.sh > /dev/null 2>&1
export PYTHONPATH=$R/code AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta HF_HOME=$R/hf HF_HUB_OFFLINE=1 \
  ZHAO_DIR=$R/third_party/zhao DOLPHIN_DIR=$R/third_party/dolphin OMP_NUM_THREADS=8
cd $R/code; mkdir -p $R/avsl_runs
for mb in ${RUNS:-zhao:16 dolphin:16 dolphin_sep:16 dolphin_sep:8}; do
  m=${mb%%:*}; bs=${mb#*:}; o=$R/avsl_runs/smoke_npu_${m}_bs$bs
  python -m avsl.train --model $m --smoke ${STEPS:-12} --bs $bs --workers 8 --device ${DEV:-npu:0} \
    --convs ${CONVS:-day_3__con_4,day_6__con_6} --dolphin_dir $R/third_party/dolphin --out $o > $o.log 2>&1 \
    && echo "SMOKE_OK $m bs$bs $(grep -a '^SMOKE' $o.log | cut -c7-400)" || { echo "SMOKE_FAIL $m bs$bs"; grep -a -v 'Warning\|warn' $o.log | tail -6; }
done
echo SMOKE_END
