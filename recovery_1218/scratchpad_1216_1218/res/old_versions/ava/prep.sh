#!/bin/bash
# AVA -> avsl format, 24 shards on NPU 4-7 (6 per card; SCRFD only), then video_info/timelines
. /home/ma-user/modelarts/user-job-dir/ego_asd/ava/env.sh
P=$R/base_pipeline.log; L=$A/logs; mkdir -p $L; rm -rf $A/check_cache_unused
export OMP_NUM_THREADS=2
for i in $(seq 0 23); do
  EGO_DEV=npu:$((4 + i % 4)) python -m avsl.ava_prep --shard $i --nshards 24 > $L/prep_$i.log 2>&1 &
done; wait
n=$(ls $A/meta/parts/*.json | wc -l)
python -m avsl.ava_prep --meta > $L/meta.log 2>&1
echo "$(date +%m-%d_%H:%M) AVA_PREP_DONE parts $n" >> $P
