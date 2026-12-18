#!/bin/bash
# Ascend box: wait until the EgoCom download + extraction is DONE, then label everything (run_batch_npu.sh).
R=${R:-/home/ma-user/modelarts/user-job-dir/ego_asd}; L=$R/pipeline.log
log() { echo "$(date +%m-%d_%H:%M) $*" >> $L; }
log "waiting for download"
until grep -q ' DONE ' $R/egocom/STATUS 2>/dev/null; do
  grep -qE ' FAIL |fails=\[[^]]' $R/egocom/STATUS 2>/dev/null && { log "DOWNLOAD_FAIL $(tail -1 $R/egocom/STATUS)"; exit 1; }
  sleep 60
done
log "download: $(tail -1 $R/egocom/STATUS)"
log "batch start"
bash $R/code/labels/run_batch_npu.sh ${WORKERS:-16} 8 > $R/batch_run.log 2>&1 < /dev/null
log "batch end: $(cat $R/batch/STATUS)"
