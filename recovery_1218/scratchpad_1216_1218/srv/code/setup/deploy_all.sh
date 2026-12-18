#!/bin/bash
# Full redeploy on a fresh lease, in one detached job (logins through the gateway are flaky; nothing here needs one).
# 记什么: /scratch/ego_label/deploy.log, one line per step:
#   EgoCom download (egodl.py) and env rebuild run in parallel -> AVSL deps (Zhao + DOLPHIN) -> labelling batch
#   (labels + work backup + training cache per conversation).
# 怎么用: code already unpacked in /scratch/ego_label/code, then
#   setsid nohup env -i PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash /scratch/ego_label/code/setup/deploy_all.sh > /dev/null 2>&1 < /dev/null &
C=/scratch/ego_label/code; L=/scratch/ego_label/deploy.log
log() { echo "$(date +%m-%d_%H:%M) $*" >> $L; }
mkdir -p /scratch/xpt/setup /scratch/xpt/home /scratch/xpt/tmp /scratch/egocom/bin /scratch/egocom/logs /scratch/egocom/home
# setup files that only live on /workspace (egodl.py, manifest.txt, nvfetch.py); retry, the sshfs can stall
for i in 1 2 3 4 5; do cp /workspace/ego_asd/setup/egodl.py /workspace/ego_asd/setup/manifest.txt /workspace/ego_asd/setup/nvfetch.py /scratch/xpt/setup/ && break; sleep 30; done
cp $C/setup/*.sh /scratch/xpt/setup/
cp /scratch/xpt/setup/egodl.py /scratch/egocom/bin/; cp /scratch/xpt/setup/manifest.txt /scratch/egocom/
log "start (setup files: $(ls /scratch/xpt/setup | tr '\n' ' '))"
if ! grep -q ' DONE ' /scratch/egocom/STATUS 2>/dev/null; then
  (cd /scratch/egocom && env -i HOME=/scratch/egocom/home PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -I -u /scratch/egocom/bin/egodl.py >> /scratch/egocom/logs/egodl.log 2>&1 < /dev/null) &
  DL=$!
fi
if ! grep -q ENV_DONE /scratch/xpt/rebuild.log 2>/dev/null; then
  env -i S=/scratch/xpt/setup HOME=/scratch/xpt/home PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash /scratch/xpt/setup/rebuild_env.sh > /scratch/xpt/rebuild.log 2>&1 < /dev/null
fi
grep -q ENV_DONE /scratch/xpt/rebuild.log && log ENV_DONE || { log "ENV_FAIL (see /scratch/xpt/rebuild.log)"; exit 1; }
[ -d /scratch/ego_label/dolphin/.ok ] && grep -q AVSL_SETUP_DONE /scratch/ego_label/setup_avsl.log 2>/dev/null || \
  bash $C/setup/setup_avsl.sh > /scratch/ego_label/setup_avsl.log 2>&1 < /dev/null
log "$(grep -a 'IMPORTS_OK\|AVSL_SETUP' /scratch/ego_label/setup_avsl.log | tr '\n' ' ')"
[ -n "$DL" ] && wait $DL
log "download: $(cat /scratch/egocom/STATUS)"
grep -q ' DONE ' /scratch/egocom/STATUS || { log DOWNLOAD_FAIL; exit 1; }
log "batch start"
bash $C/labels/run_batch.sh 4 8 > /scratch/ego_label/batch_run.log 2>&1 < /dev/null
log "batch end: $(cat /scratch/ego_label/batch/STATUS)"
log DEPLOY_END
