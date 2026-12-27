#!/bin/bash
# 12-26 AVTracker re-run on m3: model weights (Qwen3-VL-8B, Whisper-large-v3-turbo, ECAPA via hf-mirror; SAM3 HF-format from ModelScope mirror of facebook/sam3)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh >/dev/null 2>&1
W=$R/avtracker_m3/weights; mkdir -p $W; cd $W
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0
dl() { repo=$1; dir=$2; shift 2
  for i in 1 2 3 4 5; do
    python - "$repo" "$dir" "$@" <<'PY' && break
import sys
from huggingface_hub import snapshot_download
repo, d, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
p = snapshot_download(repo, local_dir=d, allow_patterns=pats or None, max_workers=8)
print('DL_OK', repo, p, flush=True)
PY
    sleep 20
  done; }
dl speechbrain/spkrec-ecapa-voxceleb $W/spkrec-ecapa-voxceleb &
dl openai/whisper-large-v3-turbo $W/whisper-large-v3-turbo "*.json" "*.safetensors" "*.txt" &
# SAM3 from ModelScope (HF-format model.safetensors; skip the Meta sam3.pt)
( mkdir -p $W/sam3; cd $W/sam3
  files=$(curl -s -m 60 "https://www.modelscope.cn/api/v1/models/facebook/sam3/repo/files?Recursive=true" | python -c "import json,sys; d=json.load(sys.stdin); print(' '.join(f['Path'] for f in d['Data']['Files'] if f['Type']=='blob' and f['Path']!='sam3.pt'))")
  echo "SAM3 files: $files"
  for f in $files; do
    for i in 1 2 3 4 5; do curl -sL -C - -m 3600 --retry 3 -o "$f" "https://www.modelscope.cn/models/facebook/sam3/resolve/master/$f" && break; sleep 10; done
  done
  curl -s -m 60 "https://www.modelscope.cn/api/v1/models/facebook/sam3/repo/files?Recursive=true" | python -c "
import json,sys,hashlib,os
d=json.load(sys.stdin)
for f in d['Data']['Files']:
    if f['Type']!='blob' or f['Path']=='sam3.pt': continue
    p=f['Path']; ok=os.path.exists(p) and os.path.getsize(p)==f['Size']
    if ok and f.get('Sha256') and f['Size']<5e9:
        h=hashlib.sha256(open(p,'rb').read()).hexdigest(); ok = h==f['Sha256']
    print('SAM3_FILE', p, f['Size'], 'OK' if ok else 'BAD')
"; echo SAM3_DL_DONE ) &
dl Qwen/Qwen3-VL-8B-Instruct $W/Qwen3-VL-8B-Instruct &
wait
du -sh $W/*; echo ALL_DL_DONE
