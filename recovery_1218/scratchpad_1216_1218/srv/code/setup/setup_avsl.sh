#!/bin/bash
# Set up the speaker-localization framework on the node, next to the labelling env (which must not change).
# 记什么: Zhao + DOLPHIN code (GitHub via gh-proxy) in /scratch/ego_label/{zhao,dolphin}; python deps added to the xpt
# env under a constraints file that pins every already-installed package; DOLPHIN weights via hf-mirror into /scratch/hf.
# 怎么用: bash setup_avsl.sh > /scratch/ego_label/setup_avsl.log 2>&1   (ends with AVSL_SETUP_DONE or AVSL_SETUP_FAIL)
set -x
export HOME=/scratch/xpt/home TMPDIR=/scratch/xpt/tmp HF_HOME=/scratch/hf HF_ENDPOINT=https://hf-mirror.com
. /scratch/envs/xpt/bin/activate; . /scratch/envs/xpt/xpu_env.sh
cd /scratch/ego_label
fetch() { for i in $(seq 1 20); do curl -sL -C - --speed-limit 50000 --speed-time 20 -m 600 -o "$2" "$1" && [ -s "$2" ] && return 0; sleep 3; done; return 1; }
for r in zhao:KawhiZhao/Egocentric-Audio-Visual-Speaker-Localization dolphin:JusperLee/Dolphin; do
  d=${r%%:*}; u=${r#*:}
  [ -d $d/.ok ] || { fetch https://cdn.gh-proxy.com/https://github.com/$u/archive/refs/heads/main.tar.gz $d.tgz && mkdir -p $d && tar xzf $d.tgz -C $d --strip-components=1 && mkdir -p $d/.ok; }
done
pip freeze | grep -v ' @ ' > avsl_constraints.txt
pip install -q --timeout 20 --retries 20 -i https://mirrors.aliyun.com/pypi/simple/ -c avsl_constraints.txt \
  transformers==4.46.3 einops beartype vector_quantize_pytorch taylor_series_linear_attention huggingface_hub safetensors \
  || echo PIP_FAIL
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ('config.json', 'model.safetensors'):
    print('HF', f, hf_hub_download('JusperLee/Dolphin', f))
PY
cd /scratch/ego_label/code && PYTHONPATH=/scratch/ego_label/code ZHAO_DIR=/scratch/ego_label/zhao python - <<'PY' 2>&1 | grep -v -i warn | tail -5
import torch, sys
sys.path.insert(0, '/scratch/ego_label/dolphin')
import transformers, avsl.models as M
from look2hear.models.dolphin import Dolphin
m = Dolphin.from_pretrained('JusperLee/Dolphin')
print('IMPORTS_OK torch', torch.__version__, 'transformers', transformers.__version__, 'dolphin params', sum(p.numel() for p in m.parameters()))
PY
[ -f /scratch/hf/hub/models--JusperLee--Dolphin/snapshots/*/model.safetensors ] && echo AVSL_SETUP_DONE || echo AVSL_SETUP_FAIL
