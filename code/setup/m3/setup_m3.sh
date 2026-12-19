#!/bin/bash
# 2026-12-19 environment on huawei-modelarts3 (8x 910B2, aarch64, CANN 9.1), after huawei-modelarts2 was lost.
# 记什么: venv on top of the existing conda env vLLM (torch 2.10.0 + torch_npu 2.10.0.post4; the env itself is not changed),
#         our extra packages pinned so torch/numpy stay as they are, transformers 4.46.3 as on the old box,
#         model weights: InsightFace buffalo_l (SCRFD + ArcFace), OpenAI Whisper large-v3.pt, DOLPHIN and WavLM-SV from HF.
#         Third-party code (Zhao, DOLPHIN, Light-ASD, GateFusion, EgoCom repo) is rsynced from the Mac at the old commits
#         (code/setup/EXTERNAL.md) before this script runs.
# 怎么用: (setsid nohup bash $R/code/setup/m3/setup_m3.sh > $R/setup_m3.log 2>&1 < /dev/null &)   -> ends with SETUP_DONE / SETUP_FAIL
set -x
R=/home/ma-user/modelarts/user-job-dir/ego_asd
BASE=/home/ma-user/miniconda3/envs/vLLM
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
export no_proxy="127.0.0.1,localhost,172.16.*,obs.cn-southwest-2.myhuaweicloud.com,iam.cn-southwest-2.huaweicloud.com,pip.modelarts.private.com,.myhuaweicloud.com"
export HF_HOME=$R/hf
fetch() { for i in $(seq 1 20); do curl -sL -C - --speed-limit 200000 --speed-time 60 -m 3600 -o "$2" "$1" && [ -s "$2" ] && return 0; sleep 5; done; return 1; }
fail=0

# 1 venv
[ -x $R/venv/bin/python ] || $BASE/bin/python -m venv --system-site-packages $R/venv
. $R/venv/bin/activate
$BASE/bin/pip freeze | grep -v ' @ ' | grep -viE '^(transformers|tokenizers|huggingface.hub|safetensors)=' > $R/base_constraints.txt
PKGS="onnx onnx2torch opencv-python-headless soundfile scipy python_speech_features scikit-learn pandas tqdm transformers==4.46.3 \
  einops beartype vector_quantize_pytorch taylor_series_linear_attention huggingface_hub safetensors imageio-ffmpeg \
  pyannote.core pyannote.metrics pyyaml"
pip install -q --timeout 30 --retries 10 -c $R/base_constraints.txt $PKGS || \
  pip install -q --timeout 30 --retries 10 -i https://pypi.tuna.tsinghua.edu.cn/simple -c $R/base_constraints.txt $PKGS || { echo PIP_FAIL; fail=1; }

# 2 model weights
mkdir -p $R/models/gatefusion; cd $R/models
if [ ! -s w600k_r50.onnx ]; then
  fetch https://gh-proxy.com/https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip buffalo_l.zip
  python -c "import zipfile;z=zipfile.ZipFile('buffalo_l.zip');[open(n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith(('det_10g.onnx','w600k_r50.onnx'))]"
fi
[ "$(stat -c %s det_10g.onnx)" = 16923827 ] && [ "$(stat -c %s w600k_r50.onnx)" = 174383860 ] && echo MODELS_OK || { echo MODELS_BAD; fail=1; }
W=gatefusion/large-v3.pt
[ -s $W ] || fetch https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt $W
[ "$(sha256sum $W | cut -c1-64)" = e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb ] && echo WHISPER_OK || { echo WHISPER_BAD; fail=1; }
python -c "
from huggingface_hub import snapshot_download as s
for r in ('JusperLee/Dolphin', 'microsoft/wavlm-base-plus-sv'): print('HF', r, s(r))" || { echo HF_FAIL; fail=1; }

# 3 checks: NPU ops in the venv, imports of every stage
. /usr/local/Ascend/ascend-toolkit/set_env.sh > /dev/null 2>&1
export ASCEND_RT_VISIBLE_DEVICES=7
python -c "
import torch, torch_npu, onnx2torch, cv2, transformers, soundfile, sklearn, pyannote.metrics, python_speech_features, imageio_ffmpeg
torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
x = torch.randn(512, 512); c = torch.nn.Conv2d(3, 8, 3)
y = (x.npu() @ x.npu()).cpu(); z = c.npu()(torch.ones(1, 3, 16, 16).npu()).cpu()
print('NPU_OK', torch.__version__, torch_npu.__version__, transformers.__version__, float((y - x @ x).abs().max()), tuple(z.shape))" 2>&1 | grep -v -i warn | tail -n 3
cd $R/code && PYTHONPATH=$R/code ZHAO_DIR=$R/third_party/zhao HF_HUB_OFFLINE=1 python -c "
import sys; sys.path.insert(0, '$R/third_party/dolphin')
import avsl.models, avsl.perception, avsl.temporal, avsl.stream, avsl.memory, labels.faces
from look2hear.models.dolphin import Dolphin
m = Dolphin.from_pretrained('JusperLee/Dolphin'); print('IMPORTS_OK dolphin params', sum(p.numel() for p in m.parameters()))" 2>&1 | grep -v -i warn | tail -n 3
python -c "
from transformers import WavLMForXVector; import os; os.environ['HF_HUB_OFFLINE'] = '1'
m = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv'); print('WAVLM_OK', sum(p.numel() for p in m.parameters()))" 2>&1 | grep -v -i warn | tail -n 2
[ $fail = 0 ] && echo SETUP_DONE || echo SETUP_FAIL
