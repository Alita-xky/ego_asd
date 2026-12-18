#!/bin/bash
# Set up labelling + speaker-localization framework on the Ascend box (huawei-modelarts2, 8x 910B2).
# 记什么: venv on top of the Pytorch-2.7.1 conda env (torch 2.7.1 + torch_npu; the conda env itself is not changed),
# models (InsightFace buffalo_l, Light-ASD), Zhao + DOLPHIN code, DOLPHIN weights, all under $R.
# 怎么用: bash setup_npu.sh > $R/setup_npu.log 2>&1   (ends with NPU_SETUP_DONE or NPU_SETUP_FAIL)
set -x
R=${R:-/home/ma-user/modelarts/user-job-dir/ego_asd}
BASE=/home/ma-user/miniconda3/envs/Pytorch-2.7.1
AL=https://mirrors.aliyun.com/pypi/simple/
export HF_HOME=$R/hf HF_ENDPOINT=https://hf-mirror.com
fetch() { for i in $(seq 1 20); do curl -sL -C - --speed-limit 50000 --speed-time 20 -m 1200 -o "$2" "$1" && [ -s "$2" ] && return 0; sleep 3; done; return 1; }
[ -x $R/venv/bin/python ] || $BASE/bin/python -m venv --system-site-packages $R/venv
. $R/venv/bin/activate
pip install -q --no-deps --force-reinstall /usr/local/Ascend/ascend-toolkit/latest/lib64/te-0.4.0-py3-none-any.whl   # system tbe symlink is broken
$BASE/bin/pip freeze | grep -v ' @ ' | grep -viE '^(transformers|tokenizers|huggingface.hub|safetensors)=' > $R/base_constraints.txt
pip install -q --timeout 20 --retries 20 -i $AL -c $R/base_constraints.txt onnx onnx2torch opencv-python-headless soundfile \
  scipy python_speech_features scikit-learn pandas tqdm transformers==4.46.3 einops beartype vector_quantize_pytorch \
  taylor_series_linear_attention huggingface_hub safetensors || echo PIP_FAIL
mkdir -p $R/models $R/third_party; cd $R/models
[ -s w600k_r50.onnx ] || { fetch https://cdn.gh-proxy.com/https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip buffalo_l.zip && \
  python -c "import zipfile;z=zipfile.ZipFile('buffalo_l.zip');[open(n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith(('det_10g.onnx','w600k_r50.onnx'))]"; }
[ $(stat -c %s det_10g.onnx) -eq 16923827 ] && [ $(stat -c %s w600k_r50.onnx) -eq 174383860 ] && echo MODELS_OK || echo MODELS_BAD
ls -d Light-ASD* 2>/dev/null || { fetch https://cdn.gh-proxy.com/https://github.com/Junhua-Liao/Light-ASD/archive/refs/heads/main.tar.gz lightasd.tgz && tar xzf lightasd.tgz; }
ls Light-ASD*/weight
cd $R/third_party
for r in zhao:KawhiZhao/Egocentric-Audio-Visual-Speaker-Localization dolphin:JusperLee/Dolphin; do
  d=${r%%:*}; u=${r#*:}
  [ -d $d/.ok ] || { fetch https://cdn.gh-proxy.com/https://github.com/$u/archive/refs/heads/main.tar.gz $d.tgz && mkdir -p $d && tar xzf $d.tgz -C $d --strip-components=1 && mkdir -p $d/.ok; }
done
python -c "from huggingface_hub import hf_hub_download as h; [print('HF', f, h('JusperLee/Dolphin', f)) for f in ('config.json', 'model.safetensors')]"
. /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
python -c "import torch, torch_npu, onnx2torch, cv2, transformers; x = torch.randn(512, 512).npu(); print('NPU_OK', torch.__version__, torch_npu.__version__, transformers.__version__, float((x @ x).sum().cpu()))" 2>&1 | tail -2
cd $R/code && PYTHONPATH=$R/code ZHAO_DIR=$R/third_party/zhao python -c "
import sys; sys.path.insert(0, '$R/third_party/dolphin')
import avsl.models as M; from look2hear.models.dolphin import Dolphin
m = Dolphin.from_pretrained('JusperLee/Dolphin'); print('IMPORTS_OK dolphin params', sum(p.numel() for p in m.parameters()))" 2>&1 | grep -v -i warn | tail -2
ls $R/hf/hub/models--JusperLee--Dolphin/snapshots/*/model.safetensors > /dev/null && echo NPU_SETUP_DONE || echo NPU_SETUP_FAIL
