#!/bin/bash
# 12-26 AVTracker venv on m3: own venv over the conda vLLM env (torch 2.10 + torch_npu from there, untouched),
# transformers / accelerate / speechbrain / hydra pinned to AVTrack's uv.lock versions inside the venv only.
set -x
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/avtracker_m3; cd $A
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
export no_proxy="127.0.0.1,localhost,172.16.*,obs.cn-southwest-2.myhuaweicloud.com,iam.cn-southwest-2.huaweicloud.com,pip.modelarts.private.com,.myhuaweicloud.com,repo.huaweicloud.com"
PY=/home/ma-user/miniconda3/envs/vLLM/bin/python
$PY -c "import torch, torchaudio, torchvision, numpy, scipy; open('constraints.txt','w').write('torch==%s\ntorchaudio==%s\ntorchvision==%s\nnumpy==%s\nscipy==%s\n' % (torch.__version__.split('+')[0], torchaudio.__version__.split('+')[0], torchvision.__version__.split('+')[0], numpy.__version__, scipy.__version__))"
cat constraints.txt
$PY -m venv --system-site-packages venv
. venv/bin/activate
# one combined pip call hits a resolver conflict (trackeval pins); installed in steps (what was actually run 12-26):
pip install -q -c constraints.txt "transformers==5.8.1" "accelerate==1.13.0" "huggingface-hub==1.14.0" "tokenizers==0.22.2"
pip install -q -c constraints.txt "speechbrain==1.1.0"
pip install -q -c constraints.txt "hydra-core==1.3.2" "omegaconf==2.3.0" python-dotenv
pip install -q --no-deps trackeval==1.3.0
pip install -q -c constraints.txt addict simplejson sortedcontainers   # lets modelscope import partly; separator import made optional anyway
# torchcodec: no wheel for torch 2.10 on aarch64 -> AVTrack io.py patched to soundfile (patch_avt_m3.py (6))
# ECAPA: HF_HOME=$A/hf HF_ENDPOINT=https://hf-mirror.com python -c "from huggingface_hub import snapshot_download; snapshot_download('speechbrain/spkrec-ecapa-voxceleb')"
python -c "import transformers as t; print('TF', t.__version__, [hasattr(t, n) for n in ['Sam3VideoModel','Qwen3VLForConditionalGeneration']])"
python -c "import torch, torch_npu, torchaudio; print('torch', torch.__version__, torch.__file__, 'npu', torch.npu.is_available(), torch.npu.device_count())"
python -c "import hydra, omegaconf, speechbrain, trackeval; print('deps ok', speechbrain.__version__)"
python -c "import torchcodec; print('torchcodec', torchcodec.__version__)" || echo NO_TORCHCODEC
pip freeze > venv_freeze.txt
echo VENV_DONE
