#!/bin/bash
# One-shot rebuild of the PyTorch-on-Kunlun-P800 env (xpytorch) on a fresh lease.
# 记什么: everything that made torch 2.5.1+cu118 run on the XPU on 2026-11-19.
# 怎么用: bash /workspace/ego_asd/setup/rebuild_env.sh > /scratch/xpt/rebuild.log 2>&1   (ends with ENV_DONE or ENV_FAIL)
set -x
S=${S:-/workspace/ego_asd/setup}   # pass S=/scratch/xpt/setup to run from a /scratch copy (/workspace can hang)
export HOME=/scratch/xpt/home TMPDIR=/scratch/xpt/tmp XDG_CACHE_HOME=/scratch/.cache
mkdir -p /scratch/xpt/home /scratch/xpt/tmp /scratch/xpt/whl /scratch/pylibs /scratch/envs /scratch/models
V=/scratch/envs/xpt; U=/scratch/xpt/unpack
AL=https://mirrors.aliyun.com/pypi/simple/; BF=https://mirrors.bfsu.edu.cn/pypi/web/simple/
fetch() {  # fetch URL OUT : resumable, stall-aware
  for i in $(seq 1 40); do
    curl -sL -C - --speed-limit 200000 --speed-time 20 -m 1200 -o "$2" "$1" && return 0; sleep 3
  done; return 1; }
cd /scratch/xpt
# 1 Kunlun xpytorch package (xcudart + xmlir + plugins)
fetch https://baidu-kunlun-public.su.bcebos.com/baidu-kunlun-share/20260428/torch25/xpytorch-cp310-torch251-ubuntu2004-x64.run xpytorch.run
bash xpytorch.run --noexec --target $U > /dev/null
# 2 virtualenv (no ensurepip on the image)
python3 -m pip install -q --target /scratch/pylibs -i $AL virtualenv
[ -x $V/bin/python ] || PYTHONPATH=/scratch/pylibs python3 -m virtualenv -q $V
. $V/bin/activate
# 3 torch + torchvision cu118 wheels (aliyun mirror, resumable)
cd /scratch/xpt/whl
fetch https://mirrors.aliyun.com/pytorch-wheels/cu118/torch-2.5.1%2Bcu118-cp310-cp310-linux_x86_64.whl torch-2.5.1+cu118-cp310-cp310-linux_x86_64.whl
fetch https://mirrors.aliyun.com/pytorch-wheels/cu118/torchvision-0.20.1%2Bcu118-cp310-cp310-linux_x86_64.whl torchvision-0.20.1+cu118-cp310-cp310-linux_x86_64.whl
pip install -q --no-deps ./torch-2.5.1+cu118-*.whl ./torchvision-0.20.1+cu118-*.whl
# 4 nvidia-*-cu11 runtime libs (needed at import; compute goes to the XPU), fastest mirror + resume
python3 $S/nvfetch.py
pip install -q --no-deps /scratch/xpt/whl/nvidia_*.whl
# 5 python deps (torch, xpytorch plugins, labelling tools)
pip install -q --timeout 20 --retries 30 -i $AL "setuptools<70" wheel numpy==1.26.4 sympy==1.13.1 networkx jinja2 fsspec filelock \
  typing-extensions pillow pyyaml regex tabulate pandas h5py==3.11.0 prettytable==3.11.0 openpyxl func_timeout packaging psutil \
  colorama hyperparameter==0.5.12 onnx onnxruntime scipy soundfile opencv-python-headless python_speech_features imageio-ffmpeg \
  scikit-learn tqdm
pip install -q --no-deps -i $AL onnx2torch
# 6 xcudart runtime + plugin wheels (setup.sh of the .run, minus dpkg admin dir)
dpkg-deb -x $U/xcudart_package.deb $V
ln -sf /usr/lib/x86_64-linux-gnu/libpython3.10.so.1.0 $V/xcudart/lib/libpython3.so
cd $U
for w in torch_plugin-0.1.0.tar.gz transformer_engine-*.whl flash_attn-*.whl apex-*.whl xformers-*.whl xmlir-*.whl benchflow-*.whl torch_xray-*.whl hydrax-*.whl; do
  pip install -q --force-reinstall --no-deps $w || echo "WHEEL_FAIL $w"; done
echo 'export LD_LIBRARY_PATH=/scratch/envs/xpt/xcudart/lib:${LD_LIBRARY_PATH}' > $V/xpu_env.sh
. $V/xpu_env.sh
XFLAGS --reset
# 7 labelling models: InsightFace buffalo_l (SCRFD-10G det, ArcFace R50) + Light-ASD
cd /scratch/models
# hf-mirror rate-limits (returned 317-byte files on 11-20); the insightface GitHub release via gh-proxy works
fetch https://cdn.gh-proxy.com/https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip buffalo_l.zip
python3 -c "import zipfile;z=zipfile.ZipFile('buffalo_l.zip');[open(n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith(('det_10g.onnx','w600k_r50.onnx'))]"
[ $(stat -c %s det_10g.onnx) -eq 16923827 ] && [ $(stat -c %s w600k_r50.onnx) -eq 174383860 ] && echo MODELS_OK || echo MODELS_BAD
fetch https://cdn.gh-proxy.com/https://github.com/Junhua-Liao/Light-ASD/archive/refs/heads/main.tar.gz lightasd.tgz || \
  fetch https://codeload.github.com/Junhua-Liao/Light-ASD/tar.gz/refs/heads/main lightasd.tgz
tar xzf lightasd.tgz && ls -d /scratch/models/Light-ASD*
ls -la /scratch/models
python -c "import torch;x=torch.randn(512,512,device='cuda');print('IMPORT_OK',torch.__version__,torch.cuda.is_available(),float((x@x).sum().cpu()))" 2>&1 | grep -v SYMBOL | tail -3 \
  && echo ENV_DONE || echo ENV_FAIL
