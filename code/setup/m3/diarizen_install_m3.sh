#!/bin/bash
# 12-21 audio-only baseline DiariZen on m3 (CPU only), install step. Same recipe as the 12-08/09 run on the old box:
# own python 3.11 env, DiariZen repo + its pyannote-audio fork, torch 2.5.1 CPU (2.1.1 crashed on aarch64 oneDNN matmul),
# model BUT-FIT/diarizen-wavlm-large-s80-md-v2 into $A/hf. usage: bash diarizen_install_m3.sh  (log $A/install.log)
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/audio_only; mkdir -p $A; cd $A
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
export no_proxy="127.0.0.1,localhost,172.16.*,obs.cn-southwest-2.myhuaweicloud.com,iam.cn-southwest-2.huaweicloud.com,pip.modelarts.private.com,.myhuaweicloud.com"
set -x
[ -d $A/py311 ] || /home/ma-user/miniconda3/bin/conda create -y -p $A/py311 python=3.11 || exit 1
[ -d $A/DiariZen ] || git clone --recursive https://github.com/BUTSpeechFIT/DiariZen.git $A/DiariZen || exit 1
( cd $A/DiariZen && git log -1 --format='%H %cd' && git submodule status )
[ -d $A/venv ] || $A/py311/bin/python3 -m venv $A/venv
. $A/venv/bin/activate
pip install -U pip wheel setuptools
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu || pip install torch==2.5.1 torchaudio==2.5.1
grep -v -E "^torch|onnxruntime-gpu|jupyterlab|pre-commit|pesq|pystoi|openpyxl|tensorboard|thop|matplotlib" $A/DiariZen/requirements.txt > $A/req_trim.txt
# keep DiariZen's pins but with torch / torchaudio 2.5.1 (12-21: dropping the pin let pip pull torch 2.16, whose torchaudio
# has no AudioMetaData -> the bundled pyannote fails to import)
sed -E 's/^torch==.*/torch==2.5.1/; s/^torchaudio==.*/torchaudio==2.5.1/; /^torchvision==/d' $A/DiariZen/constraints.txt > $A/constraints_trim.txt
pip install -r $A/req_trim.txt -c $A/constraints_trim.txt
( cd $A/DiariZen && pip install -e . -c $A/constraints_trim.txt )
( cd $A/DiariZen/pyannote-audio && pip install -e . -c $A/constraints_trim.txt )
python -c "import torch, diarizen, pyannote.audio; print('IMPORT_OK', torch.__version__)" || exit 1
HF_HOME=$A/hf python -c "from huggingface_hub import snapshot_download as s; print(s('BUT-FIT/diarizen-wavlm-large-s80-md-v2'))" || exit 1
echo INSTALL_DONE
