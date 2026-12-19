#!/bin/bash
# 12-19: our packages in $R/venv (on top of conda env vLLM). Only torch / torch_npu / numpy / scipy are pinned to the env's
# versions; pinning the whole env (pip freeze) made the resolver backtrack for >8 min (the env's opencv 5.0 needs numpy 2
# while the env and our code use numpy 1.26). opencv 4.10 and pyannote 5.0 / 3.2.1 are put in the venv instead.
# 怎么用: (setsid nohup bash $R/code/setup/m3/pip_m3.sh > $R/pip_m3.log 2>&1 < /dev/null &)  -> PIP_DONE / PIP_FAIL
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/venv/bin/activate
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
/home/ma-user/miniconda3/envs/vLLM/bin/pip freeze | grep -iE '^(torch|torch[_-]npu|torchvision|torchaudio|numpy|scipy)==' > $R/min_constraints.txt
cat $R/min_constraints.txt
P="pip install --timeout 30 --retries 10 -c $R/min_constraints.txt --only-binary=onnx,opencv-python-headless,scikit-learn,soundfile,tokenizers,safetensors,matplotlib,pandas"
$P onnx==1.17.0 opencv-python-headless==4.10.0.84 soundfile python_speech_features scikit-learn pandas tqdm transformers==4.46.3 \
   einops beartype huggingface_hub safetensors imageio-ffmpeg pyyaml onnx2torch && \
$P vector_quantize_pytorch taylor_series_linear_attention && \
$P pyannote.core==5.0.0 pyannote.metrics==3.2.1 && echo PIP_DONE || echo PIP_FAIL
pip check 2>&1 | head -n 20
python -c "import numpy, cv2, onnx, onnx2torch, soundfile, sklearn, transformers, pyannote.metrics, python_speech_features, imageio_ffmpeg, vector_quantize_pytorch, taylor_series_linear_attention, torch; print('VERS numpy', numpy.__version__, 'cv2', cv2.__version__, 'onnx', onnx.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"
