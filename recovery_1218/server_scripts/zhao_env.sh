# Environment for every ego_asd step (source me). 12-19: huawei-modelarts3 version (venv on conda env vLLM, torch 2.10 + torch_npu, CANN 9.1).
# The box reaches the internet only through the ModelArts proxy; non-interactive ssh does not load ~/.bashrc, so it is set here.
R=/home/ma-user/modelarts/user-job-dir/ego_asd
. $R/venv/bin/activate; . /usr/local/Ascend/ascend-toolkit/set_env.sh > /dev/null 2>&1
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
export no_proxy="127.0.0.1,localhost,172.16.*,obs.cn-southwest-2.myhuaweicloud.com,iam.cn-southwest-2.huaweicloud.com,pip.modelarts.private.com,.myhuaweicloud.com"
export PYTHONPATH=$R/code ZHAO_DIR=$R/third_party/zhao AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta EGO_ROOT=$R/egocom OMP_NUM_THREADS=4
export PYTHONWARNINGS="ignore::UserWarning"
cd $R/code
