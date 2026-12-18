R=/home/ma-user/modelarts/user-job-dir/ego_asd
. $R/venv/bin/activate; . /usr/local/Ascend/ascend-toolkit/set_env.sh > /dev/null 2>&1
export PYTHONPATH=$R/code ZHAO_DIR=$R/third_party/zhao AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta EGO_ROOT=$R/egocom OMP_NUM_THREADS=4
cd $R/code
