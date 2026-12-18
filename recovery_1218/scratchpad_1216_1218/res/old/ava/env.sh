# AVA in the avsl format (source me): data under $R/ava
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh; A=$R/ava
export AVA=$A AVSL_CACHE=$A/avsl_cache EGO_ROOT=$A/root EGO_META=$A/meta EGO_OUT=$A/labels_out EGO_WORK=$A/labels_out AVSL_K=8
export EGO_MODELS=$R/models DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1 ZHAO_DIR=$R/third_party/zhao
cd $R/code
