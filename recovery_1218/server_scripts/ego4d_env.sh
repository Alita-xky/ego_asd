# Ego4D AV in the avsl format (source me): data under $R/ego4d
R=/home/ma-user/modelarts/user-job-dir/ego_asd; . $R/zhao_env.sh; E=$R/ego4d
export E4D=$E AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out AVSL_K=8
export EGO_MODELS=$R/models DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1 ZHAO_DIR=$R/third_party/zhao
cd $R/code
