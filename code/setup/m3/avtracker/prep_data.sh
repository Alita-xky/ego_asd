#!/bin/bash
# 12-26: EasyCom test (5 views) + EgoCom test (26 views) in AVTrack's input layout, same scripts as the old run
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/avtracker_m3; . $R/zhao_env.sh >/dev/null 2>&1
( AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 python -m avsl.ec_avtrack_data --sessions 1,2,3 --out $A/ec_data > $A/logs/ec_data.log 2>&1; echo "EC rc $?" ) &
( python -m avsl.avtrack_ego_data --src egocom --out $A/egocom_data --jobs 6 > $A/logs/egocom_data.log 2>&1; echo "EGOCOM rc $?" ) &
wait; echo PREP_DONE
