# 12-16: once the 33 parts are down and size-checked, stream-extract only Main/Video_Compressed/Session_{1,2,3} into easycom/data,
# then rebuild the 1 fps frames AVTracker saw ($R/avtracker/ec_data, avsl.ec_avtrack_data) for the pixel-level evaluation
R=/home/ma-user/modelarts/user-job-dir/ego_asd; cd $R/easycom/parts_1216
until grep -q DL_DONE dl.log; do sleep 60; done
bad=$(grep "EasyComDataset" dl.log | awk '$3 != $5 || $3 == ""' | wc -l); good=$(grep "EasyComDataset" dl.log | awk '$3 == $5 && $3 != ""' | wc -l)
echo "$(date +%H:%M) parts ok $good bad $bad"
[ "$good" = 33 ] || { echo AFTER_DL_FAILED; exit 1; }
D="gzip -dc"; command -v pigz >/dev/null && D="pigz -dc"
cat $(ls EasyComDataset.tar.gz.0* | sort) | $D | tar xf - -C $R/easycom/data --wildcards "Main/Video_Compressed/Session_1/*" "Main/Video_Compressed/Session_2/*" "Main/Video_Compressed/Session_3/*" && echo "$(date +%H:%M) EXTRACT_DONE" || echo EXTRACT_FAILED
du -sh $R/easycom/data/Main/Video_Compressed/Session_* 2>/dev/null
. $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
which ffmpeg; rm -rf $R/avtracker/ec_data
python -m avsl.ec_avtrack_data --sessions 1,2,3 --out $R/avtracker/ec_data > $R/avtracker/ec_data_1216.log 2>&1 && echo "$(date +%H:%M) FRAMES_DONE" || echo FRAMES_FAILED
grep "VIEW\|DONE" $R/avtracker/ec_data_1216.log; echo "expected: EC_S01_R0 780 / EC_S01_R1 608 / EC_S02_R0 420 / EC_S02_R1 1121 / EC_S03_R0 1680"
