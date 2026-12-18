# 12-16: after FRAMES_DONE (easycom/parts_1216/after_dl.log): SAM3 'person' labels on the EasyCom 1 fps frames (avsl.ec_sam3,
# MSVG sam3_venv, the card given as $1, 4 shards on it), then the mask-mode AVTrack-protocol evaluation (avsl.ec_pixel_eval --mode mask).
# usage: bash sam3_chain.sh 4        log: $R/ec/sam3/chain.log, shard logs $R/ec/sam3/shard_*.log, result $R/ec/pixeleval/mask.log + mask_*.json
R=/home/ma-user/modelarts/user-job-dir/ego_asd; M=/home/ma-user/modelarts/user-job-dir/MSVG; card=${1:-4}; n=4
until grep -q "FRAMES_DONE\|FRAMES_FAILED\|AFTER_DL_FAILED\|EXTRACT_FAILED" $R/easycom/parts_1216/after_dl.log 2>/dev/null; do sleep 60; done
grep -q FRAMES_DONE $R/easycom/parts_1216/after_dl.log || { echo SAM3_CHAIN_ABORT; exit 1; }
nf=$(find $R/avtracker/ec_data/Images -name "frame_*.jpg" | wc -l); echo "$(date +%H:%M) frames $nf (4609 expected)"
cd $R/code; mkdir -p $R/ec/sam3
for s in $(seq 0 $((n - 1))); do
  SAM3_ROOT=$M nohup $M/envs/sam3_venv/bin/python -u -m avsl.ec_sam3 --images $R/avtracker/ec_data/Images --out $R/ec/sam3 --shard $s --nshards $n --device npu:$card > $R/ec/sam3/shard_$s.log 2>&1 &
  sleep 20
done; wait
done=$(grep -l EC_SAM3_SHARD_DONE $R/ec/sam3/shard_*.log | wc -l); echo "$(date +%H:%M) sam3 shards done $done / $n"
grep "EC_SAM3_SHARD_DONE" $R/ec/sam3/shard_*.log
[ "$done" = "$n" ] || { echo SAM3_FAILED; exit 1; }
echo "sam3 label pngs $(find $R/ec/sam3 -name "frame_*.png" | wc -l) (frames $nf)"
. $R/zhao_env.sh
MPLBACKEND=Agg PYTHONPATH=$R/pylib/trackeval:$PYTHONPATH python -m avsl.ec_pixel_eval --mode mask --out $R/ec/pixeleval --methods gt,run:ours:$R/ident/v1206/FULL_easycom9_tracks.json,avtracker:avtracker:$R/avtracker/out_ec,run:talknet_ft:$R/ident/tracks/ASD_talknet_ft_joint_easycom9_tracks.json,run:lightasd_ft:$R/ident/tracks/ASD_lightasd_ft_joint_easycom9_tracks.json,run:loconet:$R/ident/tracks/ASD_loconet_ava_easycom9_tracks.json > $R/ec/pixeleval/mask.log 2>&1 && echo "$(date +%H:%M) MASK_EVAL_DONE" || echo MASK_EVAL_FAILED
grep -v "Warning\|warn\|Evaluating\|^\s*$" $R/ec/pixeleval/mask.log | tail -40
