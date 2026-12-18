#!/bin/bash
# stop my AVA feature run (patterns live in this file so the ssh command line never matches)
pids=$(pgrep -f "ava/feats.sh|/feats.sh|avsl.dolphin_feats --split|avsl.whisper_feats --split")
echo "$pids" | wc -w; kill $pids 2>/dev/null; sleep 5; pgrep -f "avsl.dolphin_feats --split|avsl.whisper_feats --split" | wc -l
