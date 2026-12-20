#!/bin/bash
# 12-21 audio-only baseline DiariZen on m3, run + score (CPU only). Waits for diarizen_install_m3.sh (INSTALL_DONE), runs
# audio_only/diarize.py in NP parts (default settings, no oracle speaker count), then scores with audio_only/score_audio_only.py
# = exactly our scorers (window DER via avsl.ident.score_view; Ego4D official-style per-clip DER).
# usage: bash diarizen_run_m3.sh [nparts=20]   (log lines "diarizen ..." in $R/pipeline.log)
NP=${1:-20}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/audio_only; P=$R/pipeline.log; mkdir -p $A/logs
say() { echo "$(date +%m-%d_%H:%M) diarizen: $*" >> $P; }
while ! grep -q "^INSTALL_DONE" $A/install.log; do
  pgrep -f "diarizen_install_m3.sh" > /dev/null || { say "FAIL install $(tail -1 $A/install.log | cut -c1-150)"; exit 1; }; sleep 60; done
say "install ok, run $NP parts"
M=BUT-FIT/diarizen-wavlm-large-s80-md-v2
for i in $(seq 0 $((NP - 1))); do
  ( . $A/venv/bin/activate; HF_HOME=$A/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 python $R/code/audio_only/diarize.py --model $M --tag diarizen_v2 --part $i --nparts $NP --threads 6 > $A/logs/diar_$i.log 2>&1 ) &
done
wait
n=$(ls $A/out/diarizen_v2/*/*.rttm 2>/dev/null | wc -l); say "rttm $n of 81"
[ "$n" -eq 81 ] || { say "FAIL rttm count $n"; exit 1; }
( . $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; python3 audio_only/score_audio_only.py --tag diarizen_v2 > $A/logs/score.log 2>&1 )
grep AUDIO_ONLY $A/logs/score.log | while read l; do say "$l"; done; say end
