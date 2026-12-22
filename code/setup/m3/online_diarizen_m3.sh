#!/bin/bash
# 12-22 online "DiariZen + TalkNet" row (user: "补在线DiariZen+TalkNet这一行"). CPU only.
# 1 EgoCom val wavs (to set the one new setting, delta_new, as our thresholds are set: on EgoCom val)
# 2 audio_only/diarizen_online.py seg on test (81 wavs) + EgoCom val, NP parts (DiariZen venv)
# 3 delta_new sweep on EgoCom val (window DER, the main-table scorer) -> pick the lowest
# 4 test RTTMs with that delta -> score (tag diarizen_on, all three datasets)
# 5 combo with the online map (ao_asd_combo.py --online 1) on the TalkNet same-chain export -> COMBO + TRACKEVAL lines
# usage: bash online_diarizen_m3.sh [NP=24]   (log lines "dz_online: ..." in $R/pipeline.log)
NP=${1:-24}; R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/audio_only; P=$R/pipeline.log; G=$R/ec/trackgt; TE=$R/ec/trackeval
say() { echo "$(date +%m-%d_%H:%M) dz_online: $*" >> $P; }
mkdir -p $A/logs_on; rm -rf $A/wav_smoke $A/online/smoke $A/online/smoke_out
cd $R/code
( . $R/zhao_env.sh >/dev/null 2>&1; python3 audio_only/export_wav.py val egocom > $A/logs_on/export_val.log 2>&1 )
nval=$(ls $A/wav_val/egocom/*.wav 2>/dev/null | wc -l); say "val wavs $nval ($(grep WAV $A/logs_on/export_val.log))"
[ "$nval" -gt 0 ] || { say "FAIL no val wavs"; exit 1; }
say "seg start, $NP parts"
for i in $(seq 0 $((NP - 1))); do
  ( . $A/venv/bin/activate; cd $A; HF_HOME=$A/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 python $R/code/audio_only/diarizen_online.py seg --split test,val --part $i --nparts $NP --threads 6 > $A/logs_on/seg_$i.log 2>&1 ) &
done
wait
nt=$(ls $A/online/test/*/*.npz 2>/dev/null | wc -l); nv=$(ls $A/online/val/egocom/*.npz 2>/dev/null | wc -l)
say "seg done: test $nt of 81, val $nv of $nval"
[ "$nt" -eq 81 ] && [ "$nv" -eq "$nval" ] || { say "FAIL seg counts; $(grep -l Traceback $A/logs_on/seg_*.log | head -3)"; exit 1; }
. $R/zhao_env.sh >/dev/null 2>&1
best=""; bder=9
for dl in 0.5 0.6 0.7 0.8 0.9 1.0 1.1; do
  python3 audio_only/diarizen_online.py clus --split val --srcs egocom --delta $dl --out $A/online/val_out/d$dl > /dev/null 2>&1
  line=$(python3 audio_only/score_audio_only.py --tag dzon_val_d$dl --split val --srcs egocom --root $A/online/val_out/d$dl 2>&1 | grep AUDIO_ONLY)
  say "val delta $dl $line"
  der=$(echo "$line" | python3 -c "import sys,json; l=sys.stdin.read(); print(json.loads(l[l.index('{'):])['DER'])")
  if python3 -c "import sys; sys.exit(0 if $der < $bder else 1)"; then best=$dl; bder=$der; fi
done
say "chosen delta $best (EgoCom val DER $bder)"
python3 audio_only/diarizen_online.py clus --split test --delta $best --out $A/out/diarizen_on > $A/logs_on/clus_test.log 2>&1
python3 audio_only/score_audio_only.py --tag diarizen_on > $A/logs_on/score_test.log 2>&1
grep AUDIO_ONLY $A/logs_on/score_test.log | while read l; do say "$l"; done
( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
  python3 audio_only/ao_asd_combo.py --tag diarizen_on --online 1 --s1 $R/s1x/ASDC_talknet_ft_m3 --name combo_on_diarizen_talknet --out $R/ident/combo > $A/logs_on/combo.log 2>&1
  grep ^COMBO $A/logs_on/combo.log | while read l; do say "$l"; done
  for src in easycom9 egocom; do
    if [ $src = easycom9 ]; then gt=$G/easycom9_test_gt.json; else gt=$G/egocom_test_gt_v3.json; fi
    python3 -m avsl.track_eval --gt $gt --pred $R/ident/combo/combo_on_diarizen_talknet_${src}_tracks.json --thr 20 --out $TE/combo_on_diarizen_talknet_$src 2>&1 | grep TRACKEVAL | sed "s/^/combo_on /" >> $P
  done )
grep -q Traceback $A/logs_on/combo.log && say "FAIL combo $(tail -1 $A/logs_on/combo.log | cut -c1-150)"
say end
