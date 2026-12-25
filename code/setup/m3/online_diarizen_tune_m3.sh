#!/bin/bash
# 12-25 online DiariZen, step 2: tune its three clustering settings together on EgoCom val (diart tunes tau_active,
# rho_update, delta_new on dev; 12-22 run tuned delta only -> 0.7), then the test row + online combo, frozen.
# grid: rho {0.1,0.2,0.3,0.5} x tau (min active frames, 20 ms) {1,10,25} x delta {0.5..1.1} = 84, from the cached seg/emb;
# best was on the edge (rho 0.1, tau 25, delta 1.1) -> extended with rho {0.05,0.1} x tau {25,50} x delta {1.1..1.8}; best over all.
# log lines "dz_online2: ..." in $R/pipeline.log; test RTTMs $A/out/diarizen_on2, combo combo_on2_diarizen_talknet
R=/home/ma-user/modelarts/user-job-dir/ego_asd; A=$R/audio_only; P=$R/pipeline.log; G=$R/ec/trackgt; TE=$R/ec/trackeval; T=$A/online/tune
say() { echo "$(date +%m-%d_%H:%M) dz_online2: $*" >> $P; }
. $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; mkdir -p $T/logs
one() {  # rho tau delta
  local o=$T/r$1_t$2_d$3
  [ -s $T/logs/r$1_t$2_d$3.log ] && return   # already scored
  python3 audio_only/diarizen_online.py clus --split val --srcs egocom --rho $1 --tau $2 --delta $3 --out $o > /dev/null 2>&1
  python3 audio_only/score_audio_only.py --tag dzon_tune_r$1_t$2_d$3 --split val --srcs egocom --root $o 2>&1 | grep AUDIO_ONLY | sed "s/^/TUNE $1 $2 $3 /" > $T/logs/r$1_t$2_d$3.log
}
export -f one; export T
RHOS=${RHOS:-0.1 0.2 0.3 0.5}; TAUS=${TAUS:-1 10 25}; DELTAS=${DELTAS:-0.5 0.6 0.7 0.8 0.9 1.0 1.1}   # 12-25 run 2: best sat on the grid edge -> RHOS='0.05 0.1' TAUS='25 50' DELTAS='1.1 1.2 1.3 1.4 1.6 1.8'
for r in $RHOS; do for t in $TAUS; do for d in $DELTAS; do echo "$r $t $d"; done; done; done | xargs -P 14 -L 1 bash -c 'one $0 $1 $2'
n=$(cat $T/logs/*.log | grep -c TUNE); say "val grid: $n settings scored in all (best over all of them)"
best=$(cat $T/logs/*.log | python3 -c "
import sys, json
b = min((json.loads(l[l.index('{'):])['DER'], l.split()[1:4]) for l in sys.stdin if l.startswith('TUNE'))
print(*b[1], b[0])")
set -- $best; say "chosen rho $1 tau $2 delta $3 (EgoCom val DER $4)"
python3 audio_only/diarizen_online.py clus --split test --rho $1 --tau $2 --delta $3 --out $A/out/diarizen_on2 > $A/logs_on/clus_test2.log 2>&1
python3 audio_only/score_audio_only.py --tag diarizen_on2 > $A/logs_on/score_test2.log 2>&1
grep AUDIO_ONLY $A/logs_on/score_test2.log | while read l; do say "$l"; done
( export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9
  python3 audio_only/ao_asd_combo.py --tag diarizen_on2 --online 1 --s1 $R/s1x/ASDC_talknet_ft_m3 --name combo_on2_diarizen_talknet --out $R/ident/combo > $A/logs_on/combo2.log 2>&1
  grep ^COMBO $A/logs_on/combo2.log | while read l; do say "$l"; done
  for src in easycom9 egocom; do
    if [ $src = easycom9 ]; then gt=$G/easycom9_test_gt.json; else gt=$G/egocom_test_gt_v3.json; fi
    python3 -m avsl.track_eval --gt $gt --pred $R/ident/combo/combo_on2_diarizen_talknet_${src}_tracks.json --thr 20 --out $TE/combo_on2_diarizen_talknet_$src 2>&1 | grep TRACKEVAL | sed "s/^/combo_on2 /" >> $P
  done )
grep -q Traceback $A/logs_on/combo2.log && say "FAIL combo $(tail -1 $A/logs_on/combo2.log | cut -c1-150)"
say end
