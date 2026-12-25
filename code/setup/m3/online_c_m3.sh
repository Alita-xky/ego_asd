#!/bin/bash
# 12-25 strictly online inputs (user: latency matters, look-ahead must really be 0.64 s) + retrain.
#   A  causal Whisper (avsl.whisper_feats --causal 6 --half 1: past 6 s + 0.64 s per 0.2 s sample) for train/val on
#      cards 0 5 6 (3 shards each); then the test splits on card 6 alone.
#   B  card 0: alignment check (new vs old block-16 features, same rows) -> 20-step smoke -> C2Lc = C2L recipe unchanged,
#      only AVSL_SPEECH_SUFFIX=_c (clean_C2L.sh 0 C2Lc 1234).
#   C  card 5: C1 retrain on the rebuilt box (offline version of the method: past + future 3 s, old 30 s Whisper).
#   D  CPU: online voice embeddings (avsl.spk_causal) for the memory table.
# Lines "online_c:" in $R/pipeline.log; flags in $R/chain/oc_*.
R=/home/ma-user/modelarts/user-job-dir/ego_asd; LOG=$R/pipeline.log; F=$R/chain; mkdir -p $F $R/work/oc_logs; L=$R/work/oc_logs
CARDS=(0 5 6); NS=3
log() { echo "$(date +%m-%d_%H:%M) online_c: $*" >> $LOG; }
envfor() {   # envfor <src>: the env of that source's original feature run; sets OUT (new) and OLD (old features)
  . $R/zhao_env.sh > /dev/null 2>&1; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1
  case $1 in
    egocom)    export AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta EGO_ROOT=$R/egocom AVSL_K=4 EGO_OUT=$R/labels_out EGO_WORK=$R/labels_out; OUT=$R/wfeat_c; OLD=$R/wfeat;;
    easycom9)  export AVSL_CACHE=$R/ec/avsl_cache EGO_META=$R/ec/meta9 EGO_ROOT=$R/ec/root AVSL_K=5 EGO_OUT=$R/ec/labels_out EGO_WORK=$R/ec/labels_out; OUT=$R/ec/wfeat9_c; OLD=$R/ec/wfeat9;;
    ego4d)     export E4D=$R/ego4d AVSL_CACHE=$R/ego4d/avsl_cache EGO_META=$R/ego4d/meta EGO_ROOT=$R/ego4d/root AVSL_K=8 EGO_OUT=$R/ego4d/labels_out EGO_WORK=$R/ego4d/labels_out; OUT=$R/ego4d/wfeat_c; OLD=$R/ego4d/wfeat;;
    ego4d_det) export E4D=$R/ego4d AVSL_CACHE=$R/ego4d/avsl_cache_det EGO_META=$R/ego4d/meta_det EGO_ROOT=$R/ego4d/root AVSL_K=8 EGO_OUT=$R/ego4d/labels_out EGO_WORK=$R/ego4d/labels_out; OUT=$R/ego4d/wfeat_det_c; OLD=$R/ego4d/wfeat_det;;
  esac
}
wf() {  # wf <src> <split> <shard> <nshards>   (inside a subshell with the card set)
  envfor $1; python -m avsl.whisper_feats --split $2 --shard $3 --nshards $4 --causal 6 --half 1 --bs 128 --device npu:0 --out $OUT
}
TRAINVAL="egocom:train egocom:val ego4d:train ego4d:val easycom9:train"
TESTS="egocom:test easycom9:test ego4d:test ego4d_det:test"

log "start (A causal Whisper on cards ${CARDS[*]})"
for s in egocom:train,val,test easycom9:train,test ego4d:train,val,test ego4d_det:test; do
  ( envfor ${s%%:*}; [ -f $OUT/${s##*[:,]}_speech.npy ] || python -m avsl.whisper_feats --init --init_splits ${s#*:} --out $OUT ) > $L/init_${s%%:*}.log 2>&1 || { log "init ${s%%:*} failed, stop"; exit 1; }
done
for i in 0 1 2; do
  ( export ASCEND_RT_VISIBLE_DEVICES=${CARDS[$i]}
    for j in $TRAINVAL; do wf ${j%%:*} ${j##*:} $i $NS; done; touch $F/oc_tv_$i ) > $L/wf_$i.log 2>&1 &
done
wait
n=$( n=0; for j in $TRAINVAL; do envfor ${j%%:*}; n=$((n + $(ls $OUT/${j##*:}_done_* 2>/dev/null | wc -l))); done; echo $n )
[ $n = 15 ] || { log "A train/val done marks $n (want 15), stop"; exit 1; }
log "A train/val features done (15/15 marks)"

# A2 tests on card 6 (one shard), in the background
( export ASCEND_RT_VISIBLE_DEVICES=6; for j in $TESTS; do wf ${j%%:*} ${j##*:} 0 1; done
  m=0; for j in $TESTS; do envfor ${j%%:*}; m=$((m + $(ls $OUT/test_done_* 2>/dev/null | wc -l))); done
  log "A2 test features done marks $m (want 4)"; touch $F/oc_test ) > $L/wf_test.log 2>&1 &

# D online voice embeddings (CPU)
( . $R/zhao_env.sh > /dev/null 2>&1; python -m avsl.spk_causal --srcs egocom,easycom9,ego4d,ego4d_det --splits val,test > $L/spk_causal.log 2>&1
  log "D $(grep -c SPK_CAUSAL $L/spk_causal.log) voice files: $(grep SPK_CAUSAL $L/spk_causal.log | awk '{print $2"/"$3":"$NF}' | tr '\n' ' ')" ) &

# B alignment check: same rows as the old features (block-16 output barely depends on far context; misaligned rows would not)
for j in $TRAINVAL; do
  ( envfor ${j%%:*}; python3 - $OUT ${j##*:} $OLD ) >> $L/align.log 2>&1 <<'PY'
import sys, numpy as np
new, split, old = sys.argv[1:]; a = np.load(f'{new}/{split}_speech.npy', mmap_mode='r'); b = np.load(f'{old}/{split}_speech.npy', mmap_mode='r')
assert a.shape == b.shape, (a.shape, b.shape); idx = np.sort(np.random.default_rng(0).choice(len(a), min(3000, len(a)), replace=False))
x = a[idx, :, :1280].astype(np.float32).reshape(len(idx), -1); y = b[idx, :, :1280].astype(np.float32).reshape(len(idx), -1)
c = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9)
print('ALIGN', new, split, 'rows', len(a), 'cos_mean', round(float(c.mean()), 3), 'cos_p05', round(float(np.quantile(c, .05)), 3), 'zero_rows', int((np.abs(x).sum(1) == 0).sum()))
PY
done
log "B align: $(grep ALIGN $L/align.log | awk '{print $2"/"$3" "$7" p05 "$9" zero "$11}' | tr '\n' ';')"
bad=$(grep ALIGN $L/align.log | awk '$7 < 0.9 || $11 > 0' | wc -l)
[ "$bad" = 0 ] || { log "B align check failed ($bad files), stop before training"; exit 1; }

# C (card 5) C1 retrain, offline version, old features: runs in the background
( bash $R/recovery_1218/server_scripts/clean_C1.sh 5; log "C C1 perception end $(tail -1 $R/percep/clean_chain.log)"; touch $F/oc_c1_train ) > $L/c1.log 2>&1 &

# B training card 0
export AVSL_SPEECH_SUFFIX=_c
bash $R/code/setup/m3/clean_C2L.sh 0 C2Lc 1234 20
grep -q "C2Lc end rc=0 smoke=20" $R/percep/clean_chain.log || { log "B smoke failed: $(tail -3 $R/percep/C2Lc_smoke/train.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
log "B smoke ok -> C2Lc training card 0"
bash $R/code/setup/m3/clean_C2L.sh 0 C2Lc 1234
log "B C2Lc training end: $(grep 'C2Lc end' $R/percep/clean_chain.log | tail -1)"
wait
log end
