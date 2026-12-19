# ego_asd data rebuild: exact command sequence (reconstructed 2026-12-19)

Goal: rebuild on huawei-modelarts3 every data artifact that the final training and evaluation chains read
(`seed_chain.sh`, `clean_C1*.sh`, `clean_C2*.sh` in `recovery_1218/server_scripts/`). huawei-modelarts2 was lost on 12-18.

Sources for this file (all on the Mac):
- `recovery_1218/transcript_extracts/NNNN_*` ("extract NNNN" below);
- the main session transcripts f50e3b1b (11-19..12-06), ea36f5af and 7f3d3e2a ("line N" = jsonl line in f50e3b1b
  unless stated otherwise);
- `recovery_1218/server_scripts/*.sh` (scripts copied back from the server before it was lost);
- the current code in `code/`.

Timestamps: the server's `base_pipeline.log` uses local time (UTC+8). Transcript timestamps are UTC. Both kinds appear below.

## Conventions used in every stage

```bash
R=/home/ma-user/modelarts/user-job-dir/ego_asd
. $R/zhao_env.sh      # venv + CANN + proxy; PYTHONPATH=$R/code ZHAO_DIR=$R/third_party/zhao
                      # AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta EGO_ROOT=$R/egocom OMP_NUM_THREADS=4; cd $R/code
```

- `zhao_env.sh`: the recovered copy, `recovery_1218/server_scripts/zhao_env.sh`, is already the m3 version (12-19).
- `$R/ego4d/env.sh`: use `recovery_1218/server_scripts/ego4d_env.sh`. It does the following:
  - sources `zhao_env`;
  - sets `E=$R/ego4d E4D=$E AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta EGO_OUT=EGO_WORK=$E/labels_out AVSL_K=8 EGO_MODELS=$R/models DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1`.
- NPU cards:
  - The original runs often used cards 0-7.
  - On m3 the user rule is **cards 4-7 only**, so every command below is written for cards 4-7.
  - The pattern is `ASCEND_RT_VISIBLE_DEVICES=<card> ... --device npu:0`, or the code's own `EGO_DEVS` default `npu:4-7`.
- Sharding does not change any output:
  - `dolphin_feats`, `whisper_feats` and `spk_feats` `--init` pre-allocate the full `<split>_*.npy` memmap.
  - Each shard writes its own rows plus `<split>_done_<shard>.txt`.
  - So any shard count gives the same files. Check that the number of `*_done_*` files equals splits × shards.
- `AVSL_K` (faces per sample) must be set per source:
  - EgoCom: 4 (the code default);
  - EasyCom: **5**;
  - Ego4D: **8**.
  - `dolphin_feats` reads `AVSL_K` from the environment. With the wrong K the features have the wrong shape. The first EasyCom run used 6 and was redone with 5.
- Row order of every feature array = `EgoComZhao(split)` order of that source's meta. It is defined by `video_info.csv` + `avsl_cache`, so **meta must be final before any feature extraction**.

---

## Stage 0: environment, models, third-party code

```bash
bash $R/code/setup/m3/setup_m3.sh
```

`setup_m3.sh` (12-19) builds the following:
- the venv on conda vLLM;
- `models/det_10g.onnx` and `w600k_r50.onnx` (from buffalo_l);
- `models/gatefusion/large-v3.pt`;
- the HF snapshots `JusperLee/Dolphin` and `microsoft/wavlm-base-plus-sv` into `$R/hf`.

Third-party code is rsynced from the Mac at the old commits:
- `third_party/zhao`
- `third_party/dolphin`
- `models/Light-ASD*/weight/finetuning_TalkSet.model` (used by `labels/faces.py`)
- `models/GateFusion` (`model/whisper.py`, `assets/mel_filters.npz`)
- `egocom/repo` = EgoCom-Dataset @ 67f439f, from the Mac's `external/EgoCom-Dataset`

Every later NPU/HF step needs these exports: `HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_MODELS=$R/models`.

---

## Stage 1: raw data

**EgoCom and EasyCom.**

```bash
bash $R/code/setup/m3/dl_releases.sh
```

- EgoCom goes to `$R/egocom/{egocom_audio_only,egocom720p}`.
- EasyCom goes to `$R/easycom/data`. Everything except `Extra/` is needed; this matches the 11-26 `extract.sh`, extract 0904.
- The original EgoCom download (11-22) used a different tool (egodl). The layout is the same.

**Ego4D AV** (as actually run 11-27 16:09 UTC, line 11113). Never write the key into a file.

```bash
cd $R; python3 -m venv lab22-venv; . lab22-venv/bin/activate; pip install lab22
export LAB22_API_KEY=...        # do not store
lab22 download ego4d -o $R/ego4d --parts annotations --benchmarks AV -y
lab22 download ego4d -o $R/ego4d --parts clips --benchmarks AV --splits av:train av:val -y
lab22 verify $R/ego4d --checksum
```

- Result: `$R/ego4d/v2/annotations/av_{train,val}.json` and `$R/ego4d/v2/clips/<clip_uid>.mp4` (439 clips, 22 GB).
- Time: ~2 h. EGO4D_DL_DONE was logged 11-28 02:17 local.
- Note: `docs/RAW_DATA_LINKS.md` says `--splits train val`. That form was never run. The form that ran is `av:train av:val`.

---

## Stage 2: EgoCom meta

**Before the first labels batch**, copy the recovered `audio_swap.json` into meta:

```bash
mkdir -p $R/meta
cp <mac>/ego_asd/recovery_1218/meta/audio_swap.json $R/meta/audio_swap.json
#   day_2__con_1 part1-5 {"1":3,"3":1}, day_2__con_2 part1-4 {"1":2,"2":1}
```

`run_batch_npu.sh` then does the rest of meta itself. The relevant lines:

```bash
cp -r $R/egocom/repo/egocom_dataset/. $R/meta/
python $R/code/labels/timeline.py $R/meta $R/meta > $R/meta/timeline_stats.txt
```

History (extract 0813, `fix9.sh`, 11-22):
- `audio_swap.json` was written after the first batch.
- 9 conversations were then moved to `labels_out/_audio_swapped_v1`.
- Their `work`, `out` and `avsl_cache` were deleted, and they were re-run with `run_batch_npu.sh 9 8`.
- With the file in place from the start, one batch is enough.

Output: `$R/meta/{video_info.csv, timelines.json, ..., audio_swap.json}`.

---

## Stage 3: EgoCom labels batch → `labels_out/`, `work/`, `avsl_cache/`

```bash
bash $R/code/labels/run_batch_npu.sh 16 8      # workers 16, review 8; EGO_DEVS default npu:4-7
```

Inside the script:
- `export EGO_ROOT=$R/egocom EGO_META=$R/meta EGO_WORK=$R/work EGO_OUT=$R/out EGO_KEEP=$R/labels_out EGO_MODELS=$R/models EGO_BATCH=$R/batch AVSL_CACHE=$R/avsl_cache`
- `python -m labels.batch` runs, per conversation: `audio` → `faces` (SCRFD + ArcFace + Light-ASD) → `assemble` (+ `review` for some), then `avsl.prep <conv>`.
- `avsl.prep` writes `avsl_cache/<conv>/P<p>/{frames.npy, mouth.npy, audio16k.npy, meta.npz, ...}`.
- Outputs are copied to `labels_out/<conv>/` together with `work/faces_P<p>.npz` and a `DONE2` marker.

Run time:
- 11-22: 186 min on 8 cards (BATCH_DONE ok=63, 06:04 local).
- fix9 re-run of 9 conversations: 19 min.
- On 4 cards, expect roughly 2× as long.

QA (11-22, after the batch, CPU):

```bash
export PYTHONPATH=$R/code EGO_ROOT=$R/egocom EGO_META=$R/meta EGO_KEEP=$R/labels_out AVSL_CACHE=$R/avsl_cache
for C in <every conv>; do python -m labels.mapcheck $C; python -m labels.ildcheck $C; done
python -m labels.qa_summary            # -> labels_out/_qa/{mapcheck.json, ildcheck.json, qa_flags.txt}
```

- QA is diagnostic only; nothing downstream reads its outputs.
- Recovered copies are in `recovery_1218/scratchpad_1216_1218/res/now/labels_out/_qa/`.

---

## Stage 4: EgoCom `dircheck.npz` (direction labels, CPU)

From extract 0831, 11-23:

```bash
. $R/zhao_env.sh; export EGO_WORK=$R/work EGO_OUT=$R/out EGO_KEEP=$R/labels_out
python -m labels.overlapcheck
python -m labels.dircheck --procs 40     # -> labels_out/_qa/dircheck.npz  (74,780 windows; Spearman -0.91)
```

- Training reads this file: `joint_zhao` SRC egocom `dirlab`.

---

## Stage 5: EgoCom `_qa` calibrations

These are `labels_out/_qa/egocom_box2itd.json` and `labels_out/_qa/egocom_box2az.json`.

- **No script exists in `code/`.** Both were fitted on 12-03 by inline Python, in transcript f50e3b1b lines 21574 and 21591:
  - data: `dircheck.npz`, train convs only;
  - method: grid search over f and cx, then lstsq for a and b.
- **Use the recovered files:**

```bash
mkdir -p $R/labels_out/_qa
cp <mac>/ego_asd/recovery_1218/scratchpad_1216_1218/res/now/labels_out/_qa/egocom_box2itd.json $R/labels_out/_qa/
cp <mac>/ego_asd/recovery_1218/scratchpad_1216_1218/res/now/labels_out/_qa/egocom_box2az.json  $R/labels_out/_qa/
```

- Contents:
  - box2itd: a=-0.41326, b=-0.05569, f=2975, cx=400, width 1280, resid 0.0141, n 41331.
  - box2az: a=-0.5758, b=-8.5665, f=1980, cx=540.
- Training reads only `egocom_box2itd.json` (egocom `calib`).
- The `_qa/egocom_box2az.json` file is **not** the same as `ec/trackgt/egocom_box2az.json` (Stage 17). Do not confuse the two.

---

## Stage 6: EasyCom prep (12 sessions) + meta

From `ec_pipeline.sh` (extract 0907). The final launch was 11-26 07:12 UTC, after a `sed` changed `AVSL_K=6` to `5`. EC_PREP_DONE 12 was logged at 16:18 local (~70 min).

```bash
. $R/zhao_env.sh; E=$R/ec; mkdir -p $E/logs
export EGO_MODELS=$R/models ASD_CACHE=$E/asd_cache AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta \
       EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out EASYCOM=$R/easycom/data AVSL_K=5 DOLPHIN_DIR=$R/third_party/dolphin
# original: EGO_DEV=npu:$((s % 8)), all 12 in parallel. m3 (cards 4-7 only):
for s in $(seq 1 12); do ASCEND_RT_VISIBLE_DEVICES=$((4 + s % 4)) EGO_DEV=npu:0 python -m avsl.easycom_prep --session $s > $E/logs/prep_$s.log 2>&1 & done; wait
grep -l SESSION_DONE $E/logs/prep_*.log | wc -l        # want 12
python -m avsl.easycom_prep --meta > $E/logs/meta.log 2>&1   # -> ec/meta/{video_info.csv, timelines.json, dircheck.npz (from parts/*_dir.npz)}
```

Outputs:
- `ec/root` (audio and wearer files);
- `ec/avsl_cache/<conv>/P<p>/...`;
- `ec/labels_out/<conv>/work/faces_P<p>.npz`, which has the landmarks that `arc_feats` reads;
- `ec/meta`.

The current `easycom_prep.py` is identical to the version that ran at 07:12 UTC (banner shift, `i % 2`, `dir_rows`).

---

## Stage 7: EasyCom DOLPHIN + Whisper (`AVSL_K=5`)

The original Whisper run was part of `ec_pipeline.sh` and succeeded.

The original DOLPHIN run in that pipeline **failed** because the HF environment was not set. It was redone by `ec_feat2.sh` (extract 0917); EC_DFEAT_DONE 24 was logged at 16:34 local. Combined commands for m3:

```bash
. $R/zhao_env.sh; E=$R/ec
export EGO_MODELS=$R/models ASD_CACHE=$E/asd_cache AVSL_CACHE=$E/avsl_cache EGO_ROOT=$E/root EGO_META=$E/meta \
       EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out AVSL_K=5 DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1
python -m avsl.dolphin_feats --init --out $E/dfeat; python -m avsl.whisper_feats --init --out $E/wfeat
f() { for s in train val test; do ASCEND_RT_VISIBLE_DEVICES=$((4+$1)) python -m avsl.dolphin_feats --split $s --mode pre --shard $1 --nshards 4 --device npu:0 --out $E/dfeat --workers 6 --dolphin_dir $DOLPHIN_DIR; done
      for s in train val test; do ASCEND_RT_VISIBLE_DEVICES=$((4+$1)) python -m avsl.whisper_feats --split $s --shard $1 --nshards 4 --device npu:0 --out $E/wfeat; done; }
for i in 0 1 2 3; do f $i > $E/logs/feat_$i.log 2>&1 & done; wait     # original: 8 shards on npu:0-7
ls $E/dfeat/*_done_* $E/wfeat/*_done_* | wc -l                         # want 12 + 12
```

- These EasyCom DOLPHIN features have no `--sep` (D = 1536).

---

## Stage 8: `ec_split9` → `ec/meta9`, `ec/dfeat9`, `ec/wfeat9`

Run as part of `ec_train9.sh`, 11-26:

```bash
. $R/zhao_env.sh; E=$R/ec
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 EGO_MODELS=$R/models ASD_CACHE=$E/asd_cache EGO_ROOT=$E/root \
       EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out AVSL_K=5 AVSL_CACHE=$E/avsl_cache E
EGO_META=$E/meta python -m avsl.ec_split9          # must print "SPLIT9 OK"
```

What `ec_split9` writes:
- `ec/meta9`: `video_info.csv` with sessions 1-3 as test and the old train+val as the new train; a copy of `timelines.json` and `dircheck.npz`; a symlink to `parts`.
- `ec/dfeat9` and `ec/wfeat9`: train = train+val remapped; val and test are symlinks.

What the final runs read:
- Training reads `ec/meta9`, `ec/dfeat9` and `ec/wfeat9`.
- dirlab = `ec/meta9/dircheck.npz`.

---

## Stage 9: Ego4D prep, meta, features

From `ego4d_pipeline.sh` (extract 0987 = `server_scripts/ego4d_pipeline.sh`). It was launched 11-27 19:14 UTC. Logged times: TEST_PREPPED 11-28 03:30 local, PREP_DONE 04:47 (439/439), FEATS_DONE 06:09 local, so about 3 h in total.

Skip these parts of the original script:
- the zero-shot block (`zs`, waits for JOINT_DONE);
- the `ego4d_eval --oracle` check.

The original computed test features from a test-only `--meta` before the full `--meta`. To keep row order safe, the m3 version below runs the full `--meta` once and then extracts all features. See Uncertain #6.

```bash
. $R/ego4d/env.sh; L=$E/logs; D=$E/dfeat; W=$E/wfeat; mkdir -p $L $D $W; export OMP_NUM_THREADS=2
for i in $(seq 0 23); do ( ASCEND_RT_VISIBLE_DEVICES=$((4 + i % 4)) EGO_DEV=npu:0 python -m avsl.ego4d_prep --shard $i --nshards 24 > $L/prep_$i.log 2>&1 ) & done; wait
ls $E/meta/parts/*.json | wc -l                      # want 439
python -m avsl.ego4d_prep --meta > $L/meta_all.log 2>&1    # video_info.csv: test = 50 av_val clips, val = every 10th av_train, train = rest
python -m avsl.dolphin_feats --init --init_splits train,val,test --out $D
python -m avsl.whisper_feats --init --init_splits train,val,test --out $W
for i in 0 1 2 3; do ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
  for s in test val train; do python -m avsl.dolphin_feats --split $s --mode pre --shard $i --nshards 4 --device npu:0 --bs 16 --out $D --workers 6; done ) > $L/dfeat_$i.log 2>&1 & done
for i in 0 1 2 3; do ( export ASCEND_RT_VISIBLE_DEVICES=$((4 + i))
  for s in test val train; do python -m avsl.whisper_feats --split $s --shard $i --nshards 4 --device npu:0 --out $W; done ) > $L/wfeat_$i.log 2>&1 & done
wait; ls $D/*_done_* | wc -l; ls $W/*_done_* | wc -l      # 12 and 12 with 4 shards
```

- Original sharding: DOLPHIN test used 4 shards and train/val 8; Whisper used 4 everywhere. This makes no difference to the outputs.
- Ego4D DOLPHIN has no `--sep`.

---

## Stage 10: `ego4d_det` (detected-face Ego4D test) + det features

From `det_chain.sh` (extract 1097), 12-01. Faces were done 17:30 local and features 17:56 local. The launch time is not in the extracts.

```bash
. $R/ego4d/env.sh; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin EGO_OUT=$R/labels_out
L=$E/logs/det; mkdir -p $L
for i in $(seq 0 24); do EGO_DEV=cpu OMP_NUM_THREADS=3 python -m avsl.ego4d_det --shard $i --nshards 25 > $L/det_$i.log 2>&1 & done; wait   # CPU
grep -h DET_DONE $L/det_*.log | wc -l                  # want 25
python -m avsl.ego4d_det --meta > $L/meta.log 2>&1     # -> ego4d/avsl_cache_det (incl. arc.npz per view), ego4d/meta_det
export AVSL_CACHE=$E/avsl_cache_det EGO_META=$E/meta_det AVSL_K=8
python -m avsl.dolphin_feats --init --init_splits test --out $E/dfeat_det --mode pre
ASCEND_RT_VISIBLE_DEVICES=5 python -m avsl.dolphin_feats --split test --device npu:0 --out $E/dfeat_det --mode pre
python -m avsl.whisper_feats --init --init_splits test --out $E/wfeat_det
ASCEND_RT_VISIBLE_DEVICES=5 python -m avsl.whisper_feats --split test --device npu:0 --out $E/wfeat_det
python -m avsl.spk_feats --init --init_splits test --out $E/sfeat_det
ASCEND_RT_VISIBLE_DEVICES=5 python -m avsl.spk_feats --split test --device npu:0 --out $E/sfeat_det
```

- Test only (`noval`).
- `ego4d_det` writes its own `arc.npz`, so `arc_feats` is not needed for this source.

---

## Stage 11: EgoCom DOLPHIN `dfeat_pre` and Whisper `wfeat`

**DOLPHIN.** From `dfeat_all.sh` (extract 0825). It was launched 11-22 08:08 UTC and done 09:27 UTC; that time includes a `dfeat_rand` set, which is not needed.

```bash
. $R/zhao_env.sh; export DOLPHIN_DIR=$R/third_party/dolphin HF_HOME=$R/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
L=$R/dfeat_logs; mkdir -p $L $R/dfeat_pre
python -m avsl.dolphin_feats --init --sep --out $R/dfeat_pre        # --sep: D = 2568; training reads dims 0:1536 only
for i in 0 1 2 3; do ( for s in train val test; do
  ASCEND_RT_VISIBLE_DEVICES=$((4+i)) python -m avsl.dolphin_feats --split $s --mode pre --sep --shard $i --nshards 4 --device npu:0 --out $R/dfeat_pre; done ) > $L/pre_$i.log 2>&1 & done; wait
# original: 7 shards on npu:1-7
```

**Whisper.**
- Init 11-26 02:18 UTC (line 7428).
- Shards from `wfeat_run.sh` (extract 0887). WFEAT_DONE 24 was logged 11-26 10:26 local.

```bash
. $R/zhao_env.sh; export EGO_OUT=$R/labels_out EGO_WORK=$R/labels_out EGO_MODELS=$R/models ASD_CACHE=$R/asd_cache
python -m avsl.whisper_feats --init --out $R/wfeat
for i in 0 1 2 3; do ( for s in train val test; do
  ASCEND_RT_VISIBLE_DEVICES=$((4+i)) python -m avsl.whisper_feats --split $s --shard $i --nshards 4 --device npu:0 --out $R/wfeat; done ) > $R/wfeat/shard$i.log 2>&1 & done; wait
# original: 8 shards on npu:0-7
```

- Stage 11 only needs Stages 2-3. It can run in parallel with Stages 6-10 if cards are free.

---

## Stage 12: WavLM speaker features `sfeat`

From `spk_all.sh` (extract 1013), 11-29; all done ~17:31 local. Only the parts that are needed are shown; the original also did `ava/`, `avt/` and `ec/sfeat`.

```bash
. $R/zhao_env.sh; export HF_HOME=$R/hf HF_HUB_OFFLINE=1
run() { out=$1; splits=$2; mkdir -p $out
  python -m avsl.spk_feats --init --init_splits $splits --out $out > $out/init.log 2>&1
  for s in ${splits//,/ }; do
    for i in 0 1 2 3; do ( ASCEND_RT_VISIBLE_DEVICES=$((4 + i)) python -m avsl.spk_feats --split $s --shard $i --nshards 4 --device npu:0 --out $out > $out/${s}_$i.log 2>&1 ) & done; wait
  done; ls $out/*_done_*.txt | wc -l; }      # want 12
( run $R/sfeat train,val,test )
( E=$R/ec; export EGO_ROOT=$E/root EGO_OUT=$E/labels_out EGO_WORK=$E/labels_out AVSL_K=5 AVSL_CACHE=$E/avsl_cache
  EGO_META=$E/meta9 run $E/sfeat9 train,val,test )
( . $R/ego4d/env.sh; run $R/ego4d/sfeat train,val,test )
```

- The current `spk_feats.py` differs from the version that ran only by a peft-import workaround needed on m3.

---

## Stage 13: ArcFace `arc.npz` per view

Run 11-30 16:38 UTC (line 14640), on CPU. Each run writes `<cache>/<conv>/P<p>/arc.npz`.

```bash
. $R/zhao_env.sh; export EGO_DEV=cpu EGO_MODELS=$R/models EGO_OUT=$R/ec/labels_out
python -m avsl.arc_feats --src egocom                                     # from labels_out/<conv>/work/faces_P<p>.npz 'emb'; fast, 175 views
for i in 0 1 2 3; do python -m avsl.arc_feats --src easycom9 --shard $i --nshards 4 & done; wait      # decodes EasyCom video; ~3.6 min/view, 24 views
for i in $(seq 0 11); do python -m avsl.arc_feats --src ego4d --shard $i --nshards 12 & done; wait   # re-runs SCRFD on clip frames; several hours (252/439 after ~3 h)
```

- Paths are hard-coded in `arc_feats.py`, so only `EGO_R` would change them:
  - `CACHE = {egocom: avsl_cache, easycom9: ec/avsl_cache, ego4d: ego4d/avsl_cache}`
  - `WORK = {egocom: labels_out, easycom9: ec/labels_out}`
- Final chains read arc only via `ident_link --splits val,test`. See Uncertain #9 about skipping Ego4D train clips.

---

## Stage 14: identity index `s1x/J4E9_W3_s1/idx/*`

Final chains copy these files from `OLD=$R/s1x/J4E9_W3_s1/idx` into each run's `$S1/idx`:

```
*_vi.npy *_k.npy *_tid.npy *_ident.npz *_ident.json *_conv.npy *_gproto.npz ego4d_voice_*.json
```

Who writes each file:

| file | writer | depends on model? |
|---|---|---|
| `<src>_<split>_{vi,k,tid}.npy` | `temporal.index_arrays` (called by `ident_gt`, `ident_train`, `ident_link`, `temporal`, `*_track_gt`) | no; data only |
| `<src>_<split>_ident.npz/.json` | `avsl.ident_gt` | no |
| `ego4d_voice_{train,val}.json` | `avsl.ident_gt` (cache of `ego4d/v2/annotations/av_*.json` voice segments) | no |
| `<src>_<split>_conv.npy` | `avsl.ident_train` (Stage 15) | no |
| `<src>_<split>_gproto.npz` | `temporal.Ctx.global_protos` | **yes** (stage-1 fl/st + sfeat). Used only with `--gident 1`; all final configs use `--gident 0`, so not needed |
| `<src>_<split>_link_arc.npz/json` | `avsl.ident_link` | no, but written per run into `$S1/idx`, not into J4E9 |

`s1_export.py` never wrote idx files.

**`perception --mode export` / `stream --mode export` cannot stand in for the idx.** They write only the per-window arrays (`<src>_<split>_*.npy` next to `idx/`). The idx comes from `ident_gt` plus `ident_train`.

Rebuild commands (11-30 06:24 and 06:35 UTC; the second ran via `ident_v1b.sh`):

```bash
. $R/zhao_env.sh; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1
I=$R/s1x/J4E9_W3_s1/idx; mkdir -p $I
python -m avsl.ident_gt --srcs egocom,easycom9,ego4d --splits test      --idx $I
python -m avsl.ident_gt --srcs egocom,easycom9,ego4d --splits train,val --idx $I
```

Expected views/windows (matches the recovered `*_ident.json`):

| src | train | val | test |
|---|---|---|---|
| egocom | 131 / 544708 | 18 / 43179 | 26 / 104783 |
| easycom9 | 19 / 72306 | 3 / 17539 | 5 / 23025 |
| ego4d | 350 / 386937 | 39 / 41241 | 50 / 296125 |
| ego4d_det | | | 50 / 74650 |

- `ego4d_det` test idx is made per run by the chains (`ident_gt --srcs ego4d_det --splits test --idx $S1/idx`). Optionally add it to J4E9 as well.
- Inputs `ident_gt` reads:
  - EgoCom: `labels_out/<conv>/frames_P<p>.csv` + `meta.npz`;
  - EasyCom: `ec/meta9/timelines.json`;
  - Ego4D: `ego4d/v2/annotations/av_{train,val}.json`.
- Compare with the recovered JSON: `recovery_1218/scratchpad_1216_1218/res/now/s1x/J4E9_W3_s1/idx/*_ident.json` and `ego4d_voice_val.json`.
- Code differences: the current `ident_gt.py` differs from the 11-30 version only by `src.startswith('ego4d')`, which was added for `ego4d_det`. It does not change egocom/easycom9/ego4d output.

---

## Stage 15: speaker projection `ident/proj1/proj.pt` (+ `*_conv.npy`)

From `ident_v2.sh` (extract 1044), launched 11-30 ~06:50 UTC (line 13897):

```bash
. $R/zhao_env.sh; export EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin
ASCEND_RT_VISIBLE_DEVICES=7 python -m avsl.ident_train --out $R/ident/proj1 --device npu:0
# defaults = what ran: --s1 $R/s1x/J4E9_W3_s1 (idx = <s1>/idx), srcs egocom,easycom9,ego4d, bs 256, tau 0.1, lr 1e-3,
# 30 epochs x 400 steps, d 128, seed 1234, patience 5
```

- Needs:
  - idx train/val `*_ident.npz` (Stage 14);
  - `sfeat`, `ec/sfeat9`, `ego4d/sfeat` train/val (Stage 12).
- Writes `proj.pt` and `<src>_<split>_conv.npy` into the idx.
- Result at the time: 27 epochs (early stop), about 3 min. Val naming went 0.815→0.886 / 0.597→0.732 / 0.746→0.796 (egocom/easycom9/ego4d).
- Trained once and never retrained.
- NPU nondeterminism means the weights will not be bit-identical. Check against the numbers above.
- The current `ident_train.py` = the code that trained proj1: the conv-id fix (`ckey`) was made at 06:48 UTC, before the 06:50 launch.

---

## Stage 16: EasyCom tracking GT + azimuth labels

**Tracking GT.** Run 12-03 17:15–17:23 UTC; server file times Dec 4 01:18 / 01:23 local.

```bash
. $R/zhao_env.sh
export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out \
       EGO_MODELS=$R/models HF_HOME=$R/hf HF_HUB_OFFLINE=1 DOLPHIN_DIR=$R/third_party/dolphin
mkdir -p $R/ec/trackgt
python -m avsl.ec_track_gt --split test --idx $R/s1x/J4E9_W3_s1/idx
#  original used --idx $R/s1x/P1_s1/idx; idx files are data-only and identical across runs
#  box2az.json is fitted only if absent (calib sessions 4-12) -> ec/trackgt/box2az.json, then ec/trackgt/easycom9_test_gt.json
```

Expected results:
- CALIB: a -2.8607, b -0.9637, f 2575, cx 1008, fov 60.19/-56.76, resid_median 1.273, n 143233.
- TRACKGT: dets 14775, visible 14038, offscreen 737, no_pose_offscreen 538, no_pose_visible_from_box 1556, windows 23025, views 5.

**Azimuth labels.** Run 12-03 18:22 UTC, same environment:

```bash
python -m avsl.ec_az_labels          # sessions 1-12 -> $EGO_META/az_labels.npz = ec/meta9/az_labels.npz
# expect windows 95499, complete 84057, speaker_rows 51463, silence 37254, incomplete 11442
```

Who reads these:
- `joint_zhao` easycom9 uses `calib = ec/trackgt/box2az.json` and `azlab = ec/meta9/az_labels.npz`, so both must exist before any stage-1 training.
- The eval chains use `box2az.json` + `easycom9_test_gt.json`.

---

## Stage 17: EgoCom test tracking GT, yaw files (eval only)

Final eval uses these EgoCom files:
- `ec/trackgt/egocom_box2az_v2.json`
- `ec/trackgt/egocom_test_gt_v3.json`
- `ec/meta9/video_yaw_v2.json` (also used for EasyCom)

Per `docs/数据与标注.md`, use only `_v3` GT and `_v2` calibration. Nothing in training reads these files, but `egocom_track_gt` needs the box array from a model export, so this stage runs after the first export.

**17a. Pinhole `ec/trackgt/egocom_box2az.json`.** It was written by hand, with no script (line 23851, 12-04 13:40 UTC):

```bash
cat > $R/ec/trackgt/egocom_box2az.json <<'EOF'
{"a": 1.0, "b": 0.0, "f": 640.0, "cx": 640.0, "width": 1280, "fov_left": -45.0, "fov_right": 45.0, "note": "estimated 90deg HFOV"}
EOF
```

- Key order and exact note text are not verified; the values are.

**17b. `ec/trackgt/egocom_test_view_names.json`.** Hand-made, no script (line 24089, 12-04). It holds 26 names in `base_of('egocom','test')` order. The list (transcript line 24089) is the 26 views of these convs:
- `day_1__con_4__part1..4` (P1-3)
- `day_4__con_5` (P1-3)
- `day_5__con_1` (P1-2)
- `day_5__con_4` (P1-3)
- `day_5__con_7` (P1-3)
- `day_6__con_4` (P1-3)

Index i must equal the view index `vi` of `index_arrays('egocom','test')`. Rebuild it from `base_of` and check that it has 26 entries.

**17c. `ec/frames5` (EasyCom test frames at 5 fps, needed by `video_yaw.py`).**
- **The script is not in `code/`.** It was the first block of `yaw_check.py` (extract 1192, 12-04 ~11:05 UTC).
- It needs `ec/trackgt/box2az.json` (Stage 16).
- For each session s = 1,2,3 and each run r of `session_runs(s)`, it ran ffmpeg on each segment:

```python
# od = $R/ec/frames5/EC_S{s:02d}_R{r}; t0 = segs[0][1]; o = round((t - t0) * SFPS) per segment; first = (-o) % 4
ffmpeg -loglevel error -y -i <v> -vf "select=not(mod(n-{first}\,4)),crop=1920:ih:iw-1920:0,scale=480:-2" -fps_mode passthrough -q:v 3 {od}/tmp_%06d.jpg
# then rename tmp_* in order to {(o + first + 4*i)//4:06d}.jpg
```

- Environment it ran with: `R=$R; . zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out OMP_NUM_THREADS=8`.
- The rest of `yaw_check.py` (ORB check against mocap) is not needed.

**17d. EasyCom yaw** (line 23357, 12-04 12:38 UTC):

```bash
. $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out R=$R
python3 -m avsl.video_yaw --sessions 1,2,3 --out $R/ec/meta9/video_yaw.json     # defaults --frames ec/frames5 --cal ec/trackgt/box2az.json
```

**17e. EgoCom yaw** (12-05 ~12:35 UTC; run as a script, not with `-m`):

```bash
cd $R && R=$R python3 code/avsl/video_yaw_egocom.py     # -> ec/meta9/video_yaw_egocom.json (26 views)
```

- It hard-codes `GT=ec/trackgt/egocom_test_gt.json`, which is the old, wrong 12-04 GT. It uses that file **only for its view keys**.
- v2 and v3 have the same keys and windows (verified 12-05: "same view keys True same windows True").
- On rebuild, create v3 first (17h) and symlink it: `ln -s egocom_test_gt_v3.json $R/ec/trackgt/egocom_test_gt.json`.
- It also reads `CAL=ec/trackgt/egocom_box2az.json` (the pinhole file from 17a) and `avsl_cache/<conv>/P<p>/frames.npy`.

**17f. Merge** into `ec/meta9/video_yaw.json`:
- The result has 31 keys: 5 `EC_*` + 26 EgoCom.
- A fork agent did this on 12-05. **The command was not found.** It is a plain dict union:

```bash
python3 -c "import json;R='$R/ec/meta9/';a=json.load(open(R+'video_yaw.json'));a.update(json.load(open(R+'video_yaw_egocom.json')));json.dump(a,open(R+'video_yaw.json','w'));print(len(a))"   # want 31
```

**17g. Sign fix → v2 files** (line 28688, 12-05 16:13 UTC; inline Python, no script):

```python
import json; G = R + '/ec/trackgt'
c = json.load(open(f'{G}/egocom_box2az.json')); c.update(a=-1.0, fov_left=45.0, fov_right=-45.0, note='... 12-06 sign fixed to +az = left')
json.dump(c, open(f'{G}/egocom_box2az_v2.json', 'w'))
vy = json.load(open(R + '/ec/meta9/video_yaw.json'))
out = {k: (v if k.startswith('EC_') else {f: -x for f, x in v.items()}) for k, v in vy.items()}
json.dump(out, open(R + '/ec/meta9/video_yaw_v2.json', 'w'))      # printed: yaw views 31, egocom negated 26
```

- The exact note text after "..." was not captured.

**17h. EgoCom GT v3:**

```bash
. $R/zhao_env.sh
python3 -m avsl.egocom_track_gt --split test --s1 <any s1x export dir that has egocom_test_box.npy and idx/egocom_test_ident.npz> \
        --cal $R/ec/trackgt/egocom_box2az_v2.json --tag v3      # -> ec/trackgt/egocom_test_gt_v3.json; expect vis 26877, ign 17102, windows 104783
```

- The default `--s1` is `s1x/P7_s1`. The box array is a data field copied through the export, so any export works, e.g. C2's `stream --mode export`.
- The `--cal` and `--tag` flags were added by `sed` at that moment; they are in the current code.

Dependency order inside Stage 17: 16 → 17c → 17d; 17a + 17b + export → 17h → 17e → 17f → 17g.
- 17h only needs the v2 calibration, so run 17g's calibration half before 17h.
- Its yaw half needs 17f.

---

## Stage 18: per-run idx additions (done by the chains, not data prep)

`seed_chain.sh`, `clean_C1_eval.sh` and `clean_C2_eval.sh` do this themselves after exporting into `$S1`:

```bash
cp $OLD/*_vi.npy $OLD/*_k.npy $OLD/*_tid.npy $OLD/*_ident.npz $OLD/*_ident.json $OLD/*_conv.npy $OLD/*_gproto.npz $OLD/ego4d_voice_*.json $S1/idx/
python -m avsl.ident_link --srcs egocom,ego4d --splits val,test --t_link 0.25 --idx $S1/idx
python -m avsl.ident_link --srcs easycom9 --splits test --t_link 0.25 --idx $S1/idx
python -m avsl.ident_gt --srcs ego4d_det --splits test --idx $S1/idx
```

- The `cp` line fails on `*_gproto.npz` if the files are absent (non-zero exit, but the other files are still copied). Either create empty placeholders or drop that glob. See Uncertain #4.
- All final chains export `AVSL_LAGS=66` and pass `--proj $R/ident/proj1/proj.pt`.

---

## Order summary and dependencies

```
0 env/models ─┬─ 1 raw data
              ├─ 2 meta+audio_swap → 3 labels batch → 4 dircheck → 5 _qa calib (copy)
              │                       └─ 11 dfeat_pre / wfeat
              ├─ 6 EC prep → 7 EC dfeat/wfeat → 8 ec_split9
              ├─ 9 Ego4D prep/feats → 10 ego4d_det
              └─ (3,8,9) → 12 sfeat → 13 arc → 14 idx (ident_gt) → 15 proj1
                 (8,14) → 16 EC trackgt + az_labels          [needed before stage-1 training]
                 (first export) → 17 EgoCom GT v3 / yaw v2   [eval only]
                 per run → 18 ident_link / ident_gt ego4d_det
```

Approximate original wall-clock times:

| stage | time | hardware |
|---|---|---|
| 3 | 3.1 h + 0.3 h | 8 cards |
| 6 | ~1.1 h | |
| 7 | ~0.3 h for DOLPHIN | |
| 9 | ~3 h | |
| 10 | faces several hours | CPU |
| 11 | DOLPHIN ~1.3 h incl. rand set | 7 cards |
| 12 | done the same afternoon | 4 cards |
| 13 | Ego4D ~5 h | CPU, 12 procs |
| 15 | ~3 min | |
| 16 | ~8 min + a few min | |

With only cards 4-7, the NPU stages take about 2× longer.

---

## Not found / uncertain

1. **`video_yaw.json` merge command** (17f): done by a fork agent on 12-05 and not found in any extract or transcript. The plain dict union above is inferred from the result (31 keys = 5 + 26).
2. **Original `egocom_test_gt.json` (12-04) generator**: inline snippet, only partly visible. It is not needed: v3 replaces it, and `video_yaw_egocom.py` reads only its keys (symlink to v3).
3. **`box2az.json` vs the `angles()` change in `ec_track_gt`**: a ±0.5 s tolerance was added after the first version. I could not establish whether the final `box2az.json` (Dec 4 01:18) was fitted before or after that edit. When `ec_track_gt` refits, compare against the CALIB numbers in Stage 16; if they differ, the fit is the suspect. The recovery README says EasyCom `box2az.json`, `egocom_box2az_v2.json` and `video_yaw_v2.json` were **not** recovered.
4. **`*_gproto.npz`** is model-dependent, and the stale J4E9 copy was carried into every chain. It is unused with `--gident 0`. It cannot be rebuilt without the J4E9 stage-1 model (lost). The chains' `cp` glob will complain if the files are absent.
5. **`ego4d_voice_train.json`** was not recovered; only `ego4d_voice_val.json` was. `ident_gt` regenerates both from the annotations.
6. **Ego4D test row order**: the original test features were computed from a test-only `--meta` before the full `--meta`. I assume `ego4d_prep --meta` is deterministic, so test rows are the same either way. Not verified.
7. **EgoCom NPU download (11-22, egodl)**: the command was not re-checked. `dl_releases.sh` replaces it; the layout matches what `labels/common.py` expects.
8. **Exact run times**: launch times for `det_chain` and `spk_all` are not in the extracts; only DONE stamps are. The EgoCom `wfeat` init→DONE gap (02:18 UTC init, 10:26 local DONE) looks short and may be mis-paired.
9. **ArcFace for Ego4D train clips**: final chains link only val/test. Whether any final step reads train-clip `arc.npz` was not fully checked, so to be safe run all 439 views as originally done.
10. **`_qa` calibration fits**: no script exists. Rebuild depends on the recovered JSON (present). If those are lost, the fit must be re-derived from transcript lines 21574/21591.
11. **Text details in hand-written JSON** (17a note string, 17g note string, 17b exact order) are reconstructed from transcript excerpts. The numbers are certain; the free-text fields are not.
12. **Box dtype**: exports store `box` as float16. `egocom_track_gt` v3 counts were produced from a P7 export; a C2 export should give the same counts, but this was not tested.
13. **`dfeat_pre --sep`**: kept for fidelity (D = 2568). Training reads `--fdims 0:1536`, so a non-`--sep` extraction would very likely be equivalent. Not tested.
