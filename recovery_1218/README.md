# 2026-12-18 服务器丢失后的恢复清单

12-18 17:37，我在 huawei-modelarts2 上误杀了 1 号进程（容器引导进程），ModelArts 实例随后不可用、无法找回。
服务器上 `$R = /home/ma-user/modelarts/user-job-dir/ego_asd` 下的一切都没了。这个目录是从 Mac 上还有的东西里找回来的。

## 找回了什么

| 内容 | 在哪 | 说明 |
|---|---|---|
| 全部代码（最终方法 P7、干净版 C1、一步合并的 C2） | `~/ego_asd/code/`（avsl 82 个文件、labels、setup、tools） | 12-16 从服务器整体同步，与服务器一致；12-17/18 改的 perception.py、temporal.py、memory.py、mem_diag.py、stream.py 是本机最新版 |
| P7 时代的 temporal.py（12-17 改之前） | `server_scripts/temporal_P7_1216.py` | 12-16 的服务器副本。P7 的 perception.py 就是现在的 perception.py 用 P7 参数跑（`--dir_mode grid --lage 1 --spk_head 0`，参数全表在 `server_scripts/env lags` 和 `scratchpad_1216_1218/res/final/method_scripts.txt` 第一行） |
| P7 的认人代码 ident.py（12-06 版） | `~/ego_asd/code/avsl/ident.py` | 未改过 |
| 方法脚本：seed_chain.sh（P7 全链）、v1206_run.sh、v1206_ego4d_run.sh、v1208_det_run.sh、clean_C1*.sh、clean_C2*.sh、zhao_env.sh、ego4d_env.sh、rebuild_env、下载脚本 | `server_scripts/` | 从 12-16 快照和对话记录里恢复 |
| 最终方法的全部结果文件（三个种子的 train.log / log.jsonl / test_*.json、temporal 日志、ident 结果、ec/trackeval、ego4d/eval、纯音频对照、历史版本记录 2984 个文件） | `scratchpad_1216_1218/res/now/`、`res/old_versions/` | 12-16 打包的快照，没有大文件（无检查点、无导出数组） |
| 所有实验数字的文档 | `~/ego_asd/docs/结果大全.md`、`项目总览.md`、`复现.md`、`数据与标注.md`、`干净版计划_1217.md` | 论文可以直接从这里取数 |
| 标定小文件 | `scratchpad_1216_1218/res/now/labels_out/_qa/`（egocom_box2az.json、egocom_box2itd.json、mapcheck、ildcheck） | EasyCom 的 box2az.json、egocom_box2az_v2.json、video_yaw_v2.json 没有，要用 `ec_track_gt.py`、`video_yaw*.py` 重算 |
| 第三方代码（EgoCom 官方仓库、Zhao、DOLPHIN、Light-ASD、各基线源码） | `~/ego_asd/external/`（1.4 GB） | 模型权重不在里面 |
| 对话记录里抽出的所有脚本和文件（含其他项目的，共 3121 个） | `transcript_extracts/` | 按文件名查 |

## 没了什么

- 原始数据：EgoCom、EasyCom（含 12-16 下的 27 GB 分卷）、Ego4D AV 子集。
- 所有缓存和特征：avsl_cache、dfeat（DOLPHIN 嘴部）、wfeat（Whisper）、sfeat（WavLM 声纹）、ArcFace 人脸向量、GCC 缓存、packed/。
- 所有检查点：P7 三个种子、C1、C2（第 1 轮）、temporal、声纹投影 proj1/proj.pt（只剩训练日志）、微调过的 TalkNet / Light-ASD。
- 导出数组（s1x）、追踪真值（ec/trackgt）、EgoCom 标注流程的输出（labels_out，除 _qa）、Ego4D 自检人脸。
- 环境：venv、Ascend 的 tbe 修补、模型权重（DOLPHIN、Whisper-large-v3、WavLM-SV、ArcFace 都是公开的，可重下）。

## 重建顺序（需要一台新机器）

1. 环境：`code/setup/setup_npu.sh`、`server_scripts/rebuild_env_1125.sh`、`zhao_env.sh`；公开权重重下。
2. 数据：`docs/RAW_DATA_LINKS.md`、`docs/数据与标注.md`；EgoCom（公开）、EasyCom（`server_scripts/dl.sh` + `after_dl.sh`）、Ego4D AV（需要许可账号）。
3. 标注与格式：`code/labels/run_batch_npu.sh`（EgoCom 标注流程）、`avsl/easycom_prep.py` + `ec_split9.py`、`avsl/ego4d_prep.py`、`ego4d_det.py`；真值 `ident_gt.py`、`ec_track_gt.py`、`egocom_track_gt.py`、`ec_az_labels.py`、`video_yaw*.py`。
4. 特征：`dolphin_feats.py`、`whisper_feats.py`、`spk_feats.py`、`arc_feats.py`。
5. 声纹投影：`ident_train.py` → proj1。
6. 训练与评测：C2 用 `server_scripts/clean_C2.sh` + `clean_C2_eval.sh`；P7 对照用 `seed_chain.sh`。
7. 基线：数字都在 `结果大全.md`，重跑脚本见 `v1206_run.sh` 和 `code/README.md` 的基线一节。

`复现.md` 里有原来的步骤说明和耗时。

## 补充（12-18 晚）
- `meta/audio_swap.json`：EgoCom 9 段音轨放反的修正表，从对话记录里重建；重新标注 EgoCom 前先放到 `$R/meta/`。
- EgoCom 的标注是自动流程（`code/labels/run_batch_npu.sh 16 8`），没有人工步骤；11-22 在 8 张 910B2 上 63 段 186 分钟跑完。EasyCom、Ego4D 用官方标注，只需 `easycom_prep.py` / `ego4d_prep.py` 转格式。
