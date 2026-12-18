# 第一视角说话人检测（ego_asd，NPU 服务器）

全部在 /home/ma-user/modelarts/user-job-dir/ego_asd（永久盘）。2026-12-16 清理过：从 1.5 TB 减到 118 GB，只留最终版（P7，3 个随机种子）、它的全部实验结果、基线结果，以及压缩好的缓存。

## 要重跑，先还原缓存
训练和评测要用的特征、音频、嘴部画面都压缩在 `packed/`（1984 个文件，243 GB 压成 82 GB），原位置上的文件已经删掉。

```
source /home/ma-user/modelarts/user-job-dir/ego_asd/zhao_env.sh      # 会自动进入 code/ 目录
python ../packed/cache_pack.py unpack                 # 全部还原到原位，243 GB，约 10 分钟
python ../packed/cache_pack.py unpack --train         # 只还原特征和 wav 音频，142 GB，不含嘴部画面和 16k 音频
python ../packed/cache_pack.py unpack --only ec/      # 只还原某个目录
python ../packed/cache_pack.py list                   # 看清单
```

- 已经存在的文件会跳过；每个文件还原后都核对 md5，对不上会报 `MD5 MISMATCH`。
- 用完可以再删掉还原出来的文件，`packed/` 一定要留：原始视频已经删了，这是唯一一份。
- `packed/MANIFEST.json` 里，音频和嘴部画面的 md5 算的是内容（采样、像素），不是整个文件。
- 现在有 493 个软链接指向空处，是正常的，不要删：54 个还原后就恢复；439 个（`ego4d/root/egocom720p/`）指向已删的 Ego4D 原视频，重新下载后恢复。
- **已知差别**：`ego4d/root/egocom_audio_only/` 的 439 个 wav 还原后比原文件少 34 字节，少的是文件头里 ffmpeg 写的版本标记（`Lavf61.7.100`）。声音数据逐字节相同，439 个都和原件比过。

## 核对最终版能不能复现
还原全部缓存后运行（只用 CPU，约 13 分钟）：

```
bash /home/ma-user/modelarts/user-job-dir/ego_asd/verify_1216/evalchk.sh <输出目录>
```

再和 `verify_1216/before/` 里的 `snap.json`（随机样本的校验值）、`hota.txt`、`ego4d.txt` 对比，应该只有输出路径不同。
12-16 就是这样核对的：`before` 是清理前跑的，`after` 是移走旧文件、从 `packed/` 还原之后跑的，两边 72 个文件除路径外全部一致，然后才删除。删除记录在 `verify_1216/cleanup_1216.log`。

种子 1 的主要数字（DER 越低越好，HOTA 越高越好）：

| 数据集 | DER | Angle-HOTA |
|---|---|---|
| EasyCom（9 段训练） | 23.0 | 74.4 |
| EgoCom | 36.4 | 65.8 |
| Ego4D，用标注的人脸框 | 59.9 | 不适用 |
| Ego4D，用我们自己检测的人脸框 | 55.2 | 不适用 |

Ego4D 的 DER 是 50 段的平均（官方算法），另外两个是按时间窗算的，不能横着比。

## 有什么
**最终版**
- `percep/P7`、`P7s2`、`P7s3`：第一阶段的权重、训练日志和测试结果，3 个种子。
- `temporal/P7_ctx`、`P7s2_ctx`、`P7s3_ctx`：第二阶段（时间上下文），同上。
- `s1x/P7_s1` 等：第一阶段在各数据集上导出的结果，评测直接读它。`s1x/ASD_*`、`ASDdet_*` 是基线的。`s1x/P1_s1` 和 `J4E9_W3_s1` 只留了一部分，因为基线的文件链接到前者、代码会读后者，不要删。
- `ident/`：身份关联和记忆。论文的表在 `v1206/`（EasyCom、EgoCom）、`v1206_ego4d/`、`v1208_det/`（自己检测的人脸框）、`seeds_1208/`（多种子），每组都有完整模型、去掉各部分的版本和基线。
- `ec/trackgt/`、`ec/trackeval/`：Angle-HOTA 的标准答案和结果。`ego4d/eval/`：Ego4D 官方 mAP。

**基线**
- `avsl_runs/`：我们微调过的 TalkNet 和 Light-ASD。`models/`：各基线的代码和公开权重。
- `audio_only/`、`avtracker/`：纯音频方法和 AVTracker 的结果。它们的运行环境和大权重已删，包列表在 `env_freeze_1216/`，重跑要先重装。

**数据和标注**
- `labels_out/<对话>/`：EgoCom 63 段对话的标注
  - `labels_P<n>.csv`：机位 n 里每张人脸每一帧的状态。speaking（按转写，主标签）、sound（近讲话筒，含笑声）。
  - `frames_P<n>.csv`：机位 n 每一帧的状态。戴眼镜的人在不在说话；画面外有没有人在说话。
  - `identity.json`：每条人脸轨迹是谁。`*.rttm`：说话时段。`summary.json` / `audio_report.json`：检查数字。
  - `work/`：人脸轨迹（含五点关键点）和音频分析结果。`review/`：抽查用的预览片段（11 段对话）。
- `labels_out/_qa/`：全量检查
  - `qa_table.csv`、`qa_flags.txt`：对口型、认不出的人脸、时钟偏差。
  - `mapcheck.json`：转写里的说话人和眼镜的对应关系。
  - `ildcheck.json`：左右声道和人脸位置是否一致。
- `labels_out/_audio_swapped_v1/`：9 段修正前的旧标注，留底。
- `avsl_cache/`、`ec/avsl_cache/`、`ego4d/avsl_cache*/`：三个数据集的缓存。现在只剩标签和小文件，大文件要还原。
- `meta/`：EgoCom 官方元数据 + timelines.json + audio_swap.json。
- `code/`：全部代码。`venv/`：环境（基于 Pytorch-2.7.1，原环境没改）。`third_party/`、`hf/`：第三方代码和权重。

**清理留下的记录**
- `RAW_DATA_LINKS.md`：原始数据去哪里下、怎么下。
- `raw_file_list_1216.tsv.zst`：删掉的原始文件清单和大小。
- `old_versions_records_1216.tar.zst`：旧版本的配置、日志和指标（2984 个小文件）。
- `verify_1216/removed_1216.txt.zst`：移走的文件和目录清单（不含 `packed/` 里那 1984 个）。

## 删了什么，现在做不了什么
- **原始视频和下载的压缩包**：要看画面的事（做演示视频、换一种特征重新提取）得先重新下载。EgoCom 的音频在 `packed/` 里。
- **旧版本（P1–P6 等）的权重**：只剩指标和日志，不能直接再跑。
- **224×224 的整幅画面缓存**：最终版不读它。
- **EasyCom 六麦克风的线**：缓存和结果文件已删，已经放弃的方向。

## 数据集本身的问题（已修正）
EgoCom 里 day_2__con_1（5 个片段）的 1、3 号视频音轨对调了，day_2__con_2（4 个片段）的 1、2 号视频音轨对调了。两个独立检查都指向这一点：
- "自己说话时自己的眼镜最响"：修正前 AUC 0.3–0.5，修正后 0.72–0.85。
- "左右声道和画面里说话人的位置一致"：修正后大部分视角是用自己的音轨时一致性最高。

修正方法：`meta/audio_swap.json` 给这几个视角换上正确的音轨，然后重跑了这 9 段。重新下载 EgoCom 后照样要用这张表。

## 弱信号（11-22 用户看过 3 段的预览：标注正确，不改）
- 对口型偏弱，可能有人认错：day_1__con_4__part1 的 3 号，day_3__con_2 的 3 号（差别很小），day_5__con_5 的 2 号。
- 认不出的人脸偏多：day_4__con_5，122 秒，占人脸时长的 12%。训练时这些人脸直接跳过。

## 重做 EgoCom 标注
先按 `RAW_DATA_LINKS.md` 重新下载视频，再运行 `bash code/labels/run_batch_npu.sh 16 8`：只跑没有 DONE2 的对话。
