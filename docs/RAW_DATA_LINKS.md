# 原始数据下载链接（2026-12-16 整理，链接当天都验证过能访问，Ego4D 除外）

服务器上的原始视频已经删掉，只留了标注。需要时按下面重新下载。
删除前每个文件的路径和大小在 `records/raw_file_list_1216.tsv.zst`（`zstd -dc` 查看），下载完可以对照。
本文里的路径都从项目根目录算起。

| 数据集 | 大小 | 最终版用没用 | 下载地址 | 权限 |
|---|---|---|---|---|
| EgoCom | 110 GB（59 个压缩包） | 用 | https://github.com/facebookresearch/EgoCom-Dataset/releases/tag/v1.0 | 公开 |
| EasyCom | 71 GB（33 个分卷） | 用 | https://github.com/facebookresearch/EasyComDataset/releases/tag/v1.0.0 | 公开 |
| Ego4D 音视频子集 | 20.5 GB（439 段） | 用 | https://ego4d.dev （Lab22 平台，v2_1） | 要账号和 API key |
| AVA-ActiveSpeaker | 30 GB（153 段） | 不用 | 视频 https://s3.amazonaws.com/ava-dataset/trainval/<文件名> | 公开 |
| AVTrack | 14 GB（2 个 zip） | 不用 | https://huggingface.co/datasets/FudanCVL/AVTrack | HF 上点同意 |
| MCoRec | 27 GB（dev 两个 zip） | 不用 | https://huggingface.co/datasets/MCoRecChallenge/MCoRec | HF 上人工审批，已批过 |

## 具体怎么下

**EgoCom**：要 `egocom720p.tar.gz.*` 和 `egocom_audio_only.tar.gz.*`。文件名和大小在 `egocom/manifest.txt`，脚本 `egocom/bin/egodl.py`（自动走国内镜像、核对大小、解压）。
音频已经无损存在 `packed/egocom/`，只有要看画面时才需要重下视频。
注意：官方有 9 段的左右机位音频放反了，修正表是 `meta/audio_swap.json`，重下后照样要用。

**EasyCom**：脚本 `easycom/dl2.sh` 下载，`easycom/extract.sh` 解压。六麦克风的原始音频也在这里面，删掉的 `ec/root/easycom_array` 由 `python -m avsl.easycom_prep --array` 重新生成。

**Ego4D**：`pip install lab22`，设置环境变量 `LAB22_API_KEY`（原来的 key 到 2027-02-25 过期，没有存在服务器上）。
先试运行，看到 439 个文件、20.5 GB 就对了：
`lab22 download ego4d --parts clips --benchmarks AV --splits train val -o ego4d --dry-run`
这条参数是事后补写的，没有实际跑过。标注（av_train / av_val）还在 `ego4d/v2/annotations`。

**AVA**：标注 https://research.google.com/ava/download/ava_activespeaker_train_v1.0.tar.bz2 和 `..._val_v1.0.tar.bz2`（也留在 `ava/annotations`）。
视频文件名见 `records/raw_file_list_1216.tsv.zst` 里的 `ava/clips/`，扩展名以 https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt 为准。只截取第 895 秒起的 910 秒，脚本 `ava/ava_dl.sh`。

**AVTrack / MCoRec**：`history/other_datasets/` 里的 `avtrack/dl.sh`、`avtrack/dl2.sh`、`mcorec/dl.sh`，要先登录有权限的 HF 账号。
