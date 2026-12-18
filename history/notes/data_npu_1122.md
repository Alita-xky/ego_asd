# EgoCom 说话人标注 + 训练缓存（NPU 服务器，2026-11-22）

全部在 /home/ma-user/modelarts/user-job-dir/ego_asd（永久盘，不会被清）。

## 有什么
- `labels_out/<对话>/`：63 段对话的标注
  - `labels_P<n>.csv`：机位 n 里每张人脸每一帧的状态。speaking（按转写，主标签）、sound（近讲话筒，含笑声）。
  - `frames_P<n>.csv`：机位 n 每一帧的状态。戴眼镜的人在不在说话；画面外有没有人在说话。
  - `identity.json`：每条人脸轨迹是谁。`*.rttm`：说话时段。`summary.json` / `audio_report.json`：检查数字。
  - `work/`：人脸轨迹（含五点关键点）和音频分析结果。`review/`：抽查用的预览片段（8 段对话）。
- `labels_out/_qa/`：全量检查
  - `qa_table.csv`、`qa_flags.txt`：对口型、认不出的人脸、时钟偏差。
  - `mapcheck.json`：转写里的说话人和眼镜的对应关系。
  - `ildcheck.json`：左右声道和人脸位置是否一致。
- `labels_out/_audio_swapped_v1/`：9 段修正前的旧标注，留底。
- `avsl_cache/<对话>/P<n>/`：训练缓存（132 GB）。16k 双声道音频、每 5 帧一张 224 画面、每张人脸的 96x96 嘴部图、标签。
- `egocom/`：原始数据（视频、音频、官方仓库）。`meta/`：官方元数据 + timelines.json + audio_swap.json。
- `code/`：全部代码。`venv/`：环境（基于 Pytorch-2.7.1，原环境没改）。`models/`、`third_party/`、`hf/`：模型和权重。

## 数据集本身的问题（已修正）
EgoCom 里 day_2__con_1（5 个片段）的 1、3 号视频音轨对调了，day_2__con_2（4 个片段）的 1、2 号视频音轨对调了。两个独立检查都指向这一点：
- "自己说话时自己的眼镜最响"：修正前 AUC 0.3–0.5，修正后 0.72–0.85。
- "左右声道和画面里说话人的位置一致"：修正后大部分视角是用自己的音轨时一致性最高。

修正方法：`meta/audio_swap.json` 给这几个视角换上正确的音轨，然后重跑了这 9 段。

## 还没确认的（建议看一眼）
- 对口型偏弱，可能有人认错：day_1__con_4__part1 的 3 号，day_3__con_2 的 3 号（差别很小），day_5__con_5 的 2 号。
- 认不出的人脸偏多：day_4__con_5，122 秒，占人脸时长的 12%。训练时这些人脸直接跳过。

## 重跑
`bash code/labels/run_batch_npu.sh 16 8`：只跑没有 DONE2 的对话。
