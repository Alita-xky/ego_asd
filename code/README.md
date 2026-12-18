# 代码说明

运行前先 `source ../zhao_env.sh`，然后 `python -m avsl.<文件名>`。每个文件开头都写了作用和用法。

## `avsl/`：按用途分

**最终版主流程**

| 文件 | 作用 |
|---|---|
| `perception.py` | 第一步：每 0.2 秒一格的判断，训练和导出 |
| `temporal.py` | 第二步：结合前后 3 秒修正 |
| `ident_link.py` | 用人脸把断开的片段连成同一个人 |
| `ident_train.py` | 训练声音比对用的小投影层（`ident/proj1`） |
| `ident.py` | 第三、四步：认人、记位置、输出方向 |
| `joint_zhao.py` `zhao_data.py` | 三个数据集的路径设置和读取 |
| `zhao_model.py` `zhao_dolphin.py` `zhao_ref.py` `train_zhao.py` `data.py` | 上面几个文件要用的网络零件和工具 |

**打分**

| 文件 | 作用 |
|---|---|
| `track_eval.py` | 按方向算的 HOTA |
| `ego4d_der.py` `ego4d_eval.py` `ava_eval.py` | Ego4D 官方 DER 和 mAP（mAP 借用 AVA 的官方脚本） |
| `ident_gt.py` `ec_track_gt.py` `egocom_track_gt.py` | 生成标准答案 |
| `loc_eval.py` | 按已有论文的方式算定位误差 |

**准备数据和特征**（结果都在 `packed/`，一般不用再跑）

| 文件 | 作用 |
|---|---|
| `prep.py` `easycom_prep.py` `ec_split9.py` `ego4d_prep.py` | 三个数据集转成统一格式 |
| `ego4d_det.py` | Ego4D 用自己检测的人脸 |
| `dolphin_feats.py` `whisper_feats.py` `spk_feats.py` `arc_feats.py` | 嘴部、语音、声音、人脸特征 |
| `ec_az_labels.py` `video_yaw.py` `video_yaw_egocom.py` | 方向标签；从视频估计转头 |
| `s1_export.py` | 旧的第一步导出；`s1x/J4E9_W3_s1/idx` 由它生成 |

**基线**

| 文件 | 作用 |
|---|---|
| `asd_crops.py` `asd_infer.py` `asd_finetune.py` `loconet_infer.py` | TalkNet、Light-ASD、LoCoNet |
| `asd_to_s1.py` `asd_table.py` | 把它们的分数接到我们后面的步骤；列表对比 |
| `ec_avtrack_data.py` `avtrack_ego_data.py` `avtracker_to_tracks.py` `avtracker_to_ego4d_pred.py` | AVTracker |
| `avrnet.py` `gatefusion_egocom.py` | AVR-Net、GateFusion |

**分析**：`audit_1205.py` `audit_1205b.py` `audit_1206_val.py` `cond_analysis.py` `ident_diag.py` `miss_breakdown.py` `analyze.py` `hard_eval.py` `hard_boot.py` `smooth_check.py` `ego4d_smooth.py` `ego4d_kpsflag.py` `ego4d_subset_eval.py` `baselines.py` `face_baseline.py` `zhao_checks.py`

**已放弃的方向**：`ava_prep.py` `ava_fwd.py`（AVA），`avtrack_prep.py` `avt_ap.py` `avt_hota.py` `avt_sam3.py`（AVTrack），`avhubert_feats.py`，`dolphin_ft.py`（微调嘴部特征），`gcc_cache.py`（六麦克风），`easycom_dense.py`，`sep_embed.py` `sep_spk_feats.py`（先分离再认声音），`models.py` `train.py`（最早的复现）

## 其他目录
- `labels/`：EgoCom 标注流程，入口是 `run_batch_npu.sh`。
- `setup/`：装环境和下载。`tools/`：租用机器时传文件用的脚本。
