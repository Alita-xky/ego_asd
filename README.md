# 第一视角说话人检测（ego_asd）

智能眼镜的第一视角视频里判断"谁在说话、是谁、在哪个方向"，数据集 EgoCom、EasyCom、Ego4D。目标会议 Interspeech 2027。

**2026-12-18 起这个仓库就是主版本。** 原来的主版本在华为 ModelArts 服务器上，12-18 实例丢失，数据、特征、模型全部没了，只有代码、文档和结果记录保住了。丢了什么、还剩什么、怎么重建，见 `recovery_1218/README.md`。

想了解项目，先看 `docs/项目总览.md`；所有实验数字在 `docs/结果大全.md`。

| 目录 | 内容 |
|---|---|
| `code/avsl/` | 方法代码。最终方法 P7（perception → temporal → ident）、干净版 C1（memory.py 记忆表）、一步合并的因果模型 C2（stream.py）。`code/README.md` 有逐文件说明 |
| `code/labels/` | EgoCom 说话人自动标注流程 |
| `code/setup/` | 装环境、下数据、部署脚本；`EXTERNAL.md` 列出要 clone 的第三方代码和 commit |
| `docs/` | 项目总览、复现步骤、数据与标注、原始数据链接、干净版计划、结果大全 |
| `recovery_1218/` | 服务器丢失后找回的东西：服务器端脚本（`server_scripts/`）、12-16 的结果快照（`scratchpad_1216_1218/res/`）、EgoCom 音轨修正表（`meta/`） |
| `paper/` | 论文表格和数字 |
| `slides/` | 三次汇报：11-23、12-01、12-03 |
| `notes/` | 相关工作调研 |
| `history/` | 早期试标注和旧笔记 |

不在仓库里：`external/`（第三方代码 1.4 GB，按 `code/setup/EXTERNAL.md` 重新 clone）、`.venv`、原始数据、特征、模型权重。

## 重建顺序

1. 环境：`code/setup/setup_npu.sh`（Ascend）或 `rebuild_env.sh`，再 `recovery_1218/server_scripts/zhao_env.sh`。
2. 数据：`docs/RAW_DATA_LINKS.md`。EgoCom、EasyCom 公开；Ego4D 要 Lab22 账号。
3. 标注与格式：EgoCom 跑 `code/labels/run_batch_npu.sh`（先把 `recovery_1218/meta/audio_swap.json` 放到 `$R/meta/`）；EasyCom、Ego4D 用 `avsl/easycom_prep.py`、`avsl/ego4d_prep.py`。
4. 特征：`dolphin_feats.py`、`whisper_feats.py`、`spk_feats.py`、`arc_feats.py`。
5. 训练和评测：C2 用 `recovery_1218/server_scripts/clean_C2.sh` + `clean_C2_eval.sh`；P7 对照用 `seed_chain.sh`。

`docs/复现.md` 有原来每一步的耗时。
