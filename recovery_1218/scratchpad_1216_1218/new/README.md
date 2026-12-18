# 第一视角说话人检测（ego_asd）

戴着眼镜录下的多人对话里，每 0.2 秒回答三件事：**谁在说话、他是谁、他在哪个方向**。戴眼镜的人自己和画面外的人都算。

| 想知道什么 | 看哪里 |
|---|---|
| 做到哪了、方法、主表、哪些结论站得住、名字都是什么意思 | `docs/项目总览.md` |
| 所有结果的数字：最终方法的每一步、每个消融、三个种子、纯音频对照；旧版本结果在附录 | `docs/结果大全.md` |
| 怎么重跑评测、怎么重新训练 | `docs/复现.md` |
| 数据和标注怎么来的、有什么问题 | `docs/数据与标注.md` |
| 原始数据去哪下载 | `docs/RAW_DATA_LINKS.md` |
| 每个代码文件干什么 | `code/README.md` |

这里是主版本（服务器 `/home/ma-user/modelarts/user-job-dir/ego_asd`，永久盘）。Mac 上的 `~/ego_asd` 只有代码和文档的副本，外加论文表格和汇报。

## 目录

| 类别 | 目录 | 说明 |
|---|---|---|
| **最终版** | `percep/` `temporal/` | 第一步、第二步的权重和日志，各 3 个种子 |
| | `s1x/` | 第一步导出的逐窗口结果，评测直接读；`ASD_*`、`ASDdet_*` 是基线的 |
| | `ident/` | 认人和定方向的结果。论文数字在 `v1206/`、`v1206_ego4d/`、`v1208_det/`、`seeds_1208/` |
| | `ec/trackeval/` `ego4d/eval/` | 打分结果（HOTA、Ego4D 官方 mAP） |
| **基线** | `avsl_runs/` `asd_cache/` `models/` | 重训过的 TalkNet、Light-ASD；各基线的分数、代码和权重 |
| | `audio_only/` `avtracker/` | 纯音频方法、AVTracker |
| **数据** | `packed/` | 压缩好的缓存，**唯一一份，不能删** |
| | `labels_out/` `meta/` `egocom/` | EgoCom 的标注和元数据 |
| | `ec/` `easycom/` | EasyCom（`ec` 是处理后的，`easycom` 是官方标注） |
| | `ego4d/` `ava/` | Ego4D；AVA 只剩标注，最终版不用 |
| | `avsl_cache/` `dfeat_pre/` `wfeat/` `sfeat/` | EgoCom 缓存的原位置，平时基本是空的，还原后才有内容 |
| **环境** | `code/` `venv/` `pylib/` `third_party/` `hf/` `zhao_env.sh` | 代码和运行环境 |
| **记录** | `docs/` `records/` `verify_1216/` `base_pipeline.log` | 文档、清理记录、复现核对、所有实验的总日志 |
| **旧东西** | `history/` | 最终版用不到的脚本、日志和旧结果，平时不用看 |

代码里的路径是写死的，上面这些目录不要改名或移动。
