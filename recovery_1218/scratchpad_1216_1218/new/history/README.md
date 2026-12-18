# 旧东西

最终版用不到的脚本、日志和旧结果，2026-12-16 从各处搬来，没有删改。原来的位置见 `../records/tidy_1216.tsv`。

| 目录 | 原来在 | 内容 |
|---|---|---|
| `root_scripts/` `root_logs/` | 根目录 | 11-22 到 11-30 各批实验的启动脚本和日志 |
| `percep/` | `percep/` | P1–P8 的后续流程脚本。`after_P7.sh` 开头的注释是从别的版本抄来的，不准；最终版以 `percep/seed_chain.sh` 为准 |
| `ident/` `ident_tracks/` | `ident/` | 定稿之前的认人实验、消融和分析（含 12-05 的检查 `audit1205`） |
| `ec/` `ec_trackeval/` | `ec/` | EasyCom 的旧流程，定稿前的 HOTA 分数；`spatial_memory_check.py` 是"记住位置"这个想法的依据。`egocom_v2_*`、`ego_*` 等旧分数不要引用 |
| `ego4d/` `avtracker/` `code/` | 同名目录 | 旧流程、排错脚本、代码旧版本 |
| `other_datasets/` | 根目录 | AVTrack、MCoRec 的下载脚本和元数据 |

这些脚本里的路径还是原来的，很多依赖的文件也已经删了，只能当记录看，不能直接跑。
