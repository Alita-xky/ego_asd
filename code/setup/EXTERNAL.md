# 第三方代码（不进仓库，按下面重新 clone）

| 目录 | 来源 | 当时的 commit | 我们改过的文件 |
|---|---|---|---|
| external/EgoCom-Dataset | https://github.com/facebookresearch/EgoCom-Dataset.git | 67f439f | 0 |
| external/baselines_src/Ego4d_TalkNet_ASD | https://github.com/zcxu-eric/Ego4d_TalkNet_ASD.git | ab9f345 | 0 |
| external/baselines_src/GateFusion | https://github.com/Orpheusown/GateFusion.git | cb57a5d | 0 |
| external/baselines_src/LoCoNet_ASD | https://github.com/SJTUwxz/LoCoNet_ASD.git | 68d90c8 | 0 |
| external/baselines_src/TalkNet-ASD | https://github.com/TaoRuijie/TalkNet-ASD.git | 6d68214 | 0 |
| external/third_party/Light-ASD | https://github.com/Junhua-Liao/Light-ASD.git | ed38c23 | 0 |
| external/third_party/dolphin | https://github.com/JusperLee/Dolphin.git | 9ff6f79 | 0 |
| external/third_party/zhao | https://github.com/KawhiZhao/Egocentric-Audio-Visual-Speaker-Localization.git | 123fa57 | 0 |

- external/baselines_src/weights（313 MB）：TalkNet / LoCoNet / Light-ASD 的公开权重，从各仓库 README 的链接重下。
- 第三方代码都没有改动（12-18 核对）；对 Zhao 模型的移植在我们自己的 `code/avsl/zhao_model.py`、`zhao_data.py` 里。
