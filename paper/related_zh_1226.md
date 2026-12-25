# 2 相关工作（中文稿，12-26，短版）

**主动说话人检测与音视频说话人追踪。** 主动说话人检测（ASD）利用唇动与语音的同步，判断画面中每张人脸是否在说话，如 TalkNet [Tao2021]、LoCoNet [Wang2024] 和 Light-ASD [Liao2023]。在 EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 等第一人称数据集上，Ego4D 基线 [Grauman2022] 和 AVTracker [AVTrack2026] 进一步沿时间关联 ASD 结果，得到说话人轨迹。但这些方法只能处理画面中可见的人，无法覆盖视野外的说话人和佩戴者；本文的感知模型借助双耳线索，判断语音来自可见人脸、佩戴者还是视野之外。

**说话人日志。** 说话人日志仅凭音频回答"谁在什么时候说话"，如 pyannote [Bredin2023]、DiariZen [Han2025] 和在线的 diart [Coria2021]。由于只依据声音的相似性聚类，其输出是匿名标签，既不对应人脸，也没有方向；与 ASD 对齐可以为可见的说话人找到人脸，但只在视野外说话的人仍得不到身份。本文的说话人记忆在说话人可见时记下其声纹、人脸和方向，此后仅凭声音即可认出他。

**第一人称声源定位。** 声源定位回答"声音从哪里来" [Knapp1976]。在第一人称视角下，Jiang 等人 [Jiang2022] 和 Zhao 等人 [Zhao2023] 定位视野外的说话人，SWL [Yun2024] 进一步补偿佩戴者的头部运动。这些方法只给出每一时刻的声源方向，不判断其是否属于同一个人；本文的说话人记忆则按头部转动更新每个人的方向，使定位结果与身份对应。

---

## 参考列表（写英文版时转成 bib；标 * 的写入前再核一遍出处）

- [Tao2021] R. Tao et al., Is Someone Speaking? Exploring Long-term Temporal Features for Audio-visual Active Speaker Detection (TalkNet), ACM MM 2021.
- [Liao2023] J. Liao et al., A Light Weight Model for Active Speaker Detection (Light-ASD), CVPR 2023.
- [Wang2024] X. Wang, F. Cheng, G. Bertasius, LoCoNet: Long-Short Context Network for Active Speaker Detection, CVPR 2024.
- [Donley2021] J. Donley et al., EasyCom: An Augmented Reality Dataset to Support Algorithms for Easy Communication in Noisy Environments, arXiv 2107.04174, 2021.
- [Northcutt2020] C. Northcutt et al., EgoCom: A Multi-person Multi-modal Egocentric Communications Dataset, TPAMI 2020.
- [Grauman2022] K. Grauman et al., Ego4D: Around the World in 3,000 Hours of Egocentric Video, CVPR 2022.
- [AVTrack2026] AVTrack, ICML 2026, arXiv 2606.02724（作者、标题写入前核对）.
- [Bredin2023] H. Bredin, pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe, Interspeech 2023.
- [Han2025] J. Han et al., Leveraging Self-Supervised Learning for Speaker Diarization (DiariZen), ICASSP 2025.
- [Coria2021] J. M. Coria et al., Overlap-Aware Low-Latency Online Speaker Diarization Based on End-to-End Local Segmentation, ASRU 2021.
- [Knapp1976] C. Knapp, G. Carter, The Generalized Correlation Method for Estimation of Time Delay, IEEE TASSP 1976.
- [Jiang2022] H. Jiang, C. Murdock, V. K. Ithapu, Egocentric Deep Multi-Channel Audio-Visual Active Speaker Localization, CVPR 2022.
- [Zhao2023]* J. Zhao et al., Audio Visual Speaker Localization from EgoCentric Views, arXiv 2309.16308, 2023（标题待核）.
- [Yun2024] H. Yun et al., Spherical World-Locking for Audio-Visual Localization in Egocentric Videos, ECCV 2024.
