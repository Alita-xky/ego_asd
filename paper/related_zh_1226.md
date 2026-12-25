# 2 相关工作（中文稿，12-26，两段版）

写法：两段，第一段讲"谁在说话"这条线（ASD、日志、音视频追踪），第二段讲"在哪里"这条线（第一人称声源定位）；每段先概括，再点出在本任务上缺什么，段末一句说明本文的区别。原来的"身份关联与记忆"一段删去，相应引用一并去掉。

**说话人检测、日志与追踪。** 主动说话人检测（ASD）判断画面中的每张人脸是否在说话。自 AVA-ActiveSpeaker [Roth2020] 发布以来，后续工作通过建模多个候选人之间的关系 [Alcazar2020, Min2022]、长时时序上下文与跨模态交互 [Tao2021, Wang2024] 以及轻量化设计 [Liao2023] 不断提升性能，EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 则将这一问题带到第一人称对话场景。然而，ASD 以画面中检测到的人脸为候选，无法处理视野外的说话人和佩戴者。说话人日志不受视野限制，包括基于说话人嵌入聚类的模块化流程 [Bredin2023]、端到端神经日志 [Fujita2019, Han2025] 和低延迟的在线日志 [Coria2021]，但其输出是匿名标签，不对应人脸身份和空间位置。音视频日志与追踪将语音与画面中的人脸或人体轨迹关联 [Gebru2018, Ban2021, Xu2022]，例如 Ego4D 的音视频日志基线结合了 ASD 与音频日志，AVTrack [AVTrack2026] 以分割掩码追踪画面中发声的人；但这些方法的身份仍主要来自可见的人脸或人体，说话人一旦离开视野便难以继续关联。与之不同，本文的显式说话人记忆在说话人可见时同时记录其人脸、声纹和方向，使其离开视野后仍能依据声纹被识别。

**第一人称声源定位。** 声音事件定位与检测 [Adavanne2019, Shimada2023] 估计声源的类别与方向，近年的工作将其扩展到第一人称视角。Jiang 等人 [Jiang2022] 利用智能眼镜的多通道音频与视频，在 360° 范围内定位活跃说话人，包括视野外的说话人和佩戴者；Zhao 等人 [Zhao2023] 研究了视野外说话人的方向估计；SWL [Yun2024] 通过球面世界坐标表示补偿佩戴者的自身运动。这些方法回答了"声音从哪里来"，但不维护说话人身份，无法回答"说话的是谁"，也无法在说话人离开再回来时将其关联为同一个人。本文将定位与身份结合起来：感知模型逐脸检验双耳线索与人脸方向是否一致，说话人记忆则通过头部运动补偿持续更新每个说话人的方向。

---

## 参考列表（写英文版时转成 bib；标 * 的写入前再核一遍出处）

- [Roth2020] J. Roth et al., AVA Active Speaker: An Audio-Visual Dataset for Active Speaker Detection, ICASSP 2020.
- [Alcazar2020] J. León Alcázar et al., Active Speakers in Context, CVPR 2020.
- [Min2022] K. Min et al., Learning Long-Term Spatial-Temporal Graphs for Active Speaker Detection (SPELL), ECCV 2022.
- [Tao2021] R. Tao et al., Is Someone Speaking? Exploring Long-term Temporal Features for Audio-visual Active Speaker Detection (TalkNet), ACM MM 2021.
- [Wang2024] X. Wang, F. Cheng, G. Bertasius, LoCoNet: Long-Short Context Network for Active Speaker Detection, CVPR 2024.
- [Liao2023] J. Liao et al., A Light Weight Model for Active Speaker Detection (Light-ASD), CVPR 2023.
- [Donley2021] J. Donley et al., EasyCom: An Augmented Reality Dataset to Support Algorithms for Easy Communication in Noisy Environments, arXiv 2107.04174, 2021.
- [Northcutt2020] C. Northcutt et al., EgoCom: A Multi-person Multi-modal Egocentric Communications Dataset, TPAMI 2020.
- [Grauman2022] K. Grauman et al., Ego4D: Around the World in 3,000 Hours of Egocentric Video, CVPR 2022.
- [Bredin2023] H. Bredin, pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe, Interspeech 2023.
- [Fujita2019] Y. Fujita et al., End-to-End Neural Speaker Diarization with Permutation-Free Objectives, Interspeech 2019.
- [Han2025] J. Han et al., Leveraging Self-Supervised Learning for Speaker Diarization (DiariZen), ICASSP 2025.
- [Coria2021] J. M. Coria et al., Overlap-Aware Low-Latency Online Speaker Diarization Based on End-to-End Local Segmentation, ASRU 2021.
- [Gebru2018] I. D. Gebru et al., Audio-Visual Speaker Diarization Based on Spatiotemporal Bayesian Fusion, TPAMI 2018.
- [Ban2021]* Y. Ban et al., Variational Bayesian Inference for Audio-Visual Tracking of Multiple Speakers, TPAMI（年份待核）.
- [Xu2022]* E. Z. Xu et al., AVA-AVD: Audio-Visual Speaker Diarization in the Wild, ACM MM 2022（会议待核）.
- [AVTrack2026] AVTrack, ICML 2026, arXiv 2606.02724（作者、标题写入前核对）.
- [Adavanne2019] S. Adavanne et al., Sound Event Localization and Detection of Overlapping Sources Using Convolutional Recurrent Neural Networks, IEEE JSTSP 2019.
- [Shimada2023] K. Shimada et al., STARSS23: An Audio-Visual Dataset of Spatial Recordings of Real Scenes with Spatiotemporal Annotations of Sound Events, NeurIPS 2023 Datasets and Benchmarks.
- [Jiang2022] H. Jiang, C. Murdock, V. K. Ithapu, Egocentric Deep Multi-Channel Audio-Visual Active Speaker Localization, CVPR 2022.
- [Zhao2023]* J. Zhao et al., Audio Visual Speaker Localization from EgoCentric Views, arXiv 2309.16308, 2023（标题待核）.
- [Yun2024] H. Yun et al., Spherical World-Locking for Audio-Visual Localization in Egocentric Videos, ECCV 2024.
