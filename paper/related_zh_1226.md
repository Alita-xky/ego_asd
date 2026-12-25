# 2 相关工作（中文稿，12-26）

写法：四段，每段开头加粗小标题；先概括这条线做了什么，再点出它在本任务上缺什么；段末一句说明本文与之的区别。[key] 对应文末参考列表。

**主动说话人检测。** 主动说话人检测（ASD）判断画面中的每张人脸是否在说话。AVA-ActiveSpeaker [Roth2020] 的发布推动了这一方向的快速发展，后续工作从多个方面加以改进：建模同一画面中多个候选人之间的关系 [Alcazar2020, Min2022]，利用长时时序上下文与跨模态交互 [Tao2021, Wang2024]，以及面向实时应用的轻量化设计 [Liao2023]。在第一人称场景中，EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 提供了佩戴式相机下的对话数据，ASD 也被用作这些场景中说话人分析的基础模块。然而，ASD 以画面中检测到的人脸为候选，对视野外的说话人和佩戴者无法作出判断；许多方法还依赖整条人脸轨迹的前后文，难以直接用于在线场景。本文同样利用唇部视觉特征，但将其与双耳空间线索结合，使模型能够判断语音来自可见人脸、佩戴者还是视野之外。

**说话人日志与音视频说话人追踪。** 说话人日志回答"谁在什么时候说话"，主流方法包括基于说话人嵌入聚类的模块化流程 [Bredin2023] 和端到端神经日志 [Fujita2019, Han2025]，也有工作研究低延迟的在线日志 [Coria2021]。这类方法不受视野限制，但输出的是匿名说话人标签，不与人脸身份和空间位置对应。音视频日志与追踪进一步引入视觉信息，将语音片段与画面中的人脸或人体轨迹关联 [Gebru2018, Ban2021, Xu2022]；Ego4D 的音视频日志基线将 ASD 与音频日志结合 [Grauman2022]，AVTrack [AVTrack2026] 则以分割掩码的形式追踪画面中发声的人。这些方法提供的身份主要来自可见的人脸或人体，说话人离开视野后，其语音要么无法归属，要么只能得到匿名标签。与之不同，本文在说话人可见时将人脸、声纹和方向一并写入记忆，使其离开视野后仍能被识别。

**第一人称声源定位。** 声音事件定位与检测 [Adavanne2019, Shimada2023] 估计声源的类别与方向，近年的工作将其扩展到第一人称视角。Jiang 等人 [Jiang2022] 利用智能眼镜的多通道音频与视频，在 360° 范围内定位活跃说话人，包括视野外的说话人和佩戴者；Zhao 等人 [Zhao2023] 研究了视野外说话人的方向估计；SWL [Yun2024] 通过球面世界坐标表示补偿佩戴者的自身运动。这些方法能够回答"声音从哪里来"，但不维护说话人身份，无法回答"说话的是谁"，也无法在说话人离开再回来时将其关联为同一个人。本文的头部运动补偿与 SWL 的动机相近，但其作用对象是记忆中每个说话人的方向，从而把定位与身份结合起来。

**身份关联与记忆。** 多目标追踪通常依靠外观特征在帧间关联检测结果 [Wojke2017, Zhang2022]；视频中的人物聚类则结合人脸、人体和声音等多种线索 [Brown2021]；长视频理解中的记忆机制用于在目标暂时消失后重新找回它 [Cheng2022]。本文的说话人记忆借鉴了这些思想，但面向在线第一人称对话：说话人可见时依据人脸关联，不可见时依据声纹关联，并随佩戴者的头部转动更新其方向。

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
- [Wojke2017] N. Wojke et al., Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT), ICIP 2017.
- [Zhang2022] Y. Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022.
- [Brown2021] A. Brown, V. Kalogeiton, A. Zisserman, Face, Body, Voice: Video Person-Clustering with Multiple Modalities, ICCV Workshops 2021.
- [Cheng2022] H. K. Cheng, A. G. Schwing, XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model, ECCV 2022.
