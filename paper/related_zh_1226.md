# 2 相关工作（中文稿，12-26，三段版）

结构：ASD 与音视频说话人追踪 / 说话人日志 / 第一人称声源定位，顺序与引言第 2 段一致；前两段末尾说明实验基线，每段说明本文的区别。

**主动说话人检测与音视频说话人追踪。** 主动说话人检测（ASD）判断画面中的每张人脸是否在说话。自 AVA-ActiveSpeaker [Roth2020] 发布以来，这一方向发展迅速 [Alcazar2020, Min2022]。TalkNet [Tao2021] 利用长时时序上下文和音视频交叉注意力；Light-ASD [Liao2023] 以轻量的卷积与循环结构实现实时检测；LoCoNet [Wang2024] 同时建模单个说话人的长时依赖和多个说话人之间的短时交互。EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 进一步提供了佩戴式设备采集的多人对话数据。总体而言，ASD 只回答"这张脸此刻是否在说话"，并不回答"这是谁"。音视频说话人追踪在此基础上为说话人维护跨时间的身份，如 Ego4D 的音视频日志基线 [Grauman2022] 和 AVTrack 中的 AVTracker [AVTrack2026]。但这些方法都以画面中可见的人脸或人体为候选，无法处理视野外的说话人和佩戴者。本文同样利用唇部特征，但结合双耳线索判断语音是否来自视野之外，并借助说话人记忆在说话人离开视野后继续追踪。实验中，我们以 TalkNet、Light-ASD、LoCoNet 和 AVTracker 为基线，并分别报告原始权重和在目标数据上微调后的结果。

**说话人日志。** 说话人日志回答"谁在什么时候说话"，且不受视野限制。pyannote [Bredin2023] 采用分段、嵌入与聚类的模块化流程；DiariZen [Han2025] 在此框架中引入自监督语音表征与端到端神经日志 [Fujita2019]；diart [Coria2021] 则面向低延迟的在线日志。这类方法输出的是匿名标签，既不对应人脸身份，也不含空间位置。将日志结果与 ASD 结合，可以把匿名说话人匹配到画面中的人脸，但视野外的说话人仍无从匹配。实验中，我们以 pyannote、DiariZen 以及 DiariZen 与 TalkNet 的组合为基线，并用经典的 GCC-PHAT [Knapp1976] 为其估计方向。

**第一人称声源定位。** 声源定位回答"声音从哪里来"。Jiang 等人 [Jiang2022] 利用智能眼镜的多通道音频和视频，在 360° 范围内定位活跃说话人，包括视野外的说话人和佩戴者；Zhao 等人 [Zhao2023] 研究了视野外说话人的方向估计；SWL [Yun2024] 通过球面世界坐标表示补偿佩戴者的自身运动。这些方法能给出方向，但不维护说话人身份，无法回答"说话的是谁"。本文的头部运动补偿与 SWL 的动机相近，但其作用对象是记忆中每个说话人的方向，从而在同一个在线框架中同时给出身份与方向。

---

## 参考列表（写英文版时转成 bib；标 * 的写入前再核一遍出处）

- [Roth2020] J. Roth et al., AVA Active Speaker: An Audio-Visual Dataset for Active Speaker Detection, ICASSP 2020.
- [Alcazar2020] J. León Alcázar et al., Active Speakers in Context, CVPR 2020.
- [Min2022] K. Min et al., Learning Long-Term Spatial-Temporal Graphs for Active Speaker Detection (SPELL), ECCV 2022.
- [Tao2021] R. Tao et al., Is Someone Speaking? Exploring Long-term Temporal Features for Audio-visual Active Speaker Detection (TalkNet), ACM MM 2021.
- [Liao2023] J. Liao et al., A Light Weight Model for Active Speaker Detection (Light-ASD), CVPR 2023.
- [Wang2024] X. Wang, F. Cheng, G. Bertasius, LoCoNet: Long-Short Context Network for Active Speaker Detection, CVPR 2024.
- [Donley2021] J. Donley et al., EasyCom: An Augmented Reality Dataset to Support Algorithms for Easy Communication in Noisy Environments, arXiv 2107.04174, 2021.
- [Northcutt2020] C. Northcutt et al., EgoCom: A Multi-person Multi-modal Egocentric Communications Dataset, TPAMI 2020.
- [Grauman2022] K. Grauman et al., Ego4D: Around the World in 3,000 Hours of Egocentric Video, CVPR 2022.
- [AVTrack2026] AVTrack, ICML 2026, arXiv 2606.02724（作者、标题写入前核对）.
- [Bredin2023] H. Bredin, pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe, Interspeech 2023.
- [Han2025] J. Han et al., Leveraging Self-Supervised Learning for Speaker Diarization (DiariZen), ICASSP 2025.
- [Fujita2019] Y. Fujita et al., End-to-End Neural Speaker Diarization with Permutation-Free Objectives, Interspeech 2019.
- [Coria2021] J. M. Coria et al., Overlap-Aware Low-Latency Online Speaker Diarization Based on End-to-End Local Segmentation, ASRU 2021.
- [Knapp1976] C. Knapp, G. Carter, The Generalized Correlation Method for Estimation of Time Delay, IEEE TASSP 1976.
- [Jiang2022] H. Jiang, C. Murdock, V. K. Ithapu, Egocentric Deep Multi-Channel Audio-Visual Active Speaker Localization, CVPR 2022.
- [Zhao2023]* J. Zhao et al., Audio Visual Speaker Localization from EgoCentric Views, arXiv 2309.16308, 2023（标题待核）.
- [Yun2024] H. Yun et al., Spherical World-Locking for Audio-Visual Localization in Egocentric Videos, ECCV 2024.
