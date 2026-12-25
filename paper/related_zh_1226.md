# 2 相关工作（中文稿，12-26，三段版）

写法参考 Light-ASD、Ryan CVPR23、SWL ECCV24 的相关工作：每段按发展脉络叙述（基准 → 方法 → 扩展），用一句"然而……"点出共同的局限，最后用"与之不同，本文……"说明本文做了什么，不写"与某工作相近"。

**主动说话人检测与音视频说话人追踪。** 本文的任务建立在主动说话人检测（ASD）的研究基础之上。ASD 判断画面中的每张人脸是否在说话；AVA-ActiveSpeaker [Roth2020] 提供了首个大规模基准，推动了深度学习方法的快速发展：TalkNet [Tao2021] 引入长时时序上下文与音视频交叉注意力，Light-ASD [Liao2023] 以轻量结构实现实时检测，LoCoNet [Wang2024] 进一步建模说话人自身的长时依赖与说话人之间的交互。随着 EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 等第一人称数据集的出现，这一问题被扩展到佩戴式设备上的多人对话。在 ASD 之上，音视频说话人追踪进一步为说话人维护跨时间的身份，如 Ego4D 的音视频日志基线 [Grauman2022] 和 AVTracker [AVTrack2026]。然而，这些方法都以画面中检测到的人脸或人体为候选，隐含地假设说话人是可见的，因而无法处理视野外的说话人和佩戴者。与之不同，本文不作这一假设，而是将每段语音归属到某张可见人脸、佩戴者或视野之外。

**说话人日志。** 说话人日志回答"谁在什么时候说话"，不依赖视觉，因而不受视野限制。主流方法包括基于分段、嵌入与聚类的模块化流程 pyannote [Bredin2023]，以及将端到端神经日志 [Fujita2019] 与自监督语音表征相结合的 DiariZen [Han2025]；diart [Coria2021] 则将日志推进到低延迟的在线场景。然而，日志输出的是匿名标签，既不对应人脸身份，也不包含空间位置；即便与 ASD 结合，也只能把匿名说话人匹配到画面中的人脸，视野外的说话人仍然没有身份。与之不同，本文的说话人记忆将声纹与此前观测到的人脸和方向关联起来，使视野外的语音也能在线地归属到具体的人，并给出其方向。

**第一人称声源定位。** 另一类工作关注说话人在空间中的位置。传统方法利用多通道音频的到达时间差估计声源方向 [Knapp1976]。Jiang 等人 [Jiang2022] 将声源定位扩展到第一人称视角，利用智能眼镜的多通道音频与视频，在 360° 范围内定位活跃说话人，包括视野外的说话人和佩戴者；Zhao 等人 [Zhao2023] 研究了视野外说话人的方向估计；SWL [Yun2024] 进一步通过球面世界坐标表示补偿佩戴者的自身运动。然而，这些方法只回答"声音从哪里来"，不区分说话人身份，无法判断不同时刻、不同方向上的语音是否属于同一个人。与之不同，本文要求同时回答"是谁"与"在哪"：说话人记忆为每个人保存方向，并随头部运动持续更新，使定位结果始终与身份绑定。

---

## 参考列表（写英文版时转成 bib；标 * 的写入前再核一遍出处）

- [Roth2020] J. Roth et al., AVA Active Speaker: An Audio-Visual Dataset for Active Speaker Detection, ICASSP 2020.
- [Tao2021] R. Tao et al., Is Someone Speaking? Exploring Long-term Temporal Features for Audio-visual Active Speaker Detection (TalkNet), ACM MM 2021.
- [Liao2023] J. Liao et al., A Light Weight Model for Active Speaker Detection (Light-ASD), CVPR 2023.
- [Wang2024] X. Wang, F. Cheng, G. Bertasius, LoCoNet: Long-Short Context Network for Active Speaker Detection, CVPR 2024.
- [Donley2021] J. Donley et al., EasyCom: An Augmented Reality Dataset to Support Algorithms for Easy Communication in Noisy Environments, arXiv 2107.04174, 2021.
- [Northcutt2020] C. Northcutt et al., EgoCom: A Multi-person Multi-modal Egocentric Communications Dataset, TPAMI 2020.
- [Grauman2022] K. Grauman et al., Ego4D: Around the World in 3,000 Hours of Egocentric Video, CVPR 2022.
- [AVTrack2026] AVTrack, ICML 2026, arXiv 2606.02724（作者、标题写入前核对）.
- [Bredin2023] H. Bredin, pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe, Interspeech 2023.
- [Fujita2019] Y. Fujita et al., End-to-End Neural Speaker Diarization with Permutation-Free Objectives, Interspeech 2019.
- [Han2025] J. Han et al., Leveraging Self-Supervised Learning for Speaker Diarization (DiariZen), ICASSP 2025.
- [Coria2021] J. M. Coria et al., Overlap-Aware Low-Latency Online Speaker Diarization Based on End-to-End Local Segmentation, ASRU 2021.
- [Knapp1976] C. Knapp, G. Carter, The Generalized Correlation Method for Estimation of Time Delay, IEEE TASSP 1976.
- [Jiang2022] H. Jiang, C. Murdock, V. K. Ithapu, Egocentric Deep Multi-Channel Audio-Visual Active Speaker Localization, CVPR 2022.
- [Zhao2023]* J. Zhao et al., Audio Visual Speaker Localization from EgoCentric Views, arXiv 2309.16308, 2023（标题待核）.
- [Yun2024] H. Yun et al., Spherical World-Locking for Audio-Visual Localization in Egocentric Videos, ECCV 2024.
