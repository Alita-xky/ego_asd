# 2 相关工作（中文稿，12-26）

**主动说话人检测与音视频说话人追踪。** 主动说话人检测（ASD）通过唇动与语音的同步来判断画面中每张人脸是否在说话：TalkNet [Tao2021] 用长时时序上下文和音视频交叉注意力增强了这种同步建模，LoCoNet [Wang2024] 进一步引入同一画面中其他人的上下文，Light-ASD [Liao2023] 则以轻量结构实现了实时检测。近年来，EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 等数据集采集了佩戴者视角下的多人长时对话，此时仅有逐帧的判断已不够，还需要知道每个人在整段对话中何时发言；Ego4D 的音视频日志基线 [Grauman2022] 和 AVTracker [AVTrack2026] 等音视频说话人追踪方法便在 ASD 之上，把逐帧的检测结果沿时间关联成说话人轨迹。然而，这类方法的判断始终以画面中的人脸或人体为出发点：说话人一旦离开视野便无从判断，佩戴者则因从不出现在画面中而始终被排除在外。本文在可见人脸之外为佩戴者和视野外显式建模，并逐脸比较人脸方向应有的双耳时间差与实际观测，将语音归属到这三者之一。

**说话人日志。** 说话人日志（speaker diarization）只利用音频，将录音切分为属于不同说话人的片段；由于不依赖画面，它对视野外的人和佩戴者同样有效。pyannote [Bredin2023] 以分段、嵌入、聚类的流程完成这一任务，DiariZen [Han2025] 借助自监督语音表征和端到端分段显著降低了错误率，diart [Coria2021] 则将其改造为低延迟的在线系统。但聚类只依据声音的相似性，得到的是匿名标签：系统知道两段话出自同一个人，却不知道此人是画面中的谁、位于何处。与 ASD 按时间对齐可以把一部分匿名说话人对应到人脸，但这种对齐要求说话人曾在画面中说话，只在视野外说话的人始终无法对应。本文的说话人记忆在说话人可见时即把声纹与人脸、方向绑定，因此其后的视野外语音也能在线地对应到具体的人。

**第一人称声源定位。** 声源定位回答"声音从哪里来"，经典的 GCC-PHAT [Knapp1976] 通过麦克风之间的到达时间差估计方向。在第一人称场景中，Jiang 等人 [Jiang2022] 融合智能眼镜的多通道音频与视频，在 360° 范围内定位活跃说话人，包括视野外的人和佩戴者；Zhao 等人 [Zhao2023] 专门研究了视野外说话人的方向估计；SWL [Yun2024] 将声源表示在世界坐标中，以消除佩戴者头部运动的影响。这些方法给出的是每一时刻哪些方向有声音，却不关心声音属于谁：同一个人在佩戴者转头前后出现在两个不同的方向上，它们无法将两者关联起来。本文由说话人记忆维护每个人的方向，并按头部转动加以更新，使定位结果始终对应到具体的人。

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
