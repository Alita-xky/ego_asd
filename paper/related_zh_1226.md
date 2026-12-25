# 2 相关工作（中文稿，12-26，三段版）

**主动说话人检测与音视频说话人追踪。** 主动说话人检测（ASD）判断画面中的每张人脸是否在说话。TalkNet [Tao2021] 用长时时序上下文和音视频交叉注意力建模唇动与语音的同步关系，Light-ASD [Liao2023] 以轻量结构实现了实时检测，LoCoNet [Wang2024] 则同时利用说话人自身的长时上下文和同一画面中其他人的短时上下文。EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 将这一问题带到了佩戴式设备上的多人对话中。为了得到每个说话人在整段对话中的轨迹，音视频说话人追踪在 ASD 之上进一步关联身份，例如 Ego4D 的音视频日志基线 [Grauman2022] 和 AVTracker [AVTrack2026]。这一系列方法的候选集合都是画面中检测到的人脸或人体：说话人一旦不可见便无从判断，从不出现在画面中的佩戴者更是始终被排除在外。本文的感知模型在可见人脸之外，为佩戴者和视野外各设一路输出，从而覆盖这两类说话人。

**说话人日志。** 说话人日志从音频回答"谁在什么时候说话"，天然不受视野限制。pyannote [Bredin2023] 采用分段、嵌入、聚类的模块化流程，DiariZen [Han2025] 在其中引入自监督语音表征和端到端神经日志 [Fujita2019]，diart [Coria2021] 则实现了低延迟的在线日志。但日志给出的只是匿名标签：它不知道"说话人 1"是画面里的哪个人，也不知道他在哪个方向。将日志与 ASD 的结果对齐，可以为一部分匿名说话人找到对应的人脸，只在视野外说话的人却仍然得不到身份。我们的说话人记忆在说话人可见时就把声纹、人脸和方向记在一起，此后即使只听到声音，也能将其对应到具体的人。

**第一人称声源定位。** 声源定位关注"声音从哪里来"。经典的 GCC-PHAT [Knapp1976] 由麦克风之间的到达时间差估计方向。在第一人称视角下，Jiang 等人 [Jiang2022] 融合智能眼镜的多通道音频和视频，在 360° 范围内定位活跃说话人，包括视野外的人和佩戴者；Zhao 等人 [Zhao2023] 关注视野外说话人的方向估计；SWL [Yun2024] 将声源表示在球面世界坐标中，以抵消佩戴者自身运动带来的变化。这些工作给出的是每一时刻的声源方向，并不判断前后两段语音是否出自同一个人。在本文中，方向是说话人记忆里每个人的一项属性：它随头部运动更新，并与人脸、声纹一起参与身份关联。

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
- [Fujita2019] Y. Fujita et al., End-to-End Neural Speaker Diarization with Permutation-Free Objectives, Interspeech 2019.
- [Han2025] J. Han et al., Leveraging Self-Supervised Learning for Speaker Diarization (DiariZen), ICASSP 2025.
- [Coria2021] J. M. Coria et al., Overlap-Aware Low-Latency Online Speaker Diarization Based on End-to-End Local Segmentation, ASRU 2021.
- [Knapp1976] C. Knapp, G. Carter, The Generalized Correlation Method for Estimation of Time Delay, IEEE TASSP 1976.
- [Jiang2022] H. Jiang, C. Murdock, V. K. Ithapu, Egocentric Deep Multi-Channel Audio-Visual Active Speaker Localization, CVPR 2022.
- [Zhao2023]* J. Zhao et al., Audio Visual Speaker Localization from EgoCentric Views, arXiv 2309.16308, 2023（标题待核）.
- [Yun2024] H. Yun et al., Spherical World-Locking for Audio-Visual Localization in Egocentric Videos, ECCV 2024.
