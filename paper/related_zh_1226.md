# 2 相关工作（中文稿，12-26，三段版）

**主动说话人检测与音视频说话人追踪。** 主动说话人检测（ASD）判断画面中的每张人脸是否在说话，其核心线索是唇动与语音之间的同步关系。围绕如何更好地建模这种同步，TalkNet [Tao2021] 引入了长时时序上下文和音视频交叉注意力，LoCoNet [Wang2024] 进一步利用同一画面中其他人的上下文，Light-ASD [Liao2023] 则在保持精度的同时将模型轻量化，以满足实时需求。随着 EasyCom [Donley2021]、EgoCom [Northcutt2020] 和 Ego4D [Grauman2022] 等第一人称对话数据集的发布，研究者开始在佩戴式设备上分析多人对话，并在逐帧的 ASD 结果之上沿时间关联身份，得到每个说话人的轨迹，如 Ego4D 的音视频日志基线 [Grauman2022] 和 AVTracker [AVTrack2026]。这些方法的判断对象都是画面中检测到的人脸或人体，因此只能处理可见的人：说话人一旦离开视野便无从判断，从不出现在画面中的佩戴者更是始终被排除在外。而一旦没有人脸可看，能够利用的只剩声音本身的空间信息。为此，本文的感知模型逐脸比较双耳时间差与人脸方向，以区分语音来自可见人脸、佩戴者还是视野之外。

**说话人日志。** 说话人日志仅凭音频回答"谁在什么时候说话"，因而不受视野限制。主流方法沿用分段、嵌入、聚类的流程：pyannote [Bredin2023] 是这一流程的代表，DiariZen [Han2025] 用自监督语音表征和端到端神经日志 [Fujita2019] 改进了其中的分段模块，diart [Coria2021] 则将其改造为低延迟的在线系统。由于聚类只依据声音的相似性，日志能够判断哪些片段出自同一个人，却无法确定此人对应画面中的哪张人脸、位于哪个方向。常见的补救做法是将日志与 ASD 对齐：若某个匿名说话人的语音与画面中某张人脸的说话时段重合，便把二者对应起来。但这种对应只能在说话人可见时建立，只在视野外说话的人始终得不到身份。本文的说话人记忆正是在说话人可见时，把他的声纹与人脸、方向记录在一起，并在线地保留下来；此后即使只听到声音，也能将其对应到之前见过的人。

**第一人称声源定位。** 声源定位回答"声音从哪里来"，经典的 GCC-PHAT [Knapp1976] 即通过麦克风之间的到达时间差估计声源方向。第一人称视角给这一问题带来了两项新的困难：说话人常常位于视野之外，而佩戴者的头部运动使声源的相对方向不断变化。针对前者，Jiang 等人 [Jiang2022] 融合智能眼镜的多通道音频与视频，在 360° 范围内定位活跃说话人，包括视野外的人和佩戴者，Zhao 等人 [Zhao2023] 也研究了视野外说话人的方向估计；针对后者，SWL [Yun2024] 将声源表示在球面世界坐标中，以抵消佩戴者自身运动的影响。这些方法输出的是每一时刻有哪些方向在发声，却不判断不同时刻的声源是否属于同一个人。本文将方向与身份一并维护：说话人记忆保存每个人最近一次的方向，并按头部转动不断更新，因此当某人在视野外开口并被声纹认出时，系统也能给出他此刻相对佩戴者的方向。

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
