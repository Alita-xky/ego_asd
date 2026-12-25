# 摘要意见 + 引言中文稿（2026-12-25）

## 摘要：整体挺好，6 处建议

1. 少了一条贡献：任务和评测。统一三个数据集的打分，自己做了 EgoCom 方向真值和 EasyCom 追踪真值。建议加半句。
2. 最后一句没有数字。明早新结果出来后填一个具体提升，比如 EgoCom 的 HOTA 高多少。
3. "across the field of view" 意思不清，读起来像"横跨视野"。改成 "as speakers leave and re-enter the field of view"。
4. "640 ms" 只有 12-25 晚重训的版本（C2Lc）才成立，论文里所有在线数字都用新版。
5. 转头角度是从视频算的，不用额外传感器，可以写上 "estimated from video"。
6. 格式：模板（runningid 2022-T-0001、\And）不像 Interspeech 官方模板；Interspeech 投稿一般要匿名，以 2027 官网为准。

改动最小的英文版：

Identifying who is speaking and where they are is fundamental for embodied agents in dynamic social environments. However, active speaker detection is limited to visible faces, while audio-only speaker diarization lacks explicit links between speakers, visual identities, and spatial locations. We study online egocentric speaker tracking, which continuously detects, identifies, and localizes active speakers, including those outside the camera's field of view and the camera wearer, and we set up a unified evaluation on three egocentric datasets. We propose an online audio-visual framework that integrates binaural spatial cues, speech representations, and visual lip features over six seconds of past context with a look-ahead of only 640 ms. An explicit speaker memory maintains facial identities, voice embeddings, and spatial information. It keeps identities consistent as speakers leave and re-enter the field of view, and it localizes off-screen speakers by compensating for head motion estimated from video. Experiments on EasyCom, EgoCom, and Ego4D show that our method outperforms active speaker detection baselines when all methods share the same tracking pipeline [+X HOTA], and that it tracks speakers beyond the field of view.

## 引言（中文稿）

**第 1 段：为什么重要**

戴智能眼镜的人，或者在人群中活动的机器人，需要一直掌握身边的对话：此刻谁在说话，这个人是谁，他在哪个方向。这是助听、实时字幕和人机交互的基础 [引]。这件事有三个难处：

- 必须在线：结果要随对话实时给出，不能等整段录音结束。
- 说话的人常不在画面里：第一人称相机视野窄，佩戴者一转头，刚才说话的人就出了画面。三个数据集里，画面外的人说话分别占 5%（EasyCom）、16%（EgoCom）和 17%（Ego4D）[分母待核]。
- 佩戴者自己也会说话，但他永远不在画面里。

**第 2 段：现有方法缺什么**

现有方法大致分两条路，各缺一半。

- 说话检测（ASD）：判断画面里每张脸是否在说话 [TalkNet, Light-ASD, LoCoNet]，第一人称场景也有专门的方法 [Ego4D ASD, GateFusion]。但它只给看得见的脸打分，画面外的人和佩戴者都不在输出里。它也不记身份，同一个人出画再回来，会被当成新的人。
- 说话人分离：只用声音回答"谁在什么时候说" [pyannote, DiariZen]，能覆盖画面外的人。但多数方法要听完整段录音，在线版本也有几秒的延迟 [diart]。它给的只是匿名编号，既对不上人脸，也不给方向。
- 两者拼接：用说话检测给分离出的说话人配上脸，是个自然的折中。但它依赖干净的声音：在会议式的 EasyCom 上效果好，在笑声和附和声多的 EgoCom 上明显变差（第 5 节）[等新数字确认]。

**第 3 段：我们的任务**

为此我们研究在线第一人称说话人追踪。

- 系统每 0.2 秒输出一次当前所有在说话的人。每人带一个固定的身份编号和一个水平方向，佩戴者单独标出。
- 只许用过去的信息，最多往后看 0.64 秒。
- 在 EasyCom、EgoCom 和 Ego4D 上统一评测，三个指标：带方向的追踪指标 HOTA（方向误差 20° 以内算对）、说话人分离错误率 DER、画面内说话脸的 AP。
- 为此补做了 EgoCom 的说话人方向真值和 EasyCom 的追踪真值。

**第 4 段：我们的方法**

方法由两部分组成。

- 一个只看过去的音视频模型：
  - 每 0.2 秒融合三种输入：左右耳的到达时间差、语音特征、每张脸的唇部特征。
  - 对每张脸还检查一项证据："如果声音来自这张脸的位置，左右耳时间差应该是多少"，实际声音是否吻合。
  - 再回看过去 6 秒，输出三个概率：每张脸在说话、佩戴者在说话、画面外有人在说话。
- 一张显式的说话人记忆表：
  - 为每个人保存人脸特征、声纹和最后出现的方向。
  - 画面内的人靠人脸认，画面外的人靠声纹认。
  - 用从视频估计的佩戴者转头角度，推算画面外的人此刻在哪个方向。
  - 认人也只用已经看到的帧，所以整个系统是在线的。

**第 5 段：结果概述 [等新数字]**

- 所有方法共用同一套追踪流程、只换说话检测模型时，我们在 EasyCom 和 EgoCom 上超过 TalkNet 和 Light-ASD。
- 和原样运行的方法比，差距更大，因为它们处理不了画面外的人和佩戴者。
- 离线版本同样有效。
- 还分析了画面外说话难在哪，以及错误主要出在哪一步。

**贡献：**

1. 任务和评测：定义在线第一人称说话人追踪任务，在三个数据集上建立统一评测，补做 EgoCom 方向真值和 EasyCom 追踪真值。
2. 方法：一个只看过去 6 秒、往后 0.64 秒的模型，加上一张记忆表，能在人出画、入画时保持身份，并用转头补偿给画面外的说话人定位。
3. 对比和分析：和说话检测、说话人分离以及两者拼接的方法做对比，讲清画面外说话的难点和错误来源。

## 写之前要定或要核的

- 画面外占比的分母：按说话时间算，还是按格子算。
- 引用要挑真实的论文，中括号里的都是占位。
- 长度：译成英文约 550 词，接近一栏；4 页论文里引言一般 3/4 栏左右，第 2 段和第 5 段要压缩。
- 第 2 段"拼接方法在 EgoCom 上变差"和第 5 段"超过基线"，都要等新数字确认。


---

# v2（12-25 晚，按反馈重写）

反馈：看不见的说话人（画面外 + 佩戴者）放最前、比例合起来；原第二段挪到相关工作，引言只留定位；正面定义任务；贡献不提数据，改成 任务 / 模型 / 记忆；对比不把我们的部件借给对手（"同链"改放消融），主表加 AVTracker。

看不见的说话人占说话时间（测试集，C2L_s1 标签：佩戴者 + 画面外 / 全部说话人时间）：EasyCom 35%（佩戴者 29.1 + 画面外 5.8），EgoCom 60%（35.2 + 25.1），Ego4D 51%（38.6 + 12.5）；验证集 32 / 48 / 55%。写稿前用全数据集复核。

**1 引言**

戴智能眼镜的人或在人群中活动的机器人，需要随时知道身边谁在说话、他是谁、在哪个方向。在第一人称视角下，这件事最大的困难在于：许多说话人根本不在画面里。相机视野有限，佩戴者稍一转头，说话的人就离开了画面；佩戴者本人也频繁说话，却从不出现在画面中。在 EasyCom、EgoCom 和 Ego4D 的测试集中，画面外的人和佩戴者的说话分别占全部说话时间的 35%、60% 和 51%。对这些说话人，系统没有人脸可看，却仍要实时给出他们的身份和方向。

现有工作分别回答了这一问题的一部分（见第 2 节）。主动说话人检测和音视频说话人追踪[TalkNet, Ego4D, AVTracker]能判断并持续跟踪画面中的说话人，但画面外的人不在其输出之中；第一人称声源定位[Jiang, Zhao, SWL]能给出视野外说话人的方向，却不维护说话人的身份；说话人分离[DiariZen]不受视野限制，但只给出匿名编号，没有方向，且大多需要完整录音。目前还没有一个问题设定要求系统在线地同时回答"谁在说、是谁、在哪"，并覆盖看不见的说话人。

本文提出在线第一人称说话人追踪任务。系统的输入是眼镜采集的视频和双耳音频流，每 0.2 s 输出当前所有说话人的集合：每个说话人由一个身份和一个相对佩戴者的水平方向描述，佩戴者作为一个固定身份单独输出。同一个人离开画面后再回来，身份应保持不变；系统只能使用过去的信号，以及至多 0.64 s 的未来信号。我们以带方向阈值的追踪指标 HOTA 同时评估身份、方向和时间，辅以 DER 和画面内说话人检测的 mAP，并在三个数据集上采用统一的评测协议。

由于看不见的说话人没有人脸，系统只能依靠声音和对过去的记忆，我们的方法相应地由两部分组成。第一部分是一个因果的音视频模型：它融合双耳时间差、语音表示和每张脸的唇部特征，在过去 6 s 的上下文上做因果注意力，输出每张可见人脸、佩戴者以及画面外是否有人在说话；对每张脸，模型还检验其位置应有的双耳时间差是否与实际声音一致，从而把声音归到某张可见的脸或画面之外。第二部分是一个显式的说话人记忆：它为每个人保存人脸特征、声纹和最后出现的方向，可见的人靠人脸识别，看不见的人靠声纹识别，并利用从视频估计的头部转动不断更新他们的方向。

在 EasyCom 和 EgoCom 上，我们的方法[结果待填]。本文的贡献如下：

1. 提出在线第一人称说话人追踪任务及统一的评测协议，要求同时给出所有说话人（包括画面外的人和佩戴者）的身份与方向；
2. 提出一个仅需 0.64 s 前瞻的因果音视频模型，借助逐脸的双耳一致性证据，把声音归到可见人脸、佩戴者或画面外；
3. 提出一个显式说话人记忆，使身份在说话人离开和重新进入视野时保持一致，并通过头部运动补偿定位画面外的说话人。

## 主表新结构（不借我们的部件）

| 行 | 接成完整系统的方式 |
|---|---|
| TalkNet / Light-ASD / LoCoNet（原版、微调两组） | 人脸跟踪 + ArcFace 重识别 + 相机几何换方向；画面外、佩戴者 — |
| AVTracker（官方代码） | 原样 |
| DiariZen / pyannote（现成） | 方向 = GCC-PHAT 峰（传统方法） |
| DiariZen + TalkNet（Ego4D 基线做法） | 配上脸的用框方向，其余 GCC-PHAT；佩戴者用简单规则 |
| 我们在线 / 我们离线（C1） | — |

"同链"（换掉我们的感知模型）改放消融。
