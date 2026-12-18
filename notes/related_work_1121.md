# Egocentric AV ASD / localization / diarization — state of the art (survey 2026-11-21)

Survey by a research subagent (web search, numbers taken from pages it read; two marked unverified).

## One line
By late 2026, egocentric "who speaks" work is mostly per-face ASD and Talking-to-Me on Ego4D; speaker
localization has one real dataset (EasyCom, sphere heatmap); Zhao 2309.16308 has ~10 citations and no follow-up
on localization; nobody uses DOLPHIN as an ASD/localization backbone; EgoCom has one ASD paper with unreleased labels.

## Datasets
| dataset | mics | size | labels | metrics |
|---|---|---|---|---|
| Ego4D AVD/Social | mono | 389/50/133 clips, 32.4/4.2/11.1 h | face tracks, who speaks, transcripts, TTM | ASD mAP, DER, TTM mAP/Acc (test labels hidden) |
| EasyCom | 6 on glasses (4 array + 2 binaural in-ear) | 12 sessions, 5h18m | VAD, transcripts, target, face boxes + IDs, head pose | ASL mAP, ASD mAP, wearer mAP |
| EgoCom | binaural 2 ch | 38.5 h, 34 people, 3-person talks, several glasses at once | word transcripts + speaker | turn prediction / transcription; no ASD benchmark |
| MMCSG (CHiME-8) | Aria 7 mics + IMU | 530 clips, 26.3 h, 2 people | SELF/OTHER transcripts | WER, latency; faces blurred |
| CHiME-9 ECHI | Aria 7 mics + hearing aids | 48 sessions x ~36 min | enhancement | enhancement metrics (snippet only) |
| EgoLife (CVPR'25) | Aria | ~300 h, 6 people, Chinese | diarized transcripts | no ASD benchmark |
| SLT'26 SmartGlasses | 4 ch, audio only | 106 h, 714 sessions | speaker-attributed transcripts | TSA-ASR, SLU |
| EgoSpeak (NAACL-F'25) | EasyCom + Ego4D (+41 h YouTube pretrain) | | when the wearer starts talking | frame mAP |
| Online TTM (MM'26) | Ego4D | 406 clips, ~0.9 M frames | per-frame TTM | F1 |

## Best numbers
ASD: Ego4D GateFusion (WACV'26, Whisper + AV-HuBERT) 77.8 mAP (split unclear); PAIR-Net 76.6 (same table:
LoCoNet 68.4, Light-ASD 52.8); TalkNet + SL-ASD ensemble 0.4 M params 70.2 (val). EasyCom Ex2Eg-MAE + Whisper
(ECCV'24) 93.2 (own split). EgoCom Majumder et al. (CVPR'24) 63.9 (TalkNet base) / 65.6 (SPELL base) mAP.
Localization: EasyCom sphere ASL MuST (ECCV'24, + head pose) 89.88 mAP (Jiang'22 86.32); Zhao 2309.16308 E1 8.00 /
E2 4.49; Zhao wearer detection 93.70 mAP.
Diarization: Ego4D AVD STHG 61.1 % DER (test); nothing newer found.
TTM: Ego4D test leaderboard PCIE (CVPR'25 challenge) 0.71 mAP; EgoAdapt 67.39 test / 84.83 val (2026);
Online TTM 75.5 F1 (MM'26). No LLM method reporting on these benchmarks.

## EgoCom
Only Majumder (CVPR'24) does ASD (1 s clips, 5 fps, per-face mAP); how labels were made is not described, code
"Coming soon". No localization or diarization work on EgoCom found.

## DOLPHIN / separation encoders as backbone
The 9 papers citing DOLPHIN (ICLR'26) are TSE / separation. Closest precedents: MuSED (Tao, Qian et al. 2024)
pretrains with AV target speaker extraction then transfers to ASD, AVA 95.6 mAP; PAIR-Net and GateFusion show
AV-HuBERT lip features help egocentric ASD, and DP-LipCoder is distilled from AV-HuBERT.

## Gaps for us
1. Localization on real binaural audio (Zhao used 2 mics only in simulation, real experiments on 6 mics).
2. A shared EgoCom benchmark: no public ASD labels; EasyCom splits differ between papers (71.8 vs 93.2 not comparable).
   Our per-face labels -> ASD + azimuth + DER, wearer included.
3. Off-screen speakers: in Zhao's simulation adding vision hurts off-screen (Acc 72.5 vs audio-only 75.8); EgoCom's
   simultaneous glasses can give off-screen truth from another wearer's view.
4. Lightweight: Ego4D SOTA stacks Whisper-large + AV-HuBERT; discrete lip tokens for ASD/localization untested.
5. Joint output "per-face speaking + direction + wearer speaking" not done; audio-only lines ignore video,
   vision lines ignore the wearer.

Unverified (snippets only): EgoASD (Huh et al., ICASSP'25, EasyCom +1.7 mAP, 2.5x smaller); CCI (CVPR'26, ~96 % bAcc).
Group to watch: Xinyuan Qian (Zhao, MuSED, EgoAdapt).

## References
- Zhao 2309.16308: https://arxiv.org/abs/2309.16308 ; https://ar5iv.labs.arxiv.org/html/2309.16308
- Citations: https://api.semanticscholar.org/graph/v1/paper/arXiv:2309.16308/citations
- MuST: https://arxiv.org/html/2408.05364v1
- GateFusion: https://arxiv.org/abs/2512.15707
- PAIR-Net: https://arxiv.org/html/2506.02247v1
- Clarke ensemble: https://arxiv.org/html/2508.10580v1
- SCAN: https://arxiv.org/html/2502.06012v1
- STHG: https://arxiv.org/abs/2306.10608v4
- Majumder CVPR'24: https://arxiv.org/abs/2307.04760 ; https://github.com/SAGNIKMJR/ego-AV-spatial-correspondence
- Ex2Eg-MAE: https://cdn.amazon.science/f9/00/149157024731a8cd087e2c028082/ex2eg-mae-a-framework-for-adaptation-of-exocentric-video-masked-autoencoders-for-egocentric-social-role-understanding.pdf
- PCIE 2025: https://arxiv.org/pdf/2505.24404
- EgoAdapt: https://arxiv.org/html/2603.18082v1
- SICNet: https://par.nsf.gov/servlets/purl/10561844
- Online TTM: https://arxiv.org/abs/2609.14118
- EgoSpeak: https://arxiv.org/html/2502.14892v1
- EasyCom: https://ar5iv.labs.arxiv.org/html/2107.04174
- MMCSG: https://www.isca-archive.org/chime_2024/zmolikova24_chime.pdf
- CHiME-9 ECHI: https://arxiv.org/pdf/2609.26306
- EgoLife: https://arxiv.org/html/2503.03803v3
- Aria Gen2 Pilot: https://www.projectaria.com/datasets/gen2pilot/
- SLT'26 SmartGlasses: https://arxiv.org/abs/2608.12034
- Proactive Hearing: https://arxiv.org/html/2511.11473v1
- M-BEST-RQ: https://arxiv.org/abs/2409.11494
- MuSED: https://arxiv.org/abs/2404.00861
- DOLPHIN: https://arxiv.org/abs/2509.23610
- CCI (CVPR'26): https://openaccess.thecvf.com/content/CVPR2026/papers/Dorszewski_Seeing_Conversations_Communication_Context_Identification_in_Egocentric_Video_CVPR_2026_paper.pdf
