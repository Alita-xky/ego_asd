# Related work re-survey 2026-11-23 (2025-26 incl. preprints)

Three subagents, each paper opened on its arXiv / venue page unless marked. Replaces nothing in related_work_1121.md, adds to it.

## Who speaks (ASD / TTM / diarization)
- GateFusion WACV'26 2512.15707: Ego4D ASD 77.8 mAP, still best. PAIR-Net 2506.02247: 76.6.
- EgoASD (Huh, ICASSP'25, "Advancing Active Speaker Detection for Egocentric Videos", doi 10.1109/ICASSP49660.2025.10888166; S2 record only): EasyCom +1.7 mAP, 2.5x smaller.
- EgoNet ICASSP'25 (S2 record only): wearer + visible + off-screen in one model, Ego4D.
- SCAN 2502.06012 (ICASSP'25): speaker embeddings, Ego4D +14.5/+10.3 % rel. mAP. SL-ASD 2506.18055 (EUSIPCO'25) face-voice association. Clarke ensemble 2508.10580 (SPECOM'25) 70.2 val.
- Task shifts to "talking to me": Online TTM 2609.14118 (MM'26), CCI CVPR'26, ProHear 2511.11473 (EMNLP'25, binaural, wearer voice as anchor, 11 people 6.8 h).
- Diarization: EgoDiar ICASSP'25 (vision-guided clustering, github YellowRiver2001/EgoDiarization); SEAD ICMI'26 (DER 28.65->15.83 on own data, S2 only). No 2025-26 paper using lip-sync priors against label permutation.
- No 2025-26 ASD work on EgoCom.

## Where (localization / spatial audio)
- EasyCom ASL: MuST 89.88 (ECCV'24); EgoAdapt ICCV'25 2506.21080 89.74 at ~10 % compute. Nothing more accurate since.
- Egomotion-SSL (Min et al., CVPR'25, arXiv 2610.01388): video-estimated egomotion supervises 2-ch direction, off-screen OK; real in-ear binaural front/back 69.3 %.
- HALo 2604.23927 (Meta, preprint): partner directions from glasses IMU only, RLR-CHAT F1 0.62; labels from OptiTrack.
- Binaural hearing-aid multi-speaker DOA 2509.21382 (ICASSP'26): real binaural, audio only.
- Spatial-audio LLMs: SEA-LM 2610.05610, Directional-SpeechLlama 2506.14973, PhaseCoder 2601.21124, OWL 2509.26140 (ICLR'26), HLR-LLM 2610.21588 (NeurIPS'26), SAVVY 2506.05414 (NeurIPS'25); mostly simulated arrays.
- Benchmarks: EgoSound 2602.14122 (CVPR'26), MESH 2611.16787, DCASE25 stereo SELD on/off-screen 2507.12042, MRSAudio 2510.10396.
- Nobody: AV speaker localization on real binaural egocentric conversations; direction labels from several simultaneous wearers.

## Backbones / datasets
- DOLPHIN 2509.23610: 9 citers, all separation/TSE (e.g. 2610.36834 light lip front-end, Falcon 2610.32749, 2609.30774). No ASD/localization use. MuSED 2404.00861 still the only TSE-pretrain->ASD.
- CoGenAV 2505.03186, HumanOmni-Speaker 2603.21664.
- Datasets: MCoRec (CHiME-9, 2510.23276, 360 video + face boxes, mono, overlap up to 100 %); ECHI 2609.26306 (Aria 7ch + HA 4ch, head pose, VAD, no video labels); SLT'26 SmartGlasses 2608.12034 (4ch audio only, 107 h, overlap 7.5-13.6 %); Aria Gen2 Pilot 2510.16134; EgoLife 2503.03803. None has binaural/multich + video + per-face labels.
- Ego4D 2026 challenges: no ASD / AVD / TTM track.
