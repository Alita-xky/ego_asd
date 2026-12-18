# Framework smoke test on one Kunlun P800 (lease 458, 2026-11-21 16:14)

Data: 2 conversations (day_3__con_4, day_6__con_6; 45,663 samples), labelling batch running at the same time on the
same card and CPU -> timings are indicative. Epoch = official train split, every 5th frame = 545,625 samples.
No training: 8-12 optimiser steps each, only to check that forward/backward/Adam/eval run on the XPU.

| model | params total / trainable (M) | batch | s/step | peak mem | est. h/epoch |
|---|---|---|---|---|---|
| zhao (faithful, ViT 192x6 from scratch, image-plane map) | 6.77 / 6.77 | 16 | 0.087 | 0.6 GB | 0.8 |
| dolphin (DP-LipCoder frozen + DOLPHIN audio enc + AV fusion per face) | 7.93 / 3.05 | 16 | 1.10 | 19.3 GB | 10.4 |
| dolphin_sep (+ DOLPHIN separator) | 13.18 / 8.30 | 16 | OOM (>92 GB) | - | - |
| dolphin_sep | 13.18 / 8.30 | 8 | 5.94 | 51.4 GB | 112.6 |

Data loading 0.02-0.05 s/step (not the bottleneck). Losses finite and falling in all runs; eval (face AP, wearer AP,
off-screen AP, Zhao peak distances) runs end to end. Fixed for the XPU: complex division in GCC-PHAT -> real arithmetic.
Ways to cut dolphin cost (not applied): fewer samples per epoch (5 fps frames 0.2 s apart are near duplicates),
skip empty face slots (K=4 padded), freeze or shorten the separator input.

# Same test on ONE Ascend 910B2 (64 GB, huawei-modelarts2, 2026-11-22 13:30, box otherwise idle)
Changes needed: torch_npu device in train.py; STFT as framing + cos/sin matmul (no complex ops; == torch.stft to 1e-6).
| model | batch | s/step | peak mem | est. h/epoch |
|---|---|---|---|---|
| zhao | 16 | 0.059 | 0.7 GB | 0.6 |
| dolphin | 16 | 0.637 | 15.9 GB | 6.0 |
| dolphin_sep | 16 | OOM (61 GB card) | - | - |
| dolphin_sep | 8 | 1.285 | 49.7 GB | 24.4 |
Script: setup/smoke_npu.sh; runs in avsl_runs/smoke_npu_*.

# Run A: faithful Zhao on EgoCom — TEST (2026-11-22 19:45; best val epoch 8 of 19, early stop at 18)
E1 11.82 (std 14.9) cells = 89 px; E2 8.12 (std 10.9) cells = 61 px; invalid 515 / 26918 speakers (1.9 %);
false alarm 49.7 % of 77,939 samples without a visible speaker; face AP 0.719; test loss 0.086.
No-audio references on test: centre E1/E2 39.6/39.6 (FA 100 %); largest face 18.7/18.8 (FA 55 %); all faces 16.0/0.21 (FA 55 %);
face AP chance 0.30, by face size 0.29, by closeness to centre 0.41.
Paper (EasyCom, from scratch, 2-degree sphere cells): E1 9.33, E2 4.72 — different grid, not directly comparable.
