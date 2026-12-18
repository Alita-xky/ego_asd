"""DOLPHIN-separated speaker embeddings for EasyCom (12-05).
For each test view, for each 0.2s grid window, for each active face track:
  DOLPHIN separates that face's voice from the ear-mix -> WavLM-SV embeds the separated waveform -> 512-d
Saves: <view_dir>/spk_sep.npy [n_grid, K, 512] float16  (K = max faces per window, invalid = 0)
       <view_dir>/spk_sep_valid.npy [n_grid, K] bool
       <view_dir>/spk_sep_tid.npy [n_grid, K] int32  (track id per slot, -1 = invalid)
怎么用: . $R/zhao_env.sh; python3 $R/code/avsl/sep_embed.py --device npu:5
"""
import argparse, os, sys, time
import numpy as np, torch

R = os.environ.get('R', '/home/ma-user/modelarts/user-job-dir/ego_asd')
SR = 16000
WIN = 20480  # DOLPHIN window = 1.28s at 16kHz
VT = 32  # DOLPHIN video frames
FPS = 25
HOP_S = 0.2
WIN_S_SPK = 2.0  # WavLM window
MEAN, STD = 0.421, 0.165
K = 8  # max faces per window

VIEWS = [
    ('EC_S01_R0', f'{R}/ec/avsl_cache/EC_S01_R0/P2'),
    ('EC_S01_R1', f'{R}/ec/avsl_cache/EC_S01_R1/P2'),
    ('EC_S02_R0', f'{R}/ec/avsl_cache/EC_S02_R0/P2'),
    ('EC_S02_R1', f'{R}/ec/avsl_cache/EC_S02_R1/P2'),
    ('EC_S03_R0', f'{R}/ec/avsl_cache/EC_S03_R0/P2'),
]


def load_wavlm(dev):
    import types
    import sys as _sys
    if 'transformers.modeling_layers' not in _sys.modules:
        m = types.ModuleType('transformers.modeling_layers')
        m.GradientCheckpointingLayer = type('GradientCheckpointingLayer', (), {})
        _sys.modules['transformers.modeling_layers'] = m
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
    model = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval().to(dev)
    return model, fe


@torch.no_grad()
def process_view(dm, wavlm, fe, name, vdir, dev):
    aud = np.load(os.path.join(vdir, 'audio16k.npy'), mmap_mode='r')
    if aud.ndim == 2:
        aud = aud.mean(axis=1).astype(np.float32) / 32768.0
    else:
        aud = aud.astype(np.float32) / 32768.0
    mouth_all = np.load(os.path.join(vdir, 'mouth.npy'), mmap_mode='r')
    meta = dict(np.load(os.path.join(vdir, 'meta.npz'), allow_pickle=True))

    n_frames = len(aud) // (SR // FPS)
    hop = int(HOP_S * FPS)  # 5 frames
    grid_ks = list(range(0, n_frames, hop))

    # build per-frame face lookup: frame -> [(track_idx, slot)]
    tid = [str(t) for t in meta['tid']]
    f0 = meta['f0'].astype(int)
    ln = meta['len'].astype(int)
    off = meta['off'].astype(int)
    note = meta['note'].astype(int)

    frame2tracks = {}
    for ti in range(len(tid)):
        for fr in range(f0[ti], f0[ti] + ln[ti]):
            frame2tracks.setdefault(fr, []).append(ti)

    out = np.zeros((len(grid_ks), K, 512), np.float16)
    valid = np.zeros((len(grid_ks), K), bool)
    tids_out = [['' for _ in range(K)] for _ in range(len(grid_ks))]
    n_done = 0

    for gi, gk in enumerate(grid_ks):
        t_center = gk / FPS
        # audio segment for DOLPHIN (1.28s)
        a0 = max(0, int(t_center * SR) - WIN // 2)
        a1 = a0 + WIN
        seg = aud[a0:a1].copy()
        if len(seg) < WIN:
            seg = np.pad(seg, (0, WIN - len(seg)))
        wav_t = torch.from_numpy(seg[None]).to(dev)

        # audio for WavLM (2.0s)
        spk_win = int(WIN_S_SPK * SR)
        w0 = max(0, int(t_center * SR) - spk_win // 2)
        w1 = w0 + spk_win

        # find active face tracks at this frame
        tracks_here = frame2tracks.get(gk, [])
        # sort: note==2 (high quality) last -> they get later slots like the original code
        tracks_here = sorted(tracks_here, key=lambda ti: (note[ti] == 2, ti))[:K]
        if not tracks_here:
            continue

        enc = dm.audio_encoder(wav_t)
        proj = dm.feature_projector(enc)

        for s, ti in enumerate(tracks_here):
            # build mouth input for this face
            mouth = np.zeros((1, 1, VT, 88, 88), np.float32)
            for t in range(VT):
                kk = gk - VT // 2 + t
                if f0[ti] <= kk < f0[ti] + ln[ti]:
                    m_idx = off[ti] + kk - f0[ti]
                    if m_idx < len(mouth_all):
                        mouth[0, 0, t] = (mouth_all[m_idx, 4:92, 4:92].astype(np.float32) / 255.0 - MEAN) / STD
            mouth_t = torch.from_numpy(mouth).to(dev)

            v = dm.video_encoder(mouth_t).permute(0, 2, 1).contiguous()
            v = dm.video_blocks(dm.pre_v1(v))
            fused = dm.modalfuse(proj, v)
            last, _ = dm.separator(fused)
            est = dm.audio_decoder(dm.out_layer(last, enc))
            sep_wav = est[0].cpu().numpy()

            # take 2.0s of separated audio centered on the grid point
            sep_center = int(t_center * SR) - a0  # center in the DOLPHIN output
            sp0 = max(0, sep_center - spk_win // 2)
            sp1 = sp0 + spk_win
            sep_seg = sep_wav[sp0:sp1]
            if len(sep_seg) < spk_win:
                sep_seg = np.pad(sep_seg, (0, spk_win - len(sep_seg)))

            inp = fe(sep_seg, sampling_rate=SR, return_tensors='pt', padding=True)
            inp = {k2: v2.to(dev) for k2, v2 in inp.items()}
            emb = wavlm(**inp).embeddings[0].cpu().numpy()
            out[gi, s] = emb.astype(np.float16)
            valid[gi, s] = True
            tids_out[gi][s] = tid[ti]
            n_done += 1

        if (gi + 1) % 100 == 0:
            print(f'  {gi+1}/{len(grid_ks)} windows, {n_done} faces done', flush=True)

    return out, valid, tids_out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--device', default='npu:5')
    a.add_argument('--dolphin_dir', default=f'{R}/third_party/dolphin')
    a.add_argument('--ckpt', default=f'{R}/dft/F1/best_dm.pt')
    a = a.parse_args()

    dev = torch.device(a.device)
    sys.path.insert(0, a.dolphin_dir)
    sys.path.insert(0, f'{R}/code')

    print('Loading DOLPHIN...', flush=True)
    from avsl.dolphin_feats import build_dolphin
    dm = build_dolphin('pre', a.dolphin_dir, ckpt=a.ckpt).eval().to(dev)
    print('Loading WavLM...', flush=True)
    wavlm, fe = load_wavlm(dev)
    print('Models loaded', flush=True)

    for name, vdir in VIEWS:
        t0 = time.time()
        print(f'{name} ...', flush=True)
        out, valid, tids = process_view(dm, wavlm, fe, name, vdir, dev)
        np.save(os.path.join(vdir, 'spk_sep.npy'), out)
        np.save(os.path.join(vdir, 'spk_sep_valid.npy'), valid)
        import json
        json.dump(tids, open(os.path.join(vdir, 'spk_sep_tid.json'), 'w'))
        print(f'{name} done: {out.shape}, {valid.sum()} valid, {time.time()-t0:.0f}s', flush=True)
    print('SEP_EMBED_DONE', flush=True)


if __name__ == '__main__':
    main()
