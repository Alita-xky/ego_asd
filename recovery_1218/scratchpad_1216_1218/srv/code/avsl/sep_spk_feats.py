"""DOLPHIN-separated speaker embeddings: per-face WavLM-SV on DOLPHIN's separated waveform (12-05).
For each test view, for each grid window (0.2 s hop), for each active face:
  1. DOLPHIN separates that face's voice from the ear-mix
  2. WavLM-SV embeds the separated waveform → 512-d
Saves: <view_dir>/spk_sep_grid.npy [n_grid, K, 512] float16 (K = max face slots, invalid = 0)
       <view_dir>/spk_sep_valid.npy [n_grid, K] bool
Then the ident pipeline uses separated embeddings for voice prototypes (cleaner discrimination).
怎么用: . $R/zhao_env.sh; python -m avsl.sep_spk_feats --split test --src easycom9 --device npu:5
"""
import argparse, os, time
import numpy as np, torch, torch.nn.functional as F
from .zhao_data import EgoComZhao, VT, FPS
from .dolphin_feats import build_dolphin, SR, WIN, MEAN, STD
from .spk_feats import load_model as load_wavlm, D

K = int(os.environ.get('AVSL_K', 6))
HOP_S = 0.2
WIN_S_SPK = 2.0


@torch.no_grad()
def process_view(dm, wavlm, fe, view, dev, bs=8):
    """Process one view: for each grid point, run DOLPHIN separation + WavLM on each face."""
    aud = np.load(os.path.join(view.dir, 'audio16k.npy'), mmap_mode='r')
    mouth_all = np.load(os.path.join(view.dir, 'mouth.npy'), mmap_mode='r')
    m = view.m; n_frames = aud.shape[0] // (SR // FPS)
    hop = int(HOP_S * FPS); grid_ks = list(range(0, n_frames, hop))
    out = np.zeros((len(grid_ks), K, D), np.float16)
    valid = np.zeros((len(grid_ks), K), bool)
    n_done = 0

    for gi, gk in enumerate(grid_ks):
        t_center = gk / FPS
        # audio segment for DOLPHIN (1.28 s = WIN samples at 16 kHz)
        a0 = max(0, int(t_center * SR) - WIN // 2)
        a1 = a0 + WIN
        seg = aud[a0:a1].copy()
        if seg.ndim == 2:
            seg = seg.mean(axis=1)
        if len(seg) < WIN:
            seg = np.pad(seg, (0, WIN - len(seg)))
        wav_t = torch.from_numpy(seg[None].astype(np.float32)).to(dev)

        # audio for WavLM (2.0 s)
        w0 = max(0, int(t_center * SR) - int(WIN_S_SPK * SR) // 2)
        w1 = w0 + int(WIN_S_SPK * SR)
        wav_spk = aud[w0:w1].copy()
        if wav_spk.ndim == 2:
            wav_spk = wav_spk.mean(axis=1)
        if len(wav_spk) < int(WIN_S_SPK * SR):
            wav_spk = np.pad(wav_spk, (0, int(WIN_S_SPK * SR) - len(wav_spk)))

        # find active face tracks at this frame
        tis = sorted(view.at.get(gk, []), key=lambda ti: (m['note'][ti] == 2, ti))[:K]
        if not tis:
            continue

        enc = dm.audio_encoder(wav_t)
        proj = dm.feature_projector(enc)

        for s, ti in enumerate(tis):
            f0, ln, off = m['f0'][ti], m['len'][ti], m['off'][ti]
            mouth = np.zeros((1, 1, VT, 88, 88), np.float32)
            for t in range(VT):
                kk = gk - VT // 2 + t
                if f0 <= kk < f0 + ln:
                    mouth[0, 0, t] = (mouth_all[off + kk - f0, 4:92, 4:92] / 255.0 - MEAN) / STD
            mouth_t = torch.from_numpy(mouth).to(dev)

            v = dm.video_encoder(mouth_t).permute(0, 2, 1).contiguous()
            v = dm.video_blocks(dm.pre_v1(v))
            fused = dm.modalfuse(proj, v)
            last, _ = dm.separator(fused)
            est = dm.audio_decoder(dm.out_layer(last, enc))
            sep_wav = est[0].cpu().numpy()[:int(WIN_S_SPK * SR)]
            if len(sep_wav) < int(WIN_S_SPK * SR):
                sep_wav = np.pad(sep_wav, (0, int(WIN_S_SPK * SR) - len(sep_wav)))

            inp = fe(sep_wav, sampling_rate=SR, return_tensors='pt', padding=True)
            inp = {k2: v2.to(dev) for k2, v2 in inp.items()}
            emb = wavlm(**inp).embeddings[0].cpu().numpy()
            out[gi, s] = emb.astype(np.float16)
            valid[gi, s] = True
            n_done += 1

        if (gi + 1) % 200 == 0:
            print(f'  {gi+1}/{len(grid_ks)} grid points, {n_done} faces', flush=True)

    return out, valid, grid_ks


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--split', default='test')
    a.add_argument('--src', default='easycom9')
    a.add_argument('--device', default='npu:5')
    a.add_argument('--dolphin_dir', default=os.environ.get('DOLPHIN_DIR', os.path.join(os.environ.get('R', '/home/ma-user/modelarts/user-job-dir/ego_asd'), 'third_party/dolphin')))
    a.add_argument('--ckpt', default='', help='fine-tuned DOLPHIN checkpoint (best_dm.pt); if empty, downloads pre-trained from HF')
    a = a.parse_args()

    dev = torch.device(a.device)
    print('Loading DOLPHIN...', flush=True)
    dm = build_dolphin('pre', a.dolphin_dir, ckpt=a.ckpt or None).eval().to(dev)
    print('Loading WavLM...', flush=True)
    wavlm, fe = load_wavlm(dev)

    base = EgoComZhao(a.split)
    if a.src == 'easycom9':
        from .easycom_prep import session_runs
        test_views = []
        for s in (1, 2, 3):
            for r in range(len(session_runs(s))):
                name = f'EC_S{s:02d}_R{r}'
                for vi, V in enumerate(base.views):
                    if name in V.dir:
                        test_views.append((vi, V, name))
                        break
    else:
        test_views = [(vi, V, f'view_{vi}') for vi, V in enumerate(base.views)]

    print(f'{len(test_views)} test views', flush=True)
    for vi, V, name in test_views:
        t0 = time.time()
        print(f'{name} ...', flush=True)
        out, valid, grid_ks = process_view(dm, wavlm, fe, V, dev)
        np.save(os.path.join(V.dir, 'spk_sep_grid.npy'), out)
        np.save(os.path.join(V.dir, 'spk_sep_valid.npy'), valid)
        np.save(os.path.join(V.dir, 'spk_sep_ks.npy'), np.array(grid_ks, np.int32))
        print(f'{name} done: {out.shape}, {valid.sum()} valid, {time.time()-t0:.0f}s', flush=True)
    print('SEP_SPK_DONE', flush=True)


if __name__ == '__main__':
    main()
