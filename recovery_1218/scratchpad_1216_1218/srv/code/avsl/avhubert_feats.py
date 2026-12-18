"""Frozen AV-HuBERT (large, LRS3 433 h AVSR fine-tune) lip-only and audio-only features (runs X*).

AV-HuBERT is trained with modality dropout, so the same encoder maps lips alone and audio alone into one space of
speech units. Per face we encode the lips alone, per sample the ear-mix audio alone; the model then compares them
(does this face's mouth say what the microphones hear?).
Stage 'views' (NPU), per view:
  lips   every face track's 96 x 96 mouth crops (mouth.npy rows) -> centre 88 x 88, /255, (x - 0.421) / 0.165,
         chunks of <= 256 frames (padding mask), audio branch = zeros            -> <out>/views/<conv>_P<p>_v.npy [rows, 1024]
  audio  ear mix (int16 scale) -> logfbank 26 x 100 Hz (python_speech_features defaults) -> 4 stacked = 104 x 25 Hz,
         layer-normed per 256-frame window; windows every 192 frames (32 frames context each side), video = zeros
                                                                                   -> <out>/views/<conv>_P<p>_a.npy [frames, 1024]
Stage 'samples' (CPU), row i = EgoComZhao(split)[i], face slots in the dataset's order (<= 4):
  the 32 frames centred on the sample (k-16 .. k+15, the DOLPHIN window) averaged into 8 bins of 4 frames
  -> <out>/<split>_avhv.npy [N, 4, 8, 1024] f16 (zeros where no face / outside the track), <split>_avha.npy [N, 8, 1024] f16
怎么用: python -m avsl.avhubert_feats --stage views --shard 0 --nshards 8 --device npu:0 --out $R/avhfeat
        python -m avsl.avhubert_feats --stage samples --split train --shard 0 --nshards 8 --out $R/avhfeat  (after --init)
"""
import argparse, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .zhao_data import EgoComZhao
from .dolphin_feats import split_convs
from .gatefusion_egocom import gf_import, GF, WDIR
from labels.common import conv_info
from .asd_crops import CACHE

T, STRIDE, CTX, NB, WINF, D = 256, 192, 32, 8, 32, 1024


# ---------------------------------------------------------------- model
class AudioFE(nn.Module):
    def __init__(self, d=104, e=D):
        super().__init__(); self.proj = nn.Linear(d, e)

    def forward(self, x):                                  # [B, 104, T] -> [B, 1024, T]
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


def build(dev):
    gf_import()
    import yaml
    from omegaconf import OmegaConf
    from model.avhubert import AVHubertModel
    cfg = OmegaConf.create(yaml.safe_load(open(os.path.join(GF, 'config', 'model.yaml'))))['video_encoder']
    m = AVHubertModel(cfg); m.feature_extractor_audio = AudioFE()
    sd = torch.load(os.path.join(WDIR, 'large_noise_pt_noise_ft_433h_only_weights.pt'), map_location='cpu')
    sd = sd.get('model', sd); p = 'encoder.w2v_model.'
    r = m.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=False)
    assert not r.missing_keys, r.missing_keys
    print('unused ckpt keys:', r.unexpected_keys, flush=True)
    return m.eval().to(dev)


@torch.no_grad()
def encode(m, video=None, audio=None, pad=None):
    """video [B, 1, T, 88, 88] or audio [B, 104, T] (the other modality = zeros, as in modality dropout) -> [B, T, 1024]"""
    fv = m.feature_extractor_video(video) if video is not None else None
    fa = m.feature_extractor_audio(audio) if audio is not None else None
    fv = torch.zeros_like(fa) if fv is None else fv; fa = torch.zeros_like(fv) if fa is None else fa
    x = m.post_extract_proj(m.layer_norm(torch.cat([fa, fv], 1).transpose(1, 2)))
    return m.encoder(x, padding_mask=pad)[0]


# ---------------------------------------------------------------- audio features (python_speech_features.logfbank)
def _mel_fb(nfilt=26, nfft=512, sr=16000):
    hz2mel = lambda h: 2595 * np.log10(1 + h / 700.); mel2hz = lambda m: 700 * (10 ** (m / 2595.) - 1)
    pts = np.linspace(hz2mel(0), hz2mel(sr / 2), nfilt + 2); b = np.floor((nfft + 1) * mel2hz(pts) / sr)
    fb = np.zeros((nfilt, nfft // 2 + 1))
    for j in range(nfilt):
        for i in range(int(b[j]), int(b[j + 1])): fb[j, i] = (i - b[j]) / (b[j + 1] - b[j])
        for i in range(int(b[j + 1]), int(b[j + 2])): fb[j, i] = (b[j + 2] - i) / (b[j + 2] - b[j + 1])
    return fb


def logfbank104(wav, nfr):
    """int16-scale mono wav -> [nfr, 104] (frame k = logfbank frames 4k .. 4k+3)."""
    s = np.append(wav[0], wav[1:] - 0.97 * wav[:-1]).astype(np.float64)
    n = 4 * nfr; need = (n - 1) * 160 + 400
    if len(s) < need: s = np.pad(s, (0, need - len(s)))
    fr = np.lib.stride_tricks.sliding_window_view(s, 400)[::160][:n]
    pw = np.abs(np.fft.rfft(fr, 512)) ** 2 / 512
    f = pw @ _mel_fb().T; f = np.log(np.where(f == 0, np.finfo(float).eps, f))
    return f.reshape(nfr, 104).astype(np.float32)


# ---------------------------------------------------------------- stage views
def view_list():
    out = []
    for s in ('train', 'val', 'test'):
        for c in split_convs(s):
            for p in conv_info(c)['cams']:
                d = os.path.join(CACHE, c, f'P{p}')
                if os.path.exists(d + '/meta.npz'): out.append((c, p, d))
    return out


def run_lips(m, d, dev, bs=8):
    meta = np.load(d + '/meta.npz'); mouth = np.load(d + '/mouth.npy', mmap_mode='r')
    out = np.zeros((len(mouth), D), np.float16); jobs = []
    for o, ln in zip(meta['off'].astype(int), meta['len'].astype(int)):
        for s in range(0, ln, T): jobs.append((o + s, min(T, ln - s)))
    for b0 in range(0, len(jobs), bs):
        J = jobs[b0:b0 + bs]; x = np.zeros((bs, 1, T, 88, 88), np.float32); pad = np.ones((bs, T), bool); pad[:, 0] = False   # unused rows: 1 frame
        for i, (r0, n) in enumerate(J):
            x[i, 0, :n] = (np.asarray(mouth[r0:r0 + n, 4:92, 4:92], np.float32) / 255. - 0.421) / 0.165; pad[i, :n] = False
        h = encode(m, video=torch.from_numpy(x).to(dev), pad=torch.from_numpy(pad).to(dev)).half().cpu().numpy()
        for i, (r0, n) in enumerate(J): out[r0:r0 + n] = h[i, :n]
    return out


def run_audio(m, d, dev, bs=8):
    wav = np.load(d + '/audio16k.npy', mmap_mode='r').astype(np.float32).mean(1)
    nfr = int(np.ceil(len(wav) / 640)); fb = logfbank104(wav, nfr); out = np.zeros((nfr, D), np.float16)
    starts = list(range(0, max(nfr - CTX, 1), STRIDE))
    for b0 in range(0, len(starts), bs):
        S = starts[b0:b0 + bs]; x = np.zeros((bs, 104, T), np.float32); pad = np.ones((bs, T), bool); pad[:, 0] = False
        for i, s in enumerate(S):
            w = fb[s:s + T]; w = (w - w.mean()) / (w.std() + 1e-5)          # F.layer_norm over [T, 104]
            x[i, :, :len(w)] = w.T; pad[i, :len(w)] = False
        h = encode(m, audio=torch.from_numpy(x).to(dev), pad=torch.from_numpy(pad).to(dev)).half().cpu().numpy()
        for i, s in enumerate(S):
            k0 = 0 if s == 0 else CTX; k1 = T if s == starts[-1] else CTX + STRIDE
            a0, a1 = s + k0, min(s + k1, nfr)
            if a1 > a0: out[a0:a1] = h[i, k0:k0 + a1 - a0]
    return out


# ---------------------------------------------------------------- stage samples
def slots(V, k, K=4):
    m = V.m
    return sorted(V.at.get(k, []), key=lambda ti: (m['note'][ti] == 2, ti))[:K]


def bins(arr, r0, r1, lo, hi):
    """mean of rows in [r0, r1) clipped to [lo, hi), 8 bins of WINF / NB frames -> [8, 1024] (zeros where empty)."""
    w = np.zeros((WINF, D), np.float32); a0, a1 = max(r0, lo), min(r1, hi)
    if a1 > a0: w[a0 - r0:a1 - r0] = arr[a0:a1]
    return w.reshape(NB, WINF // NB, D).mean(1)


def run_samples(a):
    base = EgoComZhao(split_convs(a.split), train=False)
    V_ = np.lib.format.open_memmap(f'{a.out}/{a.split}_avhv.npy', 'r+'); A_ = np.lib.format.open_memmap(f'{a.out}/{a.split}_avha.npy', 'r+')
    fval = np.load(os.path.join(a.feats, f'{a.split}_fvalid.npy'))
    rows = {}
    for i, (vi, k) in enumerate(base.index): rows.setdefault(vi, []).append((i, k))
    mine = [vi for vi in sorted(rows) if vi % a.nshards == a.shard]; t0 = time.time(); bad = 0
    for n, vi in enumerate(mine):
        V = base.views[vi]; d = os.path.dirname(V.frames.filename); c, p = d.rstrip('/').split('/')[-2:]
        lv = np.load(f'{a.out}/views/{c}_{p}_v.npy', mmap_mode='r'); la = np.load(f'{a.out}/views/{c}_{p}_a.npy', mmap_mode='r')
        m = V.m; idx, xv, xa = [], [], []
        for i, k in rows[vi]:
            tis = slots(V, k); f = np.zeros((4, NB, D), np.float32)
            if len(tis) != int(fval[i].sum()): bad += 1
            for j, ti in enumerate(tis):
                o, f0, ln = int(m['off'][ti]), int(m['f0'][ti]), int(m['len'][ti]); r = o + k - f0
                f[j] = bins(lv, r - WINF // 2, r + WINF // 2, o, o + ln)
            idx.append(i); xv.append(f.astype(np.float16)); xa.append(bins(la, k - WINF // 2, k + WINF // 2, 0, len(la)).astype(np.float16))
        idx = np.array(idx); V_[idx] = np.stack(xv); A_[idx] = np.stack(xa)
        print(f'{a.split} shard {a.shard} view {n + 1}/{len(mine)} samples {len(idx)} slot_mismatch {bad} {time.time() - t0:.0f}s', flush=True)
    V_.flush(); A_.flush()
    open(f'{a.out}/{a.split}_done_{a.shard}.txt', 'w').write(f'views {len(mine)} slot_mismatch {bad}\n')
    print('SHARD_DONE', a.split, a.shard, bad, flush=True)


def main():
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--stage', default='views')
    g.add_argument('--split', default='train'); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--device', default='npu:0'); g.add_argument('--init', action='store_true'); g.add_argument('--limit', type=int, default=0)
    g.add_argument('--feats', default=''); a = g.parse_args(); os.makedirs(a.out + '/views', exist_ok=True)
    if a.init:
        for s in ('train', 'val', 'test'):
            n = len(EgoComZhao(split_convs(s), train=False))
            np.lib.format.open_memmap(f'{a.out}/{s}_avhv.npy', 'w+', np.float16, (n, 4, NB, D)).flush()
            np.lib.format.open_memmap(f'{a.out}/{s}_avha.npy', 'w+', np.float16, (n, NB, D)).flush(); print(s, n, flush=True)
        return
    if a.stage == 'samples': return run_samples(a)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    m = build(a.device); vl = view_list(); mine = vl[a.shard::a.nshards][:a.limit or None]; t0 = time.time()
    for n, (c, p, d) in enumerate(mine):
        fv, fa = f'{a.out}/views/{c}_P{p}_v.npy', f'{a.out}/views/{c}_P{p}_a.npy'
        if os.path.exists(fa) and not a.limit: continue
        lv = run_lips(m, d, a.device); np.save(fv + '.tmp.npy', lv); os.replace(fv + '.tmp.npy', fv)
        la = run_audio(m, d, a.device); np.save(fa + '.tmp.npy', la); os.replace(fa + '.tmp.npy', fa)
        print(f'views shard {a.shard} {n + 1}/{len(mine)} {c} P{p} lips {len(lv)} audio {len(la)} {time.time() - t0:.0f}s', flush=True)
    print('SHARD_DONE views', a.shard, len(mine), round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
