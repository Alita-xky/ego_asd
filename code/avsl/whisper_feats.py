"""Frozen Whisper-large-v3 speech features for every Zhao-format EgoCom sample (runs W*).

Row i belongs to EgoComZhao(split)[i] (same order as avsl.dolphin_feats). Per view, the ear-mix 16 kHz waveform (mean of
the two channels of audio16k.npy, /32768) is encoded in 30 s windows every 20 s (the first / last 5 s of a window are
only context; Whisper's own log-mel, 128 bands), giving 50 Hz tokens. For a sample at frame k the 1.28 s centred on
the frame (the DOLPHIN window) = 64 tokens are averaged into 8 time bins; per bin the output of encoder block 16 and
the final (ln_post) output are stored side by side.
NOTE (12-25): in that default mode a token sees 5-25 s of FUTURE audio through Whisper's attention, so the features are
not online. --causal P (the online version): every sample is encoded on its own window = the past P s + the 0.64 s
after the frame centre (= the end of the 1.28 s span; zeros before the recording start / after its end), and its 8
bins are the last 64 tokens of that window -> nothing after centre + 0.64 s is ever seen (same look-ahead as DOLPHIN /
GCC). Positional embedding = its first n entries. --half: encoder in float16 (speed; used with --causal).
记什么: <out>/<split>_speech.npy [N, 8, 2560] float16  ([:, :, :1280] block 16, [:, :, 1280:] final)
怎么用: python -m avsl.whisper_feats --init --out $R/wfeat          (once: creates the arrays)
        python -m avsl.whisper_feats --split train --shard 0 --nshards 6 --device npu:0 --out $R/wfeat
        online: same with --causal 6 --half --out $R/wfeat_c  (training then reads it with AVSL_SPEECH_SUFFIX=_c)
"""
import argparse, importlib.util, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .zhao_data import EgoComZhao, FPS
from .dolphin_feats import split_convs
from labels.common import MODELS

SR, CH, HOP_S, CTX_S, NB, WIN_S, MID = 16000, 30, 20, 5, 8, 1.28, 16
GF = os.path.join(MODELS, 'GateFusion')


def _whisper_mod():
    spec = importlib.util.spec_from_file_location('gf_whisper', os.path.join(GF, 'model', 'whisper.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


class WhisperEnc(nn.Module):
    """OpenAI Whisper AudioEncoder (same parameter names as the released checkpoint's 'encoder.*')."""
    def __init__(self, n_mels=128, n_ctx=1500, n_state=1280, n_head=20, n_layer=32):
        super().__init__(); W = _whisper_mod()
        self.conv1 = nn.Conv1d(n_mels, n_state, 3, padding=1); self.conv2 = nn.Conv1d(n_state, n_state, 3, stride=2, padding=1)
        self.register_buffer('positional_embedding', W.sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList([W.ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)])
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, x):                                   # [B, 128, 3000] -> block MID output, final output [B, 1500, 1280]
        x = F.gelu(self.conv2(F.gelu(self.conv1(x)))).permute(0, 2, 1)
        x = x + self.positional_embedding[:x.shape[1]].to(x.dtype)
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i + 1 == MID: mid = x
        return mid, self.ln_post(x.to(self.ln_post.weight.dtype))


def load_encoder(dev):
    ck = torch.load(os.path.join(MODELS, 'gatefusion', 'large-v3.pt'), map_location='cpu')
    sd = {k[8:]: v for k, v in ck['model_state_dict'].items() if k.startswith('encoder.')}
    m = WhisperEnc(); r = m.load_state_dict(sd, strict=True)
    return m.eval().to(dev)


_FILT = None
def log_mel(a):
    """Whisper's log_mel_spectrogram (n_fft 400, hop 160, 128 mel bands) of a [B, CH*SR] float32 tensor."""
    global _FILT
    if _FILT is None:
        _FILT = torch.from_numpy(np.load(os.path.join(GF, 'assets', 'mel_filters.npz'))['mel_128'])
    st = torch.stft(a, 400, 160, window=torch.hann_window(400), return_complex=True)
    mag = st[..., :-1].abs() ** 2
    lg = torch.clamp(_FILT @ mag, min=1e-10).log10()
    lg = torch.maximum(lg, lg.amax(dim=(1, 2), keepdim=True) - 8.0)
    return (lg + 4.0) / 4.0


@torch.no_grad()
def view_tokens(enc, wav, dev, bs=4):
    """wav [L] float32 in [-1, 1] -> [ceil(L / 320), 2, 1280] float16 at 50 Hz (token j covers j*20 ms .. +20 ms)."""
    n50 = int(np.ceil(len(wav) / 320)); out = np.zeros((n50, 2, 1280), np.float16)
    starts = list(range(0, max(len(wav) - CTX_S * SR, 1), HOP_S * SR))
    for b0 in range(0, len(starts), bs):
        ss = starts[b0:b0 + bs]
        x = np.zeros((len(ss), CH * SR), np.float32)
        for i, s in enumerate(ss):
            seg = wav[s:s + CH * SR]; x[i, :len(seg)] = seg
        mid, fin = enc(log_mel(torch.from_numpy(x)).to(dev))
        h = torch.stack((mid, fin), 2).half().cpu().numpy()                     # [b, 1500, 2, 1280]
        for i, s in enumerate(ss):
            j0 = s // 320
            keep0 = 0 if s == 0 else CTX_S * 50                                # first window keeps its start
            keep1 = 1500 if s == starts[-1] else (CTX_S + HOP_S) * 50          # last window keeps its end
            a0, a1 = j0 + keep0, min(j0 + keep1, n50)
            if a1 > a0: out[a0:a1] = h[i, keep0:keep0 + a1 - a0]
    return out


def half_enc(enc):
    """float16 encoder, LayerNorms kept in float32 (Whisper's LayerNorm runs on x.float(); the NPU kernel wants one dtype)"""
    enc = enc.half()
    for m in enc.modules():
        if isinstance(m, nn.LayerNorm): m.float()
    return enc


@torch.no_grad()
def causal_bins(enc, wav, ks, past_s, dev, half, bs=64):
    """--causal: [len(ks), 8, 2560] float16; sample k = window [centre + 0.64 - past_s - 0.64 .. centre + 0.64] s."""
    L = int(round((past_s + WIN_S / 2) * SR)); L -= L % 320; nt = L // 320; n = int(round(WIN_S * 50))
    out = np.zeros((len(ks), NB, 2560), np.float16)
    for b0 in range(0, len(ks), bs):
        kb = ks[b0:b0 + bs]; x = np.zeros((len(kb), L), np.float32)
        for i, k in enumerate(kb):
            e = int(round(((k + 0.5) / FPS + WIN_S / 2) * SR)); s = e - L
            a0, a1 = max(s, 0), min(e, len(wav))
            if a1 > a0: x[i, a0 - s:a1 - s] = wav[a0:a1]
        mel = log_mel(torch.from_numpy(x)).to(dev)
        mid, fin = enc(mel.half() if half else mel)
        assert mid.shape[1] == nt, (mid.shape, nt)
        h = torch.stack((mid[:, -n:].float(), fin[:, -n:].float()), 2)          # [b, 64, 2, 1280]
        out[b0:b0 + len(kb)] = h.reshape(len(kb), NB, n // NB, 2560).mean(2).half().cpu().numpy()
    return out


def sample_bins(tok, k):
    """[8, 2560] for the 1.28 s centred on frame k (zeros outside the recording)."""
    c = (k + 0.5) / FPS; j0 = int(round((c - WIN_S / 2) * 50)); n = int(round(WIN_S * 50))
    w = np.zeros((n, 2, 1280), np.float32); a0, a1 = max(j0, 0), min(j0 + n, len(tok))
    if a1 > a0: w[a0 - j0:a1 - j0] = tok[a0:a1]
    return w.reshape(NB, n // NB, 2 * 1280).mean(1).astype(np.float16)


def main():
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--split', default='train')
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--device', default='npu:0'); g.add_argument('--init', action='store_true'); g.add_argument('--init_splits', default='train,val,test'); g.add_argument('--limit', type=int, default=0)
    g.add_argument('--causal', type=float, default=0, help='12-25 online features: past seconds per sample (0 = original 30 s windows)')
    g.add_argument('--half', type=int, default=0); g.add_argument('--bs', type=int, default=64)
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.init:
        for s in a.init_splits.split(','):              # Ego4D 11-28: test first, train/val later
            n = len(EgoComZhao(split_convs(s), train=False))
            np.lib.format.open_memmap(f'{a.out}/{s}_speech.npy', 'w+', np.float16, (n, NB, 2560)).flush(); print(s, n, flush=True)
        return
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    base = EgoComZhao(split_convs(a.split), train=False)
    arr = np.lib.format.open_memmap(f'{a.out}/{a.split}_speech.npy', 'r+')
    assert arr.shape[0] == len(base), (arr.shape, len(base))
    rows = {}
    for i, (vi, k) in enumerate(base.index): rows.setdefault(vi, []).append((i, k))
    enc = load_encoder(a.device); t0 = time.time(); done = 0
    if a.half: enc = half_enc(enc)
    mine = [vi for vi in sorted(rows) if vi % a.nshards == a.shard][:a.limit or None]
    for vi in mine:
        V = base.views[vi]; d = V.dir
        wav = np.load(os.path.join(d, 'audio16k.npy'), mmap_mode='r').astype(np.float32).mean(1) / 32768.0
        idx = np.array([i for i, _ in rows[vi]])
        if a.causal: arr[idx] = causal_bins(enc, wav, [k for _, k in rows[vi]], a.causal, a.device, a.half, a.bs)
        else:
            tok = view_tokens(enc, wav, a.device); arr[idx] = np.stack([sample_bins(tok, k) for _, k in rows[vi]])
        done += 1; print(f'{a.split} shard {a.shard} view {done}/{len(mine)} samples {len(idx)} audio {len(wav) / SR:.0f}s '
                         f'{time.time() - t0:.0f}s', flush=True)
    arr.flush()
    if not a.limit:
        open(f'{a.out}/{a.split}_done_{a.shard}.txt', 'w').write(f'views {len(mine)} seconds {time.time() - t0:.0f}\n')
    print('SHARD_DONE', a.split, a.shard, len(mine), round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
