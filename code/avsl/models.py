"""Zhao et al. 2023 audio-visual speaker-localization framework on EgoCom, with the original ViT backbone or DOLPHIN.

ZhaoAVSL   = their model/audio_visual_transformer_attention.py, unchanged in structure: full-frame ViT (192-d,
             6 layers, from scratch as in their code) + audio ViT on spatial-audio patches, one multi-head attention
             over the two CLS tokens, fc -> 2-class map, CE with weight 100 on positives. Changes forced by EgoCom:
             input = GCC-PHAT of the 1 binaural pair + log-mel of each ear (Zhao: 15 GCC pairs of a 6-mic array);
             map = image plane 36x64 (Zhao: 90x180 sphere from motion capture). Added: wearer / off-screen heads.
DolphinAVSL = same framework, backbone swapped for DOLPHIN (JusperLee/Dolphin): each visible face's 32-frame mouth
             clip -> DOLPHIN video encoder (DP-LipCoder, frozen as in DOLPHIN) + video blocks; ear-mix waveform ->
             DOLPHIN audio encoder; DOLPHIN's audio-visual fusion conditions the audio on that face's lips
             [+ DOLPHIN separator when sep=True]; pooled -> one token per face (+ box embedding). The spatial cue
             (which DOLPHIN, a mono model, lacks) comes from a light version of Zhao's spatial-audio branch.
             Zhao's attention then runs over [spatial-audio CLS, face tokens]; heads: per-face speaking, Zhao map,
             wearer, off-screen.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import ViTConfig, ViTModel
from .zhao_ref import PositionalEncoding, MultiHeadAttention

SR, NFFT, HOP, NLAG, NMEL, AT = 16000, 512, 160, 48, 48, 128


def mel_fb(n_mels=NMEL, n_fft=NFFT, sr=SR, fmin=50.0, fmax=8000.0):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0); mel2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)); bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return torch.from_numpy(fb)


class SpatialFeatures(nn.Module):
    """wav [B,2,S] -> [B,3,128,48]: GCC-PHAT of the ear pair (48 lags) + log-mel of each ear (48 bands).
    Real arithmetic only (Kunlun XPU: no complex division / irfft; Ascend NPU: complex support is partial):
    the STFT is framing + matmul with fixed cos/sin tables (same as torch.stft, center/reflect, periodic Hann),
    and the 48 needed lags of the inverse FFT are one matmul too."""
    def __init__(self):
        super().__init__()
        self.register_buffer('win', torch.hann_window(NFFT), persistent=False)
        self.register_buffer('fb', mel_fb(), persistent=False)
        f = np.arange(NFFT // 2 + 1); lag = np.arange(-NLAG // 2, NLAG // 2)
        w = np.full(len(f), 2.0); w[0] = w[-1] = 1.0
        ang = 2 * np.pi * np.outer(lag, f) / NFFT
        self.register_buffer('ic', torch.tensor(w * np.cos(ang) / NFFT, dtype=torch.float32), persistent=False)
        self.register_buffer('is_', torch.tensor(w * np.sin(ang) / NFFT, dtype=torch.float32), persistent=False)
        t = np.arange(NFFT); a2 = 2 * np.pi * np.outer(t, f) / NFFT
        self.register_buffer('fc', torch.tensor(np.cos(a2), dtype=torch.float32), persistent=False)    # [512,257]
        self.register_buffer('fs', torch.tensor(-np.sin(a2), dtype=torch.float32), persistent=False)

    def stft(self, x):
        """x [N,S] -> [N,F,T,2] (re, im), equal to torch.view_as_real(torch.stft(x, NFFT, HOP, window, center=True))."""
        x = F.pad(x[:, None], (NFFT // 2, NFFT // 2), mode='reflect')[:, 0]
        fr = x.unfold(-1, NFFT, HOP) * self.win                                     # [N,T,512]
        return torch.stack([fr @ self.fc, fr @ self.fs], -1).transpose(1, 2)        # [N,F,T,2]

    def forward(self, wav):
        B = wav.shape[0]
        X = self.stft(wav.reshape(B * 2, -1).float())
        X = X.reshape(B, 2, X.shape[1], X.shape[2], 2)[:, :, :, :AT]              # [B,2,F,T,(re,im)]
        a, b = X[:, 0], X[:, 1]
        rr = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]                         # a * conj(b)
        ri = a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]
        mag = torch.sqrt(rr ** 2 + ri ** 2) + 1e-8; rr, ri = rr / mag, ri / mag
        gcc = torch.einsum('lf,bft->btl', self.ic, rr) - torch.einsum('lf,bft->btl', self.is_, ri)   # [B,T,48]
        mel = torch.log(torch.einsum('mf,bcft->bctm', self.fb, (X ** 2).sum(-1)) + 1e-6)          # [B,2,T,48]
        return torch.cat([gcc[:, None], mel], 1)


def vit(layers=6):
    return ViTModel(ViTConfig(image_size=224, patch_size=16, num_channels=3, hidden_size=192, num_hidden_layers=layers,
                              num_attention_heads=3, intermediate_size=768), add_pooling_layer=False)


def encode(v, x):
    """run a ViTModel's transformer layers on ready-made tokens (transformers 4: v.encoder; 5: v.layers)."""
    if hasattr(v, 'encoder'):
        return v.encoder(x).last_hidden_state
    for layer in v.layers:
        x = layer(x); x = x[0] if isinstance(x, tuple) else x
    return x


class SpatialAudio(nn.Module):
    """Zhao's audio branch: patch conv (8x6) + BatchNorm, CLS, sinusoid positions, ViT encoder."""
    def __init__(self, d=192, layers=6):
        super().__init__()
        self.feat = SpatialFeatures()
        self.split = nn.Sequential(nn.Conv2d(3, d, (8, 6), (8, 6)), nn.BatchNorm2d(d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = PositionalEncoding(d, n_position=200)
        self.drop = nn.Dropout(0.1); self.vit = vit(layers)

    def forward(self, wav):
        x = self.split(self.feat(wav)).flatten(2).transpose(1, 2)                   # [B,128,d]
        x = self.drop(self.pos(torch.cat([self.cls.expand(len(x), -1, -1), x], 1)))
        return self.vit.layernorm(encode(self.vit, x))


class MapHead(nn.Module):
    """Zhao: fc1/fc2 -> two half-size maps -> x2 upsample -> 2-class logits."""
    def __init__(self, din, hw=(36, 64)):
        super().__init__()
        self.h, self.w = hw[0] // 2, hw[1] // 2
        self.fc1, self.fc2 = nn.Linear(din, self.h * self.w), nn.Linear(din, self.h * self.w)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, o):
        return self.up(torch.stack([self.fc1(o).view(-1, self.h, self.w), self.fc2(o).view(-1, self.h, self.w)], 1))


def xavier(module):
    for p in module.parameters():
        if p.dim() > 1 and p.requires_grad:
            nn.init.xavier_uniform_(p)


class ZhaoAVSL(nn.Module):
    def __init__(self, d=192, nhead=4, map_hw=(36, 64)):
        super().__init__()
        self.audio = SpatialAudio(d); self.image = vit(6)
        self.att = MultiHeadAttention(n_head=nhead, d_model=d, d_k=d, d_v=d)
        self.map = MapHead(2 * d, map_hw); self.wearer = nn.Linear(d, 1); self.off = nn.Linear(2 * d, 1)
        xavier(self)                                                  # Zhao: xavier on every weight matrix

    def forward(self, b):
        a = self.audio(b['wav'])[:, 0]
        v = self.image(pixel_values=b['image']).last_hidden_state[:, 0]
        o = self.att(*(torch.stack([a, v], 1),) * 3, None)
        o = torch.cat([o[:, 0], o[:, 1]], -1)
        return {'map': self.map(o), 'wearer': self.wearer(a).squeeze(-1), 'off': self.off(o).squeeze(-1)}


class DolphinAVSL(nn.Module):
    def __init__(self, dolphin, d=192, nhead=4, map_hw=(36, 64), sep=False, spatial_layers=2):
        super().__init__()
        self.venc = dolphin.video_encoder.eval()
        for p in self.venc.parameters():
            p.requires_grad = False                                   # DOLPHIN freezes its video encoder too
        self.pre_v, self.vblocks = dolphin.pre_v1, dolphin.video_blocks
        self.aenc, self.proj, self.fuse = dolphin.audio_encoder, dolphin.feature_projector, dolphin.modalfuse
        self.sep = dolphin.separator if sep else None
        self.audio = SpatialAudio(d, spatial_layers)
        self.face = nn.Sequential(nn.Linear(128 + 64, d), nn.GELU(), nn.Linear(d, d)); self.boxe = nn.Linear(4, d)
        self.att = MultiHeadAttention(n_head=nhead, d_model=d, d_k=d, d_v=d)
        self.map = MapHead(2 * d, map_hw); self.flog = nn.Linear(d, 1); self.wearer = nn.Linear(d, 1); self.off = nn.Linear(2 * d, 1)
        for m in (self.audio, self.face, self.boxe, self.att, self.map, self.flog, self.wearer, self.off):
            xavier(m)                                                 # DOLPHIN parts keep their pretrained weights

    def train(self, mode=True):
        super().train(mode); self.venc.eval(); return self

    def face_tokens(self, b):
        B, K = b['fvalid'].shape
        mouth = b['mouth'].flatten(0, 1)                               # [BK,1,32,88,88]
        with torch.no_grad():
            f = self.venc(mouth)                                       # [BK,32,3872]
        v = self.vblocks(self.pre_v(f.permute(0, 2, 1).contiguous()))  # [BK,64,32]
        mix = b['wav'].mean(1)                                         # [B,S] ear mix (DOLPHIN is mono)
        e = self.proj(self.aenc(mix))                                  # [B,128,~5117]
        e = e[:, None].expand(-1, K, -1, -1).flatten(0, 1)
        x = self.fuse(e, v)                                            # DOLPHIN AV fusion, [BK,128,T]
        if self.sep is not None:
            x = self.sep(x)[0]
        x = F.adaptive_avg_pool1d(x, 32)[..., 8:24].mean(-1)          # centre 0.64 s around the frame
        fm = b['fmask'].flatten(0, 1).float()[:, None]
        vl = (v * fm).sum(-1) / fm.sum(-1).clamp(min=1)
        tok = self.face(torch.cat([x, vl], -1)).view(B, K, -1) + self.boxe(b['box'])
        return tok

    def forward(self, b):
        a = self.audio(b['wav'])[:, 0]
        ft = self.face_tokens(b)
        seq = torch.cat([a[:, None], ft], 1)                           # [B,1+K,d]
        valid = torch.cat([torch.ones_like(b['fvalid'][:, :1]), b['fvalid']], 1)
        o = self.att(seq, seq, seq, valid[:, None, :].expand(-1, seq.shape[1], -1))
        fv = b['fvalid'].float()[..., None]
        pooled = (o[:, 1:] * fv).sum(1) / fv.sum(1).clamp(min=1)
        oa = torch.cat([o[:, 0], pooled], -1)
        return {'map': self.map(oa), 'face': self.flog(o[:, 1:]).squeeze(-1), 'wearer': self.wearer(a).squeeze(-1),
                'off': self.off(oa).squeeze(-1)}


def build(name, dolphin_dir=None, **kw):
    if name == 'zhao':
        return ZhaoAVSL(**kw)
    import sys
    sys.path.insert(0, dolphin_dir)
    from look2hear.models.dolphin import Dolphin
    return DolphinAVSL(Dolphin.from_pretrained(kw.pop('dolphin_weights', 'JusperLee/Dolphin')), sep=(name == 'dolphin_sep'), **kw)


def count(m):
    return round(sum(p.numel() for p in m.parameters()) / 1e6, 2), round(sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6, 2)
