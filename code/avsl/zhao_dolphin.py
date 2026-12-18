"""Runs B / C / D: Zhao et al.'s framework with the full-frame image ViT replaced by DOLPHIN per-face features.

Unchanged from avsl.zhao_model (Zhao): GCC-PHAT audio branch (patch conv + BN, CLS, sinusoid positions, 6-layer ViT,
layernorm), the 4-head MultiHeadAttention fusion, fc1/fc2 -> 2 x 45 x 90 -> x2 upsample head, xavier init, and the
whole training / test protocol (avsl.train_zhao). Changed: instead of [audio CLS, image CLS] the attention runs over
[audio CLS, one token per visible face]; a face token = MLP(frozen DOLPHIN features of that face, see
avsl.dolphin_feats) + linear embedding of its box (x1, y1, x2, y2 in [0, 1]); the head input is
[audio CLS output, mean of the valid face-token outputs] (zeros when no face is visible).
"""
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset
from .zhao_model import AudioVisualTransformerAttention, _encode
from .zhao_ref import MultiHeadAttention


class ZhaoDolphin(nn.Module):
    def __init__(self, fdim, d_model=192, nhead=4, in_ch=1, aux=0, ndir=8, face=0, speech=0, nbin=8, avh=0, ncfg=0):
        super().__init__()
        z = AudioVisualTransformerAttention(d_model, nhead, in_ch)          # take Zhao's audio branch modules as they are
        self.position_enc, self.audio_split, self.audio_model = z.position_enc, z.audio_split, z.audio_model
        self.audio_cls_token, self.dropout = z.audio_cls_token, z.dropout
        self.face = nn.Sequential(nn.LayerNorm(fdim), nn.Linear(fdim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.boxe = nn.Linear(4, d_model)
        self.attention = MultiHeadAttention(n_head=nhead, d_model=d_model, d_k=d_model, d_v=d_model)
        self.fc1 = nn.Linear(d_model * 2, 4050); self.fc2 = nn.Linear(d_model * 2, 4050)
        self.Upsample = nn.Upsample(scale_factor=2)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # direction experiment: extra heads on the same fused vector, created after the init above so that every
        # B parameter gets exactly the same initial values (aux 1: speaker-state head; aux 2: + direction head)
        self.aux = aux
        if aux >= 1:
            self.state_head = nn.Linear(d_model * 2, 4); nn.init.xavier_uniform_(self.state_head.weight)
        if aux >= 2:
            self.dir_head = nn.Linear(d_model * 2, ndir); nn.init.xavier_uniform_(self.dir_head.weight)
        # per-face speaking head (11-25): [face token output, audio CLS output] -> logit "this face speaks"; created
        # last for the same reason (B's parameters keep their initial values)
        self.face_on = face
        if face:
            self.face_head = nn.Sequential(nn.Linear(d_model * (3 if speech else 2), d_model), nn.GELU(), nn.Linear(d_model, 1))
        # Whisper speech token (11-26, runs W*): frozen Whisper features of the ear mix, 8 time bins x speech dims ->
        # per-bin 64-d projection, flattened (keeps the timing) -> one token in the fusion attention; the face head
        # also sees its output. Created last (all earlier parameters keep their initial values).
        self.speech_on = speech
        if speech:
            self.sp_bin = nn.Sequential(nn.LayerNorm(speech), nn.Linear(speech, 64), nn.GELU())
            self.sp_tok = nn.Sequential(nn.Linear(64 * nbin, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # AV-HuBERT lip / audio features (11-26, runs X*): per face the lips-only features, per sample the audio-only
        # features (8 time bins each); per bin both are projected to 64-d and their element-wise product added (lets
        # the model compare what the mouth says with what is heard), flattened over the bins -> MLP -> added to the
        # face token. Created last (all earlier parameters keep their initial values).
        self.avh_on = avh
        if avh:
            self.av_v = nn.Sequential(nn.LayerNorm(avh), nn.Linear(avh, 64)); self.av_a = nn.Sequential(nn.LayerNorm(avh), nn.Linear(avh, 64))
            self.av_tok = nn.Sequential(nn.Linear(nbin * 64 * 3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # sensor-configuration encoding (11-29, ICML plan): an embedding of the recording's sensor configuration
        # (zhao_data.CFG ids) added to the audio CLS token, so one model can read mono / film stereo / binaural inputs
        # knowing which it is given. Created last (all earlier parameters keep their initial values).
        self.cfg_emb = nn.Embedding(ncfg, d_model) if ncfg else None
        if ncfg: nn.init.normal_(self.cfg_emb.weight, std=0.02)

    def forward(self, gcc, faces, fvalid, box, speech=None, avhv=None, avha=None, cfg=None):
        a = self.audio_split(gcc)
        a = a.reshape(a.shape[0], a.shape[1], a.shape[2] * a.shape[3]).permute(0, 2, 1)
        cls = self.audio_cls_token.expand(gcc.shape[0], -1, -1)
        if self.cfg_emb is not None: cls = cls + self.cfg_emb(cfg)[:, None]
        a = torch.cat((cls, a), dim=1)
        a = self.audio_model.layernorm(_encode(self.audio_model, self.dropout(self.position_enc(a))))
        ft = self.face(faces.float()) + self.boxe(box)                       # [B, K, d]
        if self.avh_on:
            v = self.av_v(avhv.float()); au = self.av_a(avha.float())[:, None].expand(-1, v.shape[1], -1, -1)   # [B, K, 8, 64]
            ft = ft + self.av_tok(torch.cat((v, au, v * au), -1).flatten(2))
        ns = 1 if self.speech_on else 0                                     # speech token sits right after the audio CLS
        pre = [a[:, :1]] + ([self.sp_tok(self.sp_bin(speech.float()).flatten(1))[:, None]] if ns else [])
        seq = torch.cat(pre + [ft], 1)
        valid = torch.cat((torch.ones_like(fvalid[:, :1 + ns]), fvalid), 1).float()
        out = self.attention(seq, seq, seq, valid[:, None, :].expand(-1, seq.shape[1], -1))
        fo = out[:, 1 + ns:]                                                 # face-token outputs [B, K, d]
        if getattr(self, 'keep_tokens', False):                              # avsl.s1_export: fused tokens for the temporal stage
            self.last = {'a': out[:, 0], 's': out[:, 1] if ns else None, 'f': fo}
        fv = fvalid.float()[..., None]
        pooled = (fo * fv).sum(1) / fv.sum(1).clamp(min=1)
        o = torch.cat((out[:, 0], pooled), -1)
        m = self.Upsample(torch.stack([self.fc1(o).reshape(-1, 45, 90), self.fc2(o).reshape(-1, 45, 90)], dim=1))
        if not self.aux and not self.face_on:
            return m
        fl = None
        if self.face_on:
            ctx = [out[:, :1].expand(-1, fo.shape[1], -1)] + ([out[:, 1:2].expand(-1, fo.shape[1], -1)] if ns else [])
            fl = self.face_head(torch.cat([fo] + ctx, -1))[..., 0]          # [B, K]
        return m, {'state': self.state_head(o) if self.aux >= 1 else None, 'dir': self.dir_head(o) if self.aux >= 2 else None,
                   'face': fl}


class WithFeats(Dataset):
    """EgoComZhao + the precomputed DOLPHIN features of the same sample (feature dims [lo, hi))."""
    def __init__(self, base, feats_npy, fvalid_npy, lo=0, hi=None, speech_npy=None, avh_prefix=None):
        self.b, self.fp, self.vp, self.lo, self.hi, self.sp = base, feats_npy, fvalid_npy, lo, hi, speech_npy
        self.f = self.v = self.s = self.av = None; self.avp = avh_prefix

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        if self.f is None:
            self.f, self.v = np.load(self.fp, mmap_mode='r'), np.load(self.vp, mmap_mode='r')
            if self.sp: self.s = np.load(self.sp, mmap_mode='r')
            if self.avp: self.av = (np.load(self.avp + '_avhv.npy', mmap_mode='r'), np.load(self.avp + '_avha.npy', mmap_mode='r'))
        s = self.b[i]
        assert bool((self.v[i] == s['fvalid'].numpy()).all()), f'face slots differ at sample {i}'
        s['faces'] = torch.from_numpy(np.array(self.f[i, :, self.lo:self.hi], np.float32))
        if self.s is not None: s['speech'] = torch.from_numpy(np.array(self.s[i], np.float32))
        if self.av is not None:
            s['avhv'] = torch.from_numpy(np.array(self.av[0][i], np.float32)); s['avha'] = torch.from_numpy(np.array(self.av[1][i], np.float32))
        return s
