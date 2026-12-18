"""EgoCom samples for the speaker-localization framework, read from the prep cache.

One sample = one camera view at one frame k (every STEP-th 25 fps frame, like Zhao's per-frame chunks):
  wav    [2, 20480]   binaural 16 kHz, 1.28 s centred on frame k (Zhao: 6-mic 48 kHz, 1.25 s)
  image  [3,224,224]  the full frame, scaled to [-1, 1] (Zhao's ViT image processor: mean 0.5, std 0.5)
  mouth  [K,1,32,88,88]  up to K faces visible at k: 32 mouth frames around k, DOLPHIN normalisation
  fmask  [K,32]       which of those frames exist; fvalid [K] face slot used; box [K,4] (x1,y1,x2,y2)/(W,H)
  flabel [K]          1 speaking / 0 not / -1 unknown identity (ignored in the loss)
  map    [Hm,Wm]      Zhao-style target on the image plane: cells covered by a speaking person's face box
                      (Zhao: discs on a 90x180 sphere from motion capture; EgoCom has none, so in-view only)
  peaks  [Hm,Wm]      one cell per speaking person (box centre), for Zhao's peak-distance metric
  wearer, off         wearer speaking / someone speaking off screen at k
怎么用: ds = EgoComAVSL(conversation_ids, train=True); torch DataLoader(ds, batch_size=..)
"""
import os
import numpy as np, torch
from torch.utils.data import Dataset

CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
SR, FPS, WIN_S, VT = 16000, 25, 20480, 32
MEAN, STD = 0.421, 0.165


class View:
    def __init__(self, d):
        self.audio = np.load(d + '/audio16k.npy', mmap_mode='r')
        self.frames = np.load(d + '/frames.npy', mmap_mode='r')
        self.mouth = np.load(d + '/mouth.npy', mmap_mode='r')
        m = np.load(d + '/meta.npz'); self.m = {k: m[k] for k in m.files}
        self.n, self.step = int(self.m['n']), int(self.m['step'])
        self.W, self.H = max(int(self.m['W']), 1), max(int(self.m['H']), 1)
        self.at = {}                                   # frame -> track indices visible there
        for ti, (f0, ln) in enumerate(zip(self.m['f0'], self.m['len'])):
            for k in range(f0, f0 + ln):
                if k % self.step == 0:
                    self.at.setdefault(k, []).append(ti)


class EgoComAVSL(Dataset):
    def __init__(self, convs, train=True, K=4, map_hw=(36, 64), cache=CACHE):
        self.train, self.K, self.hw = train, K, map_hw
        self.views, self.index = [], []
        for c in convs:
            for v in sorted(os.listdir(os.path.join(cache, c))) if os.path.isdir(os.path.join(cache, c)) else []:
                if not v.startswith('P'):
                    continue
                vi = len(self.views); V = View(os.path.join(cache, c, v)); self.views.append(V)
                for k in range(0, V.n, V.step):
                    if VT // 2 <= k <= V.n - VT // 2:
                        self.index.append((vi, k))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        vi, k = self.index[i]; V = self.views[vi]; m = V.m
        c = int(round(k / FPS * SR)) - WIN_S // 2
        wav = np.zeros((WIN_S, 2), np.float32)
        a, b = max(c, 0), min(c + WIN_S, len(V.audio))
        if b > a:
            wav[a - c:b - c] = V.audio[a:b] / 32768.0
        image = V.frames[k // V.step].astype(np.float32) / 127.5 - 1.0
        tis = list(V.at.get(k, []))
        if self.train:
            np.random.shuffle(tis)
        else:
            tis.sort(key=lambda ti: -(m['boxes'][m['off'][ti] + k - m['f0'][ti]][2] - m['boxes'][m['off'][ti] + k - m['f0'][ti]][0]))
        tis.sort(key=lambda ti: m['note'][ti] == 2)          # labelled faces first, unknown last
        tis = tis[:self.K]
        K = self.K; mouth = np.zeros((K, 1, VT, 88, 88), np.float32); fmask = np.zeros((K, VT), bool)
        fvalid = np.zeros(K, bool); box = np.zeros((K, 4), np.float32); flabel = np.full(K, -1, np.int64)
        Hm, Wm = self.hw; mp = np.zeros((Hm, Wm), np.int64); pk = np.zeros((Hm, Wm), np.int64)
        oy, ox = (np.random.randint(0, 9, 2) if self.train else (4, 4))       # DOLPHIN: random 88 crop in training
        for s, ti in enumerate(tis):
            f0, ln, off = m['f0'][ti], m['len'][ti], m['off'][ti]
            for j in range(VT):
                kk = k - VT // 2 + j
                if f0 <= kk < f0 + ln:
                    mouth[s, 0, j] = (V.mouth[off + kk - f0, oy:oy + 88, ox:ox + 88] / 255.0 - MEAN) / STD
                    fmask[s, j] = True
            r = off + k - f0; bx = m['boxes'][r]
            fvalid[s] = True; box[s] = np.clip(bx / [V.W, V.H, V.W, V.H], 0, 1)
            if m['note'][ti] != 2:
                flabel[s] = max(int(m['speaking'][r]), -1)
            if m['note'][ti] == 0 and m['speaking'][r] == 1:        # a speaking person (not the wearer's reflection)
                x1, y1, x2, y2 = (box[s] * [Wm, Hm, Wm, Hm]).astype(int)
                mp[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)] = 1
                cy, cx = min(int((box[s][1] + box[s][3]) / 2 * Hm), Hm - 1), min(int((box[s][0] + box[s][2]) / 2 * Wm), Wm - 1)
                mp[cy, cx] = 1; pk[cy, cx] = 1
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        return {'wav': t(wav.T), 'image': t(image.transpose(2, 0, 1)), 'mouth': t(mouth), 'fmask': t(fmask),
                'fvalid': t(fvalid), 'box': t(box), 'flabel': t(flabel), 'map': t(mp), 'peaks': t(pk),
                'wearer': torch.tensor(float(m['wearer'][k])), 'off': torch.tensor(float(m['offscreen'][k]))}
