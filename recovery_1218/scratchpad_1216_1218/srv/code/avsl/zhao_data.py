"""EgoCom samples in the format of Zhao et al.'s EasyCom experiment (faithful reproduction, see avsl/train_zhao.py).

One sample = one camera view at one 25 fps frame k (every STEP-th frame of the prep cache; Zhao: every 20 fps frame):
  gcc     [1, 188, 48]  GCC-PHAT of the binaural pair (sig = right ear, ref = left ear, like Zhao's (n<m) pairs),
                        1.25 s centred on frame k, native 44.1 kHz audio, nfft 1024, hop = 6.67 ms (294 samples),
                        periodic Hann, centred reflect padding, 48 lags -> the same 188 x 48 grid as Zhao's 15 pairs
  image   [3, 224, 224] full frame squeezed to 224, scaled to [-1, 1] (Zhao: ViT image processor, mean = std = 0.5)
  gt      [90, 180]     Zhao's target grid laid over the image plane (cell = 8 px x 7.1 px of 720 x 1280): 1 inside a
                        radius-5-cell disc around each visible speaking person's face centre (Zhao: disc around the
                        speaker direction from motion capture on a 2-degree sphere; EgoCom has no motion capture, so
                        only speakers inside the image can be placed). Wearer and mirror reflections excluded.
  spk     [90, 180]     1 at the cell of each speaking person (Zhao's speaker_id_matrix), for the distance metric
  extras  wearer (wearer speaking), off (someone speaks outside the image), face boxes/labels for a face-level AP
怎么用: ds = EgoComZhao(conversation_ids, train=True); torch DataLoader(ds, batch_size=64, shuffle=True)
Direction experiment (11-23, --aux in train_zhao): every sample also carries
  state  0 nobody / 1 wearer / 2 someone visible / 3 only someone outside the image speaks (from the same labels as gt)
  dir    direction bin (DIRK bins of the interaural time difference over [-0.4, 0.4] ms) when another camera wearer S
         talks alone around frame k (labels/dircheck.py rows: S's own mic + transcript confirm it), else -1
  dvis   1 if that S is in the picture, 0 if outside, -1 without a direction label; itd = the ITD in ms (nan if none)
"""
import json, os
import numpy as np, torch, soundfile as sf
from torch.utils.data import Dataset
import labels.common as LC
from labels.common import conv_info

CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
FPS, GH, GW, RAD, LAGS, NFFT, WIN_S, VT = 25, 90, 180, 5, 48, 1024, 1.25, 32
LAGS = int(os.environ.get('AVSL_LAGS', LAGS))        # 12-02: 48 lags = +-0.54 ms at 44.1 kHz (+-65 deg); AVSL_LAGS=66 covers +-0.75 ms (the full +-90 deg)
DIRK, DIRMAX, DIRWIN = 8, 0.4, 12                    # direction bins, ITD range (ms), dircheck window (frames)
HEAD_R, C_MS = 0.0875, 343.0 / 1000                   # Woodworth head model (avsl.easycom_prep): radius m, sound speed m/ms
ITD_MAX = HEAD_R / C_MS * (np.pi / 2 + 1)             # ITD at 90 deg = 0.656 ms (the regression range of --dir_mode reg)
NB = int(os.environ.get('AVSL_NB', 48))                 # 12-04 direction GRID: NB multi-label bins over +-ITD_MAX ("someone speaks from here")
GRID_SIGMA = float(os.environ.get('AVSL_GRID_SIGMA', 1.0))   # soft target width in bins


def woodworth_ms(az_deg):
    """azimuth deg (+left; beyond +-90 folded to the front) -> Woodworth head-model ITD in ms"""
    az = np.asarray(az_deg, np.float64); az = np.where(np.abs(az) > 90, np.sign(az) * (180 - np.abs(az)), az); th = np.radians(az)
    return HEAD_R / C_MS * (th + np.sin(th))


def box_itd(cal, xnorm):
    """head-box centre x (fraction of the frame width) -> the ITD (ms) a speaker there produces, through the camera calibration
    json (avsl.ec_track_gt box2az.json: azimuth then Woodworth; labels_out/_qa/egocom_box2itd.json: measured ITD directly)"""
    t = np.arctan((xnorm * cal['width'] - cal['cx']) / cal['f'])
    if cal.get('space') == 'itd_ms': return float(cal['a'] * t + cal['b'])
    return float(woodworth_ms(cal['a'] * np.degrees(t) + cal['b']))


def grid_target(itds):
    """label ITDs (ms) of the speaking people -> soft multi-label grid [NB]: gaussian of GRID_SIGMA bins per source, max-combined"""
    g = np.zeros(NB, np.float32)
    for t in itds:
        b = (np.clip(t, -ITD_MAX, ITD_MAX) + ITD_MAX) / (2 * ITD_MAX) * NB - 0.5
        g = np.maximum(g, np.exp(-0.5 * ((np.arange(NB) - b) / GRID_SIGMA) ** 2).astype(np.float32))
    return g


def itd2deg(itd):
    """inverse Woodworth: |itd| = r/c (th + sin th) -> th in deg, sign kept, clipped to +-90"""
    itd = np.asarray(itd, np.float64); x = np.clip(np.abs(itd) / (HEAD_R / C_MS), 0, np.pi / 2 + 1); th = np.full_like(x, np.pi / 2)
    for _ in range(40): th = np.where(x < np.pi / 2 + 1, th - (th + np.sin(th) - x) / (1 + np.cos(th) + 1e-9), th)
    return np.degrees(np.clip(th, 0, np.pi / 2)) * np.sign(itd)
ARRAY = os.environ.get('AVSL_ARRAY', '')               # EasyCom: dir of <view>.wav with all 6 glasses mics -> Zhao's 15 pairs
PAIRS15 = [(4, 5)] + [(n, m) for n in range(6) for m in range(n + 1, 6) if (n, m) != (4, 5)]   # EasyCom 6-mic glasses array: Zhao's 15 pairs, ears first
PAIRS = PAIRS15 if ARRAY else [(0, 1)]
EC_ARRAY = os.environ.get('AVSL_EC_ARRAY', '') == '1'   # 12-04: per-source array (joint_zhao SRC 'array'): EasyCom gets 15 pairs, 2-ear sources pad with zeros
NPAIR = 15 if (ARRAY or EC_ARRAY) else len(PAIRS)     # GCC input channels; pair 0 is always the binaural (left, right) pair
GCC = os.environ.get('AVSL_GCC', '')                   # dir of precomputed inputs (avsl.gcc_cache): read instead of computing
ZERO_GCC = os.environ.get('AVSL_ZERO_GCC', '') == '1'  # probe: no direction input at all (film stereo is not head ITD)
CFG = int(os.environ.get('AVSL_CFG', 0))               # sensor configuration id (11-29): 0 mono, 1 stereo film, 2 binaural head-worn, 3 6-mic glasses array
SWAP_LR = os.environ.get('AVSL_SWAP_LR', '') == '1'    # 11-30: EasyCom's binaural wav is (right, left) relative to EgoCom's (raw GCC vs labels: EgoCom
                                                       # 66 % same side, EasyCom 13 %) -> swap so "binaural" means the same thing in every dataset
_ii, _jj = np.meshgrid(np.arange(GH), np.arange(GW), indexing='ij')


def stft(x, hop, win):
    x = np.pad(x, NFFT // 2, mode='reflect'); n = 1 + (len(x) - NFFT) // hop
    return np.fft.rfft(x[np.arange(NFFT)[None] + hop * np.arange(n)[:, None]] * win, axis=1)


def phat(Ss, Sr):
    cc = np.fft.irfft(np.exp(1j * np.angle(Ss * np.conj(Sr))), n=NFFT, axis=1)
    return np.concatenate([cc[:, -LAGS // 2:], cc[:, :LAGS // 2]], 1).astype(np.float32)     # [T, 48]


def gcc_phat(sig, ref, hop, win):
    return phat(stft(sig, hop, win), stft(ref, hop, win))


_CH = {}
def ch_stats(meta_dir):
    """META/ch_stats.json (avsl ch_stats.py, 11-30): per view dir (relative to the cache) channel correlation etc."""
    if meta_dir not in _CH:
        p = os.path.join(meta_dir, 'ch_stats.json'); _CH[meta_dir] = json.load(open(p)) if os.path.exists(p) else {}
    return _CH[meta_dir]


MONO_CORR = float(os.environ.get('AVSL_MONO_CORR', 0.999))   # a "binaural" recording whose channels correlate above this is mono in practice


class View:
    def __init__(self, d, wav):
        self.dir = d                                                  # AVA: no frames.npy (DOLPHIN models never read the image)
        meta_dir = getattr(LC, 'META', None) or os.environ.get('EGO_META', '')      # joint_zhao sets LC.META per source
        st = ch_stats(meta_dir).get(os.path.join(os.path.basename(os.path.dirname(d)), os.path.basename(d)), {})
        self.mono = bool(st) and (st['ch_corr'] > MONO_CORR or st['ch_identical'] > 0.9)   # 11-30: some EgoCom glasses recorded (near-)identical channels
        self.frames = np.load(d + '/frames.npy', mmap_mode='r') if os.path.exists(d + '/frames.npy') else None
        m = np.load(d + '/meta.npz'); self.m = {k: m[k] for k in m.files}
        self.n, self.step = int(self.m['n']), int(self.m['step'])
        self.W, self.H = max(int(self.m['W']), 1), max(int(self.m['H']), 1)
        self.wav = wav; info = sf.info(wav); self.sr, self.len = info.samplerate, info.frames
        self.samples = self.m.get('samples')                          # AVTrack: only the labelled frames are samples
        self.fi = None if self.samples is None else \
            {int(k): int(r) for k, r in zip(self.samples, self.m.get('frame_rows', range(len(self.samples))))}   # EasyCom dense test
        self.gcc = None
        if GCC:                                                       # rows of avsl.gcc_cache, keyed by frame
            c = os.path.basename(os.path.dirname(d)); self.gcc = np.load(f'{GCC}/{c}_gcc.npy', mmap_mode='r')
            self.gi = {int(k): i for i, k in enumerate(np.load(f'{GCC}/{c}_k.npy'))}
        self.at = {}; ks = set() if self.samples is None else {int(k) for k in self.samples}
        for ti, (f0, ln) in enumerate(zip(self.m['f0'], self.m['len'])):
            for k in range(f0, f0 + ln):
                if k % self.step == 0 or k in ks:                    # EasyCom dense test: samples off the step grid
                    self.at.setdefault(k, []).append(ti)


class EgoComZhao(Dataset):
    def __init__(self, convs, train=True, K=int(os.environ.get('AVSL_K', 4)), cache=CACHE, dirlab='', array=''):   # EasyCom: AVSL_K=6
        self.train, self.K = train, K
        self.array_dir = array or ARRAY; self.pairs = PAIRS15 if self.array_dir else [(0, 1)]        # 12-04 per-source array (6-mic wavs dir)
        self.views, self.index = [], []
        self.calib, self.azlab = None, None                  # 12-04 grid labels: camera calibration json / EasyCom azimuth rows (joint_zhao.build)
        dl = {}
        if dirlab:                                             # (conv, L) -> {frame: (itd_ms, S visible)}
            Z = np.load(dirlab)
            for c, L, kc, t, v in zip(Z['conv'], Z['L'], Z['frame'], Z['itd_ms'], Z['visible']):
                if np.isfinite(t):
                    d = dl.setdefault((str(c), int(L)), {})
                    for f in range(int(kc) - DIRWIN // 2, int(kc) + DIRWIN // 2):
                        d[f] = (float(t), int(v))
        for c in convs:
            ci = conv_info(c)                                  # wav path per view (incl. META/audio_swap.json fixes)
            for p in ci['cams']:
                d = os.path.join(cache, c, f'P{p}')
                if not os.path.exists(d + '/meta.npz'):
                    continue
                vi = len(self.views); V = View(d, f'{self.array_dir}/{c}.wav' if self.array_dir else ci['videos'][p]['wav']); V.dl = dl.get((c, p), {}); V.name = c; self.views.append(V)
                if V.samples is not None:
                    self.index += [(vi, int(k)) for k in V.samples]
                    continue
                for k in range(0, V.n, V.step):
                    if VT // 2 <= k <= V.n - VT // 2:
                        self.index.append((vi, k))

    def __len__(self):
        return len(self.index)

    def audio(self, V, k):
        if ZERO_GCC or getattr(self, 'zero_gcc', False) or V.mono:     # joint_zhao: per-dataset switch (AVA); mono recordings
            return np.zeros((NPAIR, 188, LAGS), np.float32)
        if getattr(V, 'gcc', None) is not None:
            return np.array(V.gcc[V.gi[k]])
        hop = int(round(V.sr / 150)); L = int(round(WIN_S * V.sr))       # 294 / 55125 at 44.1 kHz (Zhao: 320 / 60000 at 48 kHz)
        a = int(round((k + 0.5) / FPS * V.sr)) - L // 2
        nch = 6 if self.array_dir else 2
        x = np.zeros((L, nch), np.float32)
        lo, hi = max(a, 0), min(a + L, V.len)
        if hi > lo:
            y = sf.read(V.wav, start=lo, stop=hi, dtype='float32', always_2d=True)[0]
            x[lo - a:lo - a + len(y), :min(y.shape[1], nch)] = y[:, :nch]
            if y.shape[1] == 1: x[:, 1] = x[:, 0]
        if getattr(self, 'swap_lr', SWAP_LR):                               # joint_zhao: per-source (EasyCom)
            p = (4, 5) if self.array_dir else (0, 1); x[:, list(p)] = x[:, list(p[::-1])]
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)     # periodic Hann (librosa 'hann')
        S = [stft(x[:, c], hop, win) for c in range(nch)]
        g = np.stack([phat(S[m], S[n]) for n, m in self.pairs])           # [npairs, T, LAGS]; sig = higher channel (right ear)
        if len(self.pairs) < NPAIR: g = np.concatenate([g, np.zeros((NPAIR - len(self.pairs),) + g.shape[1:], np.float32)])   # 2-ear source in an array run
        return g

    def __getitem__(self, i):
        vi, k = self.index[i]; V = self.views[vi]; m = V.m
        image = np.zeros((224, 224, 3), np.float32) if V.frames is None else \
            V.frames[V.fi[k] if V.fi is not None else k // V.step].astype(np.float32) / 127.5 - 1.0
        gt = np.zeros((GH, GW), np.int64); spk = np.zeros((GH, GW), np.int64)
        tis = sorted(V.at.get(k, []), key=lambda ti: (m['note'][ti] == 2, ti))[:self.K]
        box = np.zeros((self.K, 4), np.float32); fvalid = np.zeros(self.K, bool); flabel = np.full(self.K, -1, np.int64)
        for s, ti in enumerate(tis):
            r = m['off'][ti] + k - m['f0'][ti]; bx = m['boxes'][r]
            box[s] = np.clip(bx / [V.W, V.H, V.W, V.H], 0, 1); fvalid[s] = True
            if m['note'][ti] != 2:
                flabel[s] = max(int(m['speaking'][r]), -1)
            if m['note'][ti] == 0 and m['speaking'][r] == 1:
                row = (bx[1] + bx[3]) / 2 / V.H * GH; col = (bx[0] + bx[2]) / 2 / V.W * GW
                gt[np.sqrt((row - _ii) ** 2 + (col - _jj) ** 2) <= RAD] = 1
                spk[min(max(int(row), 0), GH - 1), min(max(int(col), 0), GW - 1)] = 1
        wear, off = int(m['wearer'][k]) == 1, int(m['offscreen'][k]) == 1
        state = 2 if spk.any() else 1 if wear else 3 if off else 0
        itd, dvis = V.dl.get(k, (np.nan, -1)) if not V.mono else (np.nan, -1)     # no direction label without a direction cue
        # 12-04 direction grid: per-face expected lag (model lag index of the ITD a speaker at that face would produce) and the
        # multi-label target over ITD bins from every speaking non-wearer person; dmask 0 = incomplete window (not supervised)
        cal = self.calib; flag = np.full(self.K, -1.0, np.float32); itds = []; dmask = 0.0
        if cal is not None and not V.mono and not (ZERO_GCC or getattr(self, 'zero_gcc', False)):
            for s, ti in enumerate(tis):
                r = m['off'][ti] + k - m['f0'][ti]; e = box_itd(cal, float(box[s, 0] + box[s, 2]) / 2)
                flag[s] = LAGS // 2 - e * V.sr / 1000                      # train_zhao.gcc_itd: lag index i <-> itd = -(i - LAGS//2) / sr
                if m['note'][ti] == 0 and m['speaking'][r] == 1: itds.append(e)
            if self.azlab is not None:                                    # EasyCom: motion capture, all speaking participants (complete windows)
                rows = self.azlab.get((V.name, k))
                if rows is not None: itds = [float(woodworth_ms(x)) for x in rows]; dmask = 1.0
            else:                                                         # EgoCom: visible speakers from the box; off-screen from the single-talker label
                dmask = 1.0
                if off:
                    if np.isfinite(itd) and dvis == 0: itds.append(float(itd))
                    else: dmask = 0.0
        dgrid = grid_target(itds) if dmask else np.zeros(NB, np.float32)
        dbin = int(np.clip((itd + DIRMAX) / (2 * DIRMAX) * DIRK, 0, DIRK - 1)) if np.isfinite(itd) else -1
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        return {'gcc': t(self.audio(V, k)), 'image': t(image.transpose(2, 0, 1)), 'gt': t(gt), 'spk': t(spk),
                'box': t(box), 'fvalid': t(fvalid), 'flabel': t(flabel),
                'wearer': torch.tensor(float(m['wearer'][k])), 'off': torch.tensor(float(m['offscreen'][k])),
                'state': torch.tensor(state), 'dir': torch.tensor(dbin), 'dvis': torch.tensor(dvis), 'itd': torch.tensor(np.float32(itd)),
                'flag': t(flag), 'dgrid': t(dgrid), 'dmask': torch.tensor(np.float32(dmask)),
                'cfg': torch.tensor(0 if V.mono else int(getattr(self, 'cfg', CFG))), 'w': torch.tensor(np.float32(getattr(self, 'src_w', 1.0)))}
