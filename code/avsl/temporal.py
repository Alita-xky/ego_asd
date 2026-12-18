"""Context rescoring (12-01 clean method: the second half of the perception block; was "stage 2" 11-29).
One model, three outputs per target window: the target face's speaking score (face rows), the wearer's and the
off-screen speaking scores (window rows, slot -1); --targets both trains the two kinds of rows together with a masked
BCE. The voice-prototype options (--spk/--ident/--gident) stay for the record but the clean method runs them off:
voices belong to the memory block (avsl.ident). Reads avsl.perception or s1_export exports (state_probs handles both).

Stage 1 (joint_zhao W3) judges each 1.25 s window on its own. Stage 2 re-judges one face of one window ("target")
from the window's stage-1 tokens (avsl.s1_export) plus the 2 * NC context windows on the 0.2 s grid around it (the
same head track followed over +-3 s, and the window-level audio / speech / state tokens of those windows), with
  - a small transformer over the 2 * NC + 1 window tokens (relative position embedding, absent windows masked);
  - identity memory: every context window carries a voice embedding (avsl.spk_feats, WavLM-SV, projected to a learned
    128-d identity space). Four soft prototypes are formed from the context: THIS face's voice (windows weighted by
    its stage-1 speaking probability), the OTHER visible faces' voice, the WEARER's voice (weighted by the stage-1
    wearer-state probability) and the OFF-SCREEN voice (off-screen-state probability). The target window's voice is
    compared with the four (cosine) and the similarities + prototype masses enter the final decision: a voice that
    matches this face's own prototype says "speaking", one that matches the wearer / off-screen / others says not.
Ablations: --ctx 0 (target token only), --spk 0 (no voice embedding anywhere), --ident 0 (voice in the tokens, no
prototypes). --fl_drop: stage-1 logits of the training set are over-confident (seen in training); the target's own
stage-1 logit is dropped at random so stage 2 does not just copy it.
Output per test source: <out>/test_<src>/per_sample_test.npz (face_score / face_label / face_sample in avsl.analyze
order) so ava_eval / ego4d_eval / avt_ap / hard_eval read it unchanged; face_AP in <out>/test_<src>.json.
12-17 (clean version): 4th output "anyone speaks" (label = any labelled face / wearer / off-screen speaks), stage-1 speech logit 'sp'
as an extra input (zeros for older exports), exported 'dr' may have width 0 (no direction head); AVSL_CAUSAL=1 = past-only
context (2 * NC windows before the target, target last) -> the streaming variant; checkpoints record causal / nout.
Checkpoints trained before 12-17 (3 outputs, no 'sp' input) cannot be loaded by this version.
记什么: <out>/log.jsonl, ckpt/best.pt, test_<src>.json, test_<src>/per_sample_test.npz; index cache <idx>/<src>_<split>_{vi,k,tid}.npy
怎么用: python -m avsl.temporal --s1 $R/s1x/J4E9_W3_s1 --srcs egocom,easycom9,ava,ego4d --test_srcs egocom,easycom9,ava,ego4d,avtrack --out <dir> --device npu:0
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import labels.common as LC
from . import zhao_data as ZD, train_zhao as T, joint_zhao as J

K, D, NC, STEP, DS = 8, 192, 15, 5, 512          # face slots, token dim, context windows per side, grid (frames), spk dim
NC = int(os.environ.get('AVSL_NC', NC))          # 12-02: context half-width in 0.2 s windows (15 = +-3 s); saved as args.nc
L = 2 * NC + 1
CAUSAL = int(os.environ.get('AVSL_CAUSAL', 0))    # 12-17: 1 = past-only context (the 2 * NC windows before the target), saved as args.causal
OFFS = list(range(-2 * NC, 1)) if CAUSAL else list(range(-NC, NC + 1))      # context offsets in grid steps, OFFS[TGT] = 0
TGT = L - 1 if CAUSAL else NC


def state_probs(st):
    """stage-1 window states -> [N, 2] probabilities (the wearer speaks, someone off-screen speaks): 4-way softmax
    logits (joint_zhao: nobody / wearer / visible / off-screen) or the 2 sigmoid logits of avsl.perception's cand head"""
    st = np.asarray(st, np.float32)
    if st.shape[1] == 2: return 1 / (1 + np.exp(-st))
    p = np.exp(st - st.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p[:, [1, 3]]


def index_arrays(src, split, out):
    """per sample: view id, frame, track id per slot (-1 = empty slot); cached as <out>/<src>_<split>_{vi,k,tid}.npy"""
    p = f'{out}/{src}_{split}_'
    if os.path.exists(p + 'tid.npy'):
        return np.load(p + 'vi.npy'), np.load(p + 'k.npy'), np.load(p + 'tid.npy')
    c = J.SRC[src]; LC.META, LC.EGO, T.META = c['meta'], c['root'], c['meta']
    base = ZD.EgoComZhao(T.split(split), train=False, K=c['K'], cache=c['cache'])
    N = len(base); vi = np.zeros(N, np.int32); kk = np.zeros(N, np.int32); tid = np.full((N, K), -1, np.int64)
    for i, (v, k) in enumerate(base.index):
        V = base.views[v]; m = V.m; vi[i] = v; kk[i] = k
        for s, ti in enumerate(sorted(V.at.get(k, []), key=lambda t: (m['note'][t] == 2, t))[:c['K']]):
            tid[i, s] = v * 1000000 + ti
    os.makedirs(out, exist_ok=True); np.save(p + 'vi.npy', vi); np.save(p + 'k.npy', kk); np.save(p + 'tid.npy', tid)
    return vi, kk, tid


class Ctx(Dataset):
    """targets = every labelled visible face of every sample of <src>/<split>; item = its 2 * NC + 1 context windows"""
    def __init__(self, src, split, s1, idx, targets='face', all_faces=False):
        self.src, self.split, self.mode = src, split, targets
        ld = lambda n: np.load(f'{s1}/{src}_{split}_{n}.npy', mmap_mode='r')
        self.f, self.a, self.s, self.fl, self.st, self.dr = ld('f'), ld('a'), ld('s'), ld('fl'), ld('st'), ld('dr')
        self.fvalid, self.flabel, self.box = ld('fvalid'), ld('flabel'), ld('box')
        self.wearer, self.off = ld('wearer'), ld('off')                       # 11-30 'win' targets: per-window states
        self.sp = ld('sp') if os.path.exists(f'{s1}/{src}_{split}_sp.npy') else None   # 12-17: stage-1 "anyone speaks" logit (zeros for older exports)
        self.spk = np.load(f"{J.SPK[src]}/{split}_spk.npy", mmap_mode='r')
        self.vi, self.k, self.tid = index_arrays(src, split, idx)
        N = len(self.vi); assert len(self.f) == N == len(self.spk), (src, split, len(self.f), N, len(self.spk))
        self.look = {}
        for i in np.lexsort((self.k, self.vi)):
            self.look.setdefault(int(self.vi[i]), {})[int(self.k[i])] = int(i)
        face_t = np.argwhere(np.asarray(self.fvalid) & ((np.asarray(self.flabel) >= 0) | all_faces))  # [M, 2] = (sample, slot); all_faces: unlabelled too (ego4d_det)
        win_t = np.stack([np.arange(N), np.full(N, -1)], 1)                                      # every window, slot -1
        self.targets = face_t if targets == 'face' else win_t if targets == 'win' else np.concatenate([face_t, win_t])
        self.global_protos(f'{idx}/{src}_{split}_gproto.npz')

    def global_protos(self, path):
        """whole-recording voice prototypes (11-29 evening: the +-3 s ones added nothing): per track the stage-1-prob-
        weighted sum of the voice embeddings of all its windows; per view the same over all faces, and the wearer- /
        off-screen-state-weighted sums. [.., :512] = sum, [.., 512] = mass. Cached."""
        if os.path.exists(path):
            z = np.load(path); self.trp = dict(zip(z['tk'].tolist(), z['tv'])); self.vwp = dict(zip(z['vk'].tolist(), z['vv'])); return
        N = len(self.vi); tr, vw = {}, {}
        for lo in range(0, N, 65536):
            hi = min(lo + 65536, N); sp = np.asarray(self.spk[lo:hi], np.float32)
            P = 1 / (1 + np.exp(-np.asarray(self.fl[lo:hi], np.float32))) * np.asarray(self.fvalid[lo:hi])
            stp = state_probs(self.st[lo:hi])
            vi = self.vi[lo:hi]; tid = self.tid[lo:hi]
            for v in np.unique(vi):
                m = vi == v; d = vw.setdefault(int(v), np.zeros((3, DS + 1)))          # rows: all faces / wearer / off-screen
                for r, wgt in ((1, stp[m, 0]), (2, stp[m, 1])):
                    d[r, :DS] += wgt @ sp[m]; d[r, DS] += wgt.sum()
            for s in range(tid.shape[1]):
                t = tid[:, s]
                for u in np.unique(t[t >= 0]):
                    m = t == u; d = tr.setdefault(int(u), np.zeros(DS + 1)); d[:DS] += P[m, s] @ sp[m]; d[DS] += P[m, s].sum()
                    vd = vw[int(u // 1000000)]; vd[0, :DS] += P[m, s] @ sp[m]; vd[0, DS] += P[m, s].sum()
        self.trp, self.vwp = tr, vw
        np.savez(path, tk=np.array(list(tr.keys())), tv=np.stack(list(tr.values())), vk=np.array(list(vw.keys())), vv=np.stack(list(vw.values())))

    def __len__(self):
        return len(self.targets)

    def ctx_index(self, i):
        v, k = int(self.vi[i]), int(self.k[i]); Lk = self.look[v]; out = np.full(L, -1, np.int64)
        for n_, j in enumerate(OFFS):
            kj = k + STEP * j
            for d in (0, 1, -1, 2, -2):                       # EasyCom test is on a 4-frame grid: nearest sample within 2 frames
                if kj + d in Lk: out[n_] = Lk[kj + d]; break
        out[TGT] = i
        return out

    def __getitem__(self, n):
        i, s = (int(x) for x in self.targets[n]); t = int(self.tid[i, s]) if s >= 0 else -1; ci = self.ctx_index(i)
        present = ci >= 0; ci2 = np.where(present, ci, i); rows = np.arange(L)
        tidc = self.tid[ci2]; same = (tidc == t) if t >= 0 else np.zeros_like(tidc, bool); slot = same.argmax(1); has = same.any(1) & present
        g = lambda arr: np.asarray(arr[ci2], np.float32)
        fc, flc, bxc = g(self.f)[rows, slot], g(self.fl)[rows, slot], g(self.box)[rows, slot]
        fc[~has] = 0; flc[~has] = 0; bxc[~has] = 0
        pf = 1 / (1 + np.exp(-g(self.fl))); pf[~np.asarray(self.fvalid[ci2])] = 0
        pf_self = pf[rows, slot] * has
        if t >= 0: pf[rows, slot] = 0
        pf_other = pf.max(1)
        stp = state_probs(np.asarray(self.st[ci2], np.float32))
        w = np.stack([pf_self, pf_other, stp[:, 0], stp[:, 1]], 1) * present[:, None]       # [L, 4] self / others / wearer / off
        pm = present[:, None].astype(np.float32)
        spc = (g(self.sp)[:, None] if self.sp is not None else np.zeros((L, 1), np.float32)) * pm
        x = {'f': fc, 'fl': flc[:, None], 'box': bxc, 'a': g(self.a) * pm, 's': g(self.s) * pm, 'spk': g(self.spk) * pm,
             'st': stp * pm, 'dr': g(self.dr) * pm, 'sp': spc, 'flag': np.stack([present, has], 1).astype(np.float32), 'w': w}
        x = {k2: torch.from_numpy(np.ascontiguousarray(v2, dtype=np.float32)) for k2, v2 in x.items()}
        x['present'] = torch.from_numpy(present)
        any_sp = float(self.wearer[i] == 1 or self.off[i] == 1 or bool((np.asarray(self.fvalid[i]) & (np.asarray(self.flabel[i]) == 1)).any()))
        x['y'] = torch.tensor([float(self.flabel[i, s]) if s >= 0 else -1.0, float(self.wearer[i]), float(self.off[i]), any_sp])   # -1 = no target; 12-17 4th = anyone speaks
        x['idx'] = torch.tensor(i); x['slot'] = torch.tensor(s)                 # ('s' is the speech token above)
        # whole-recording prototypes, the target window's own contribution removed from its track
        pi = float(1 / (1 + np.exp(-float(self.fl[i, s])))) if s >= 0 else 0.0; spi = np.asarray(self.spk[i], np.float32)
        d = self.trp[t] if t >= 0 else np.zeros(DS + 1); vd = self.vwp[int(self.vi[i])]
        S, M = d[:DS] - pi * spi, d[DS] - pi; Sa, Ma = vd[0, :DS] - d[:DS], vd[0, DS] - d[DS]
        gp = np.stack([S / (M + 1e-3), Sa / (Ma + 1e-3), vd[1, :DS] / (vd[1, DS] + 1e-3), vd[2, :DS] / (vd[2, DS] + 1e-3)])
        x['gp'] = torch.from_numpy(gp.astype(np.float32)); x['gm'] = torch.from_numpy(np.log1p(np.array([M, Ma, vd[1, DS], vd[2, DS]], np.float32).clip(min=0)))
        return x


class Temporal(nn.Module):
    def __init__(self, ctx=1, spk=1, ident=1, layers=2, d=D, fl_drop=0.3, gident=0, fl_drop_ctx=0.0, nout=3, ddr=K):
        super().__init__()                                              # ddr = width of the exported 'dr' (K bins, or 1 for --dir_mode reg)
        assert spk or not (ident or gident), 'identity memory needs the voice embedding'
        self.ctx_on, self.spk_on, self.ident_on, self.gident_on, self.fl_drop, self.fl_drop_ctx = ctx, spk, ident, gident, fl_drop, fl_drop_ctx
        self.nout = nout
        self.proj_spk = nn.Sequential(nn.LayerNorm(DS), nn.Linear(DS, 128))
        inp = D + 1 + 4 + D + D + 2 + ddr + 1 + 2 + (128 if spk else 0)        # 12-17: + 1 stage-1 speech logit
        self.inp = nn.Sequential(nn.Linear(inp, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(L, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, activation='gelu'), layers,
                                         enable_nested_tensor=False)       # the eval-mode nested-tensor fast path fails on the NPU
        self.head = nn.Sequential(nn.Linear(d + 1 + (8 if ident else 0) + (8 if gident else 0), d), nn.GELU(), nn.Linear(d, nout))

    def forward(self, x):
        fl = x['fl']
        if self.training and self.fl_drop > 0:                                 # drop the target's own stage-1 logit
            keep = (torch.rand(fl.shape[0], 1, 1, device=fl.device) > self.fl_drop).float()
            fl = torch.cat([fl[:, :TGT], fl[:, TGT:TGT + 1] * keep, fl[:, TGT + 1:]], 1)
        if self.training and self.fl_drop_ctx > 0:                           # 11-30: the context windows' stage-1 logits too
            keepc = (torch.rand(fl.shape[0], fl.shape[1], 1, device=fl.device) > self.fl_drop_ctx).float(); keepc[:, TGT] = 1
            fl = fl * keepc
        z = self.proj_spk(x['spk']) if self.spk_on else None
        parts = [x['f'], fl, x['box'], x['a'], x['s'], x['st'], x['dr'], x['sp'], x['flag']] + ([z] if self.spk_on else [])
        h = self.inp(torch.cat(parts, -1)) + self.pos.weight[None]
        pad = ~x['present']
        if not self.ctx_on:
            pad = torch.ones_like(pad); pad[:, TGT] = False
        o = self.enc(h, src_key_padding_mask=pad)[:, TGT]
        feats = [o, fl[:, TGT]]
        if self.ident_on:
            q = F.normalize(z[:, TGT], dim=-1); zc = F.normalize(z, dim=-1); w = x['w'].clone(); w[:, TGT] = 0
            protos = torch.einsum('blc,bld->bcd', w, zc) / (w.sum(1)[..., None] + 1e-3)
            sim = torch.einsum('bd,bcd->bc', q, F.normalize(protos, dim=-1)); mass = torch.log1p(w.sum(1))
            feats += [sim, mass]
        if self.gident_on:                                                     # whole-recording prototypes (Ctx.global_protos)
            q = F.normalize(z[:, TGT], dim=-1); gp = F.normalize(self.proj_spk(x['gp']), dim=-1)
            feats += [torch.einsum('bd,bcd->bc', q, gp), x['gm']]
        o = self.head(torch.cat(feats, -1))
        return o                                                               # [B, nout]: face / wearer / off-screen (/ anyone speaks, 12-17)


def to(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def scores(model, ds, dev, bs, workers):
    model.eval(); S = Y = SL = None; n = 0
    for b in DataLoader(ds, bs, num_workers=workers):
        o = torch.sigmoid(model(to(b, dev)).float()).cpu().numpy(); y = b['y'].numpy().astype(int); sl = b['slot'].numpy()
        if S is None: S = np.zeros((len(ds),) + o.shape[1:], np.float32); Y = np.zeros((len(ds),) + y.shape[1:], np.int64); SL = np.zeros(len(ds), np.int64)
        S[n:n + len(o)] = o; Y[n:n + len(o)] = y; SL[n:n + len(o)] = sl; n += len(o)
    model.train(); return S, Y, SL


def metrics(S, Y, SL):
    """face_AP over the face rows (slot >= 0), wearer_AP / off_AP over the window rows (slot -1), masked BCE over all"""
    f = (SL >= 0) & (Y[:, 0] >= 0); w = SL < 0; r = {}; rd = lambda x: None if x is None else round(x, 4)
    if f.any(): r['face_AP'] = rd(T.ap(S[f, 0], Y[f, 0]))
    if w.any(): r['wearer_AP'] = rd(T.ap(S[w, 1], Y[w, 1])); r['off_AP'] = rd(T.ap(S[w, 2], Y[w, 2]))
    if w.any() and S.shape[1] > 3: r['speech_AP'] = rd(T.ap(S[w, 3], Y[w, 3]))
    m = Y >= 0; p = np.clip(S[m], 1e-6, 1 - 1e-6); y = Y[m]
    r['bce'] = round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 5)
    return r


def ap_cols(S, Y):
    """AP per output column (face targets: one column)"""
    if S.ndim == 1: return round(T.ap(S, Y), 4)
    return [round(T.ap(S[:, c], Y[:, c]), 4) for c in range(S.shape[1])]


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--s1', required=True); a.add_argument('--idx', default=''); a.add_argument('--out', required=True)
    a.add_argument('--srcs', default='egocom,easycom9,ava,ego4d'); a.add_argument('--test_srcs', default='egocom,easycom9,ava,ego4d,avtrack')
    a.add_argument('--ctx', type=int, default=1); a.add_argument('--spk', type=int, default=1); a.add_argument('--ident', type=int, default=1)
    a.add_argument('--gident', type=int, default=0, help='1: whole-recording voice prototypes (self / others / wearer / off-screen)')
    a.add_argument('--layers', type=int, default=2); a.add_argument('--fl_drop', type=float, default=0.3)
    a.add_argument('--fl_drop_ctx', type=float, default=0.0, help='drop share of the context windows\' stage-1 logits in training')
    a.add_argument('--bs', type=int, default=256); a.add_argument('--lr', type=float, default=2e-4); a.add_argument('--wd', type=float, default=1e-5)
    a.add_argument('--epochs', type=int, default=12); a.add_argument('--patience', type=int, default=3); a.add_argument('--seed', type=int, default=1234)
    a.add_argument('--workers', type=int, default=8); a.add_argument('--device', default='npu:0'); a.add_argument('--smoke', type=int, default=0)
    a.add_argument('--max_train', type=int, default=0, help='random subset of training targets per epoch (0 = all)')
    a.add_argument('--test_only', type=int, default=0, help='1: no training, test --test_srcs with <out>/ckpt/best.pt (its own args)')
    a.add_argument('--all_faces', type=int, default=0, help='1: test rows for every visible face, labelled or not (ego4d_det)')
    a.add_argument('--targets', default='both', choices=['face', 'win', 'both'], help='rows: labelled faces / windows (wearer, off-screen) / both (12-01, one model, 3 outputs)')
    a = a.parse_args(); idx = a.idx or os.path.join(a.s1, 'idx'); os.makedirs(a.out + '/ckpt', exist_ok=True)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = a.device
    srcs = a.srcs.split(','); t0 = time.time()
    if a.test_only:
        ta = argparse.Namespace(**torch.load(a.out + '/ckpt/best.pt', map_location='cpu')['args'])
        if getattr(ta, 'nc', 15) != NC: raise RuntimeError(f'checkpoint trained with NC={ta.nc}; run with AVSL_NC={ta.nc}')
        srcs = ta.srcs.split(',')
        if getattr(ta, 'causal', 0) != CAUSAL: raise RuntimeError(f'checkpoint trained with causal={getattr(ta, "causal", 0)}; run with AVSL_CAUSAL={getattr(ta, "causal", 0)}')
        model = Temporal(ta.ctx, ta.spk, ta.ident, ta.layers, fl_drop=ta.fl_drop, gident=ta.gident, fl_drop_ctx=ta.fl_drop_ctx, nout=getattr(ta, 'nout', 4), ddr=getattr(ta, 'ddr', K)).to(dev)
    else: model = train_ctx(a, srcs, idx, dev)
    test_ctx(a, srcs, idx, dev, model)


def train_ctx(a, srcs, idx, dev):
    t0 = time.time()
    tr = {s: Ctx(s, 'train', a.s1, idx, a.targets) for s in srcs}
    va = {s: Ctx(s, 'val', a.s1, idx, a.targets) for s in srcs if not J.SRC[s].get('noval')}
    print(json.dumps({'train_targets': {s: len(d) for s, d in tr.items()}, 'val_targets': {s: len(d) for s, d in va.items()},
                      'index_seconds': round(time.time() - t0)}), flush=True)
    a.ddr = int(tr[srcs[0]].dr.shape[1])                              # saved with the args -> test_only rebuilds the same width
    a.nc = NC; a.causal = CAUSAL; a.nout = 4                           # 12-17: 4 outputs (face / wearer / off-screen / anyone speaks)
    model = Temporal(a.ctx, a.spk, a.ident, a.layers, fl_drop=a.fl_drop, gident=a.gident, fl_drop_ctx=a.fl_drop_ctx, nout=a.nout, ddr=a.ddr).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    full = ConcatDataset(list(tr.values())); g = torch.Generator(); g.manual_seed(a.seed)
    best, wait = float('inf'), 0
    for ep in range(a.epochs):
        sub = full
        if a.max_train and a.max_train < len(full):
            sub = torch.utils.data.Subset(full, torch.randperm(len(full), generator=g)[:a.max_train].tolist())
        dl = DataLoader(sub, a.bs, shuffle=True, num_workers=a.workers, generator=g, drop_last=True)
        t1 = time.time(); tot = n = 0
        for st, b in enumerate(dl):
            b = to(b, dev); o = model(b).float(); mk = b['y'] >= 0; loss = F.binary_cross_entropy_with_logits(o[mk], b['y'][mk])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b['y']); n += len(b['y'])
            if st % 500 == 0: print(f'ep {ep} step {st}/{len(dl)} loss {tot / n:.4f} {time.time() - t1:.0f}s', flush=True)
            if a.smoke and st + 1 >= a.smoke: break
        vres = {}
        for s, d in va.items():
            dsub = d if not a.smoke else torch.utils.data.Subset(d, range(0, len(d), max(1, len(d) // 2000)))
            S, Y, SL = scores(model, dsub, dev, 1024, a.workers); vres[s] = metrics(S, Y, SL)
        sel = float(np.mean([r['bce'] for r in vres.values()]))
        res = {'epoch': ep, 'train_loss': round(tot / max(n, 1), 5), 'loss': sel, 'val': vres, 'minutes': round((time.time() - t1) / 60, 1)}
        print('EPOCH', json.dumps(res), flush=True); open(a.out + '/log.jsonl', 'a').write(json.dumps(res) + '\n')
        if sel < best - 1e-4:
            best, wait = sel, 0; torch.save({'model': model.state_dict(), 'epoch': ep, 'args': vars(a)}, a.out + '/ckpt/best.pt')
        else:
            wait += 1
            if wait >= a.patience: print('EARLY_STOP', ep, flush=True); break
        if a.smoke: break
    return model


def test_ctx(a, srcs, idx, dev, model):
    model.load_state_dict(torch.load(a.out + '/ckpt/best.pt', map_location='cpu')['model'])
    for s in a.test_srcs.split(','):
        d = Ctx(s, 'test', a.s1, idx, a.targets, all_faces=bool(a.all_faces))
        if a.smoke: d = torch.utils.data.Subset(d, range(0, len(d), max(1, len(d) // 3000)))
        S, Y, SL = scores(model, d, dev, 1024, a.workers); base = d.dataset if a.smoke else d; sel_idx = np.array(d.indices) if a.smoke else np.arange(len(base))
        tg = base.targets[sel_idx]; os.makedirs(f'{a.out}/test_{s}', exist_ok=True); r = metrics(S, Y, SL); r['trained_on'] = s in srcs
        f = SL >= 0; w = SL < 0; ck = a.out + '/ckpt/best.pt'
        if f.any():                                                            # faces: avsl.analyze layout (ava_eval / ego4d_eval / hard_eval / ident)
            fl1 = 1 / (1 + np.exp(-np.asarray(base.fl)[tg[f, 0], tg[f, 1]]))
            np.savez(f'{a.out}/test_{s}/per_sample_test.npz', face_score=S[f, 0], face_label=Y[f, 0], face_sample=tg[f, 0].astype(float),
                     face_slot=tg[f, 1], face_score_s1=fl1, ckpt=ck)
            lf = Y[f, 0] >= 0; ap1 = T.ap(fl1[lf], Y[f, 0][lf]); r['face_AP_stage1'] = None if ap1 is None else round(ap1, 4); r['targets'] = int(f.sum())
        if w.any():                                                            # windows: wearer / off-screen scores in sample order (ident --win)
            s1p = state_probs(np.asarray(base.st)[tg[w, 0]])
            np.savez(f'{a.out}/test_{s}/win_test.npz', sample=tg[w, 0], score=S[w, 1:], label=Y[w, 1:], ckpt=ck)   # columns: wearer / off-screen (/ anyone speaks)
            r['wearer_AP_stage1'] = round(T.ap(s1p[:, 0], Y[w, 1]), 4); r['off_AP_stage1'] = round(T.ap(s1p[:, 1], Y[w, 2]), 4); r['windows'] = int(w.sum())
        json.dump(r, open(f'{a.out}/test_{s}.json', 'w'), indent=1); print('TEST', s, json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
