"""One causal model for the whole perception block (12-18): avsl.perception's per-window fusion (attention over
[audio, speech, faces]) followed by causal attention over the past NP windows (6 s) of the same view, trained end to end.
Replaces perception + temporal (stage 1 + context). Looks only at the past: a window's tokens attend to the tokens of
the NP windows before it and to its own, never to later windows -> the online system (delay = half the 1.28 s feature
span). Every face token carries a lane id = its head track within the chunk (lane numbers drawn at random in training),
so the model knows which past face tokens are the same head.
Outputs per window: each face speaks / the wearer speaks / someone off-screen speaks / anyone speaks (the four of the
12-17 clean version); no direction head, no per-face lag evidence (--lage 1, 12-20: + avsl.perception's per-face lag
evidence = GCC-PHAT energy at the lag each face's box position implies, as in P7; ckpts without the arg load as lage 0).
Training items = chunks of TC consecutive windows of one view (chunk starts shifted by a random offset every epoch),
every window of the chunk supervised. Test / export = chunks overlapping by NP windows, outputs taken where the window
has its full past ("fresh"). Loss, selection, early stopping, lr: avsl.perception's (face BCE + cand BCE + speech BCE;
selection = mean over the val sources of face + cand BCE).
记什么: <out>/ckpt/best_ep*.pt + last.pt, log.jsonl, test_<src>.json, test.json (ckpt); export: avsl.perception's s1 layout
        (<out>/<src>_<split>_{f,a,s,fl,st,dr,sp,gref,fvalid,flabel,box,state,wearer,off}.npy, <src>_<split>_done.txt,
        test_<src>/per_sample_test.npz) so avsl.ident_link / avsl.memory / avsl.ego4d_eval read it unchanged (no temporal stage).
怎么用: python -m avsl.stream --mode train --out $R/percep/C2 --srcs egocom,easycom9,ego4d --device npu:0 [--smoke 10]
        python -m avsl.stream --mode export --ck $R/percep/C2/ckpt/best_epXX.pt --srcs egocom,easycom9,ego4d --splits val,test --out $R/s1x/C2_s1
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from . import joint_zhao as J, train_zhao as T
from .perception import Perception, speech_label, losses, K, D
from .zhao_data import NPAIR, LAGS

R = J.R; SRC = J.SRC
TC = int(os.environ.get('AVSL_TC', 64))        # windows per chunk (12.8 s)
NP = int(os.environ.get('AVSL_NP', 30))        # past windows a window may attend to (30 = 6 s)
STEP, NLANE = 5, 16
KEYS = ('gcc', 'faces', 'fvalid', 'box', 'speech', 'flabel', 'wearer', 'off', 'state', 'dir', 'cfg', 'w', 'flag')


class Chunks(Dataset):
    """TC consecutive windows of one view (avsl.joint_zhao.build samples are in frame order, one contiguous block per view)"""
    def __init__(self, src, split, train, speech, src_w=1.0):
        self.ds = J.build(src, split, train, speech, src_w=src_w); self.base = self.ds.ds.b; self.train, self.src = train, src
        vi = np.array([v for v, _ in self.base.index], np.int64); self.kk = np.array([k for _, k in self.base.index], np.int64)
        self.ranges = []
        for v in np.unique(vi):
            idx = np.where(vi == v)[0]; assert (np.diff(idx) == 1).all(), 'a view must be one contiguous block of samples'
            self.ranges.append((int(idx[0]), int(idx[-1]) + 1))
        self.set_epoch(0)

    def set_epoch(self, ep):
        """training: chunk starts = view start + random offset (per epoch) + n * TC, the piece before the offset is a short chunk;
        test / export: starts every TC - NP windows (overlap NP), the last chunk may be short"""
        rng = random.Random(1000 + ep); self.items = []
        for lo, hi in self.ranges:
            if self.train:
                o = rng.randrange(TC); s = lo
                if o > 0: self.items.append((lo, min(lo + o, hi), lo)); s = lo + o
                while s < hi: self.items.append((s, min(s + TC, hi), lo)); s += TC
            else:
                s = lo
                while True:
                    self.items.append((s, min(s + TC, hi), lo))
                    if s + TC >= hi: break
                    s += TC - NP

    def __len__(self): return len(self.items)

    def __getitem__(self, n):
        i0, i1, lo = self.items[n]; m = i1 - i0; out = {}
        ss = [self.ds[i] for i in range(i0, i1)]
        for key in KEYS:
            x = torch.stack([s[key] for s in ss])
            if m < TC:
                pad = torch.full((TC - m,) + tuple(x.shape[1:]), -1 if key in ('flabel', 'dir', 'flag') else 0, dtype=x.dtype); x = torch.cat([x, pad])
            out[key] = x
        base = self.base; tid = np.full((TC, K), -1, np.int64)                  # head track per slot -> lane within the chunk
        for j, i in enumerate(range(i0, i1)):
            v, k = base.index[i]; V = base.views[v]; mm = V.m
            for s, ti in enumerate(sorted(V.at.get(k, []), key=lambda t: (mm['note'][t] == 2, t))[:base.K]): tid[j, s] = ti
        u = list(dict.fromkeys(tid[tid >= 0].tolist()))                        # first-appearance order (deterministic at test)
        if self.train: random.shuffle(u)
        lane_of = {t: n_ % NLANE for n_, t in enumerate(u)}
        lane = np.zeros((TC, K), np.int64)
        for j, s in zip(*np.where(tid >= 0)): lane[j, s] = lane_of[int(tid[j, s])]
        kf = np.zeros(TC, np.int64); kf[:m] = self.kk[i0:i1]
        if m < TC: kf[m:] = kf[m - 1] + STEP * np.arange(1, TC - m + 1)
        valid = np.zeros(TC, bool); valid[:m] = True; fresh = valid.copy()
        if not self.train and i0 > lo: fresh[:NP] = False
        out.update(lane=torch.from_numpy(lane), k=torch.from_numpy(kf), valid=torch.from_numpy(valid), fresh=torch.from_numpy(fresh), i0=torch.tensor(i0))
        return out


class Block(nn.Module):
    """pre-LN transformer block with a boolean attention mask and an additive per-head bias"""
    def __init__(self, d, nhead):
        super().__init__(); self.h, self.dk = nhead, d // nhead
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, allowed, bias):                                        # x [B,L,d]; allowed [B,L,L] (query, key); bias [B,H,L,L]
        B, L, d = x.shape; q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dk).unbind(2)
        att = torch.einsum('bqhd,bkhd->bhqk', q, k).float() / self.dk ** 0.5 + bias.float()
        att = att.masked_fill(~allowed[:, None], -1e4).softmax(-1).to(v.dtype)
        x = x + self.o(torch.einsum('bhqk,bkhd->bqhd', att, v).reshape(B, L, d))
        return x + self.ff(self.n2(x))


class Stream(nn.Module):
    def __init__(self, speech=2560, nhead=4, nlayer=2, lage=0):
        super().__init__(); self.use_lage = bool(lage)
        self.p = Perception(1536, in_ch=NPAIR, ndir=0, speech=speech, ncfg=0, lage=lage, nspk=0); self.p.keep_tokens = True
        self.ttype, self.lane = nn.Embedding(3, D), nn.Embedding(NLANE, D)
        self.blocks = nn.ModuleList([Block(D, nhead) for _ in range(nlayer)])
        self.rel = nn.Parameter(torch.zeros(nlayer, nhead, NP + 1))           # bias per "how many windows back"
        self.face_head = nn.Sequential(nn.Linear(D * 3, D), nn.GELU(), nn.Linear(D, 1))
        self.cand_head, self.spk_head = nn.Linear(D * 2, 2), nn.Linear(D * 2, 1)
        for e in (self.ttype, self.lane): nn.init.normal_(e.weight, std=0.02)
        for mod in (self.blocks, self.face_head, self.cand_head, self.spk_head):
            for p in mod.parameters():
                if p.dim() > 1: nn.init.xavier_uniform_(p)

    def forward(self, b):
        B, Tn = b['gcc'].shape[:2]; fl = lambda x: x.reshape(B * Tn, *x.shape[2:])
        self.p(fl(b['gcc']), fl(b['faces']), fl(b['fvalid']), fl(b['box']), fl(b['speech']),
               flag=fl(b['flag']) if self.use_lage else None)                                    # per-window fusion
        tk = self.p.last; a = tk['a'].view(B, Tn, 1, D); s = tk['s'].view(B, Tn, 1, D); f = tk['f'].view(B, Tn, K, D)
        tok = torch.cat([a + self.ttype.weight[0], s + self.ttype.weight[1], f + self.ttype.weight[2] + self.lane(b['lane'])], 2)
        W = K + 2; L = Tn * W; x = tok.reshape(B, L, D)
        val = b['valid']; tv = torch.cat([val[:, :, None].expand(B, Tn, 2), b['fvalid'] & val[:, :, None]], 2).reshape(B, L)
        kf = b['k'][:, :, None].expand(B, Tn, W).reshape(B, L)
        dist = torch.div(kf[:, :, None] - kf[:, None, :], STEP, rounding_mode='floor')          # query window - key window
        allowed = ((dist >= 0) & (dist <= NP) & tv[:, None, :]) | torch.eye(L, dtype=torch.bool, device=x.device)[None]
        di = dist.clamp(0, NP)
        for l, blk in enumerate(self.blocks): x = blk(x, allowed, self.rel[l][:, di].permute(1, 0, 2, 3))
        x = x.view(B, Tn, W, D); ao, so, fo = x[:, :, 0], x[:, :, 1], x[:, :, 2:]
        fv = b['fvalid'].float()[..., None]; pooled = (fo * fv).sum(2) / fv.sum(2).clamp(min=1); o = torch.cat([ao, pooled], -1)
        face = self.face_head(torch.cat([fo, ao[:, :, None].expand(-1, -1, K, -1), so[:, :, None].expand(-1, -1, K, -1)], -1))[..., 0]
        return {'face': face, 'cand': self.cand_head(o), 'spk': self.spk_head(o)[..., 0], 'dir': None, 'tok': (ao, so, fo)}


def flat(out, b, mask):
    """[B, TC, ..] -> the windows selected by mask, in avsl.perception's batch layout"""
    bf = {k2: v[mask] for k2, v in b.items() if k2 in KEYS}
    return {'face': out['face'][mask], 'cand': out['cand'][mask], 'spk': out['spk'][mask], 'dir': None}, bf


def step(model, b, a):
    out = model(b); of, bf = flat(out, b, b['valid']); return losses(of, bf, a)


@torch.no_grad()
def evaluate(model, dl, dev, a, max_batches=0):
    model.eval(); n = 0; lf_tot = lc_tot = 0.0; fs, fy, cs, cy, ss, sy = [], [], [], [], [], []
    for bi, b in enumerate(dl):
        if max_batches and bi >= max_batches: break
        b = T.to(b, dev); out = model(b); mask = b['valid'] & b['fresh']; of, bf = flat(out, b, mask); m = int(mask.sum()); n += m
        lf_tot += float(T.face_bce(of['face'], bf)) * m; yc = torch.stack([bf['wearer'], bf['off']], 1).float()
        lc_tot += float(F.binary_cross_entropy_with_logits(of['cand'].float(), yc)) * m
        k2 = bf['fvalid'] & (bf['flabel'] >= 0)
        fs += torch.sigmoid(of['face'].float())[k2].cpu().tolist(); fy += bf['flabel'][k2].cpu().tolist()
        cs.append(torch.sigmoid(of['cand'].float()).cpu().numpy()); cy.append(yc.cpu().numpy())
        ss += torch.sigmoid(of['spk'].float()).cpu().tolist(); sy += speech_label(bf).cpu().tolist()
    model.train(); cs, cy = np.concatenate(cs), np.concatenate(cy)
    res = {'face_loss': lf_tot / max(n, 1), 'cand_loss': lc_tot / max(n, 1), 'samples': n, 'faces': len(fy)}
    res['sel_loss'] = res['loss'] = res['face_loss'] + res['cand_loss']
    res['face_AP'] = T.ap(fs, fy); res['wearer_AP'] = T.ap(cs[:, 0], cy[:, 0]); res['off_AP'] = T.ap(cs[:, 1], cy[:, 1])
    res['speech_AP'] = T.ap(ss, sy); res['speech_rate'] = round(float(np.mean(sy)), 4)
    return res


def make(a, ck=None):
    sd = torch.load(ck, map_location='cpu') if ck else None; ar = (sd.get('args') or {}) if sd else {}
    for name, have in (('lags', LAGS), ('tc', TC), ('np', NP)):
        if sd and ar.get(name, have) != have: raise RuntimeError(f'checkpoint {name}={ar.get(name)}, this process has {have}')
    lage = int(ar.get('lage', 0)) if sd else int(getattr(a, 'lage', 0))     # 12-20: travels with the checkpoint
    model = Stream(speech=2560 if a.speech else 0, nlayer=int(ar.get('nlayer', getattr(a, 'nlayer', 2))), lage=lage).to(a.device)
    if sd: model.load_state_dict(sd['model'])
    return model


def loader(sets, a, shuffle, g=None, workers=None):
    return DataLoader(ConcatDataset(sets) if isinstance(sets, list) else sets, a.bs, shuffle=shuffle, num_workers=a.workers if workers is None else workers, generator=g)


def train(a):
    srcs = a.srcs.split(','); dev = a.device; os.makedirs(a.out + '/ckpt', exist_ok=True); a.lags, a.tc, a.np = LAGS, TC, NP
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    model = make(a); g = torch.Generator(); g.manual_seed(a.seed)
    W = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in a.src_w.split(',') if kv}
    tr_sets = {s: Chunks(s, 'train', True, a.speech, src_w=W.get(s, 1.0)) for s in srcs}
    va = {s: loader(Chunks(s, 'val', False, a.speech), a, False, workers=a.workers // 2) for s in srcs if not SRC[s].get('noval')}
    assert va, 'no source with a held-out split: nothing to select on'
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    st = {'epoch': 0, 'best': [], 'best_loss': float('inf'), 'wait': 0}
    if a.resume and os.path.exists(a.out + '/ckpt/last.pt'):
        ck = torch.load(a.out + '/ckpt/last.pt', map_location='cpu'); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); st = ck['state']
    print(json.dumps({'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'train_windows': {s: len(d.base) for s, d in tr_sets.items()},
                      'train_chunks': {s: len(d) for s, d in tr_sets.items()}, 'val_chunks': {s: len(d.dataset) for s, d in va.items()},
                      'start_epoch': st['epoch'], 'args': vars(a)}), flush=True)
    if a.smoke:
        tr = loader(list(tr_sets.values()), a, True, g); it = iter(tr); ts = []
        for s in range(a.smoke):
            t0 = time.time(); b = T.to(next(it), dev); loss, parts = step(model, b, a)
            opt.zero_grad(); loss.backward(); opt.step(); float(loss); ts.append(time.time() - t0)
            print(f'step {s} loss {float(loss):.4f} {parts} {ts[-1]:.2f}s windows {int(b["valid"].sum())}', flush=True)
        rep = {'sec_per_step': round(float(np.median(ts[3:])), 3), 'steps_per_epoch': len(tr), 'est_min_per_epoch': round(len(tr) * float(np.median(ts[3:])) / 60, 1),
               'val_smoke': {s: evaluate(model, d, dev, a, max_batches=10) for s, d in va.items()}}
        json.dump(rep, open(a.out + '/smoke.json', 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True); return
    for ep in range(st['epoch'], a.epochs):
        for d in tr_sets.values(): d.set_epoch(ep)
        tr = loader(list(tr_sets.values()), a, True, g); t0 = time.time(); tot, n, pt = 0.0, 0, {}
        for s, b in enumerate(tr):
            b = T.to(b, dev); loss, parts = step(model, b, a); m = int(b['valid'].sum())
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * m; n += m
            for k2, v in parts.items(): pt[k2] = pt.get(k2, 0.0) + v * m
            if s % 250 == 0: print(f'ep {ep} step {s}/{len(tr)} loss {tot / n:.4f} {time.time() - t0:.0f}s', flush=True)
        per = {s: evaluate(model, d, dev, a) for s, d in va.items()}
        sel = float(np.mean([r['sel_loss'] for r in per.values()]))
        res = {'loss': sel, 'epoch': ep, 'train_loss': tot / n, 'train_parts': {k2: v / n for k2, v in pt.items()}, 'minutes': round((time.time() - t0) / 60, 1), 'val': per}
        improved = sel < st['best_loss'] - a.min_delta
        if sel < st['best_loss']: st['best_loss'] = sel
        st['wait'] = 0 if improved else st['wait'] + 1
        sd = {k2: v.detach().cpu() for k2, v in model.state_dict().items()}
        st['best'].append((sel, ep)); st['best'] = sorted(st['best'])[:3]
        if (sel, ep) in st['best']: torch.save({'model': sd, 'epoch': ep, 'val': res, 'args': vars(a)}, f"{a.out}/ckpt/best_ep{ep:02d}.pt")
        for f in os.listdir(a.out + '/ckpt'):
            if f.startswith('best_ep') and int(f[7:9]) not in [e for _, e in st['best']]: os.remove(f'{a.out}/ckpt/{f}')
        st['epoch'] = ep + 1; res['wait'] = st['wait']
        torch.save({'model': sd, 'opt': opt.state_dict(), 'state': st, 'args': vars(a)}, a.out + '/ckpt/last.pt')
        print('EPOCH', json.dumps(res), flush=True); open(a.out + '/log.jsonl', 'a').write(json.dumps(res) + '\n')
        if st['wait'] >= a.patience: print('EARLY_STOP', ep, flush=True); break
    ck = f"{a.out}/ckpt/best_ep{sorted(st['best'])[0][1]:02d}.pt"; model.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    for s in (a.test_srcs.split(',') if a.test_srcs else srcs):
        r = evaluate(model, loader(Chunks(s, 'test', False, a.speech), a, False), dev, a); r['ckpt'] = ck; r['trained_on'] = s in srcs
        json.dump(r, open(f'{a.out}/test_{s}.json', 'w'), indent=1); print('TEST', s, json.dumps({k2: r[k2] for k2 in ('face_AP', 'wearer_AP', 'off_AP', 'speech_AP')}), flush=True)
    json.dump({'ckpt': ck}, open(f'{a.out}/test.json', 'w'))


@torch.no_grad()
def export(a):
    """avsl.perception's export layout from the fresh windows of overlapping chunks (every sample exactly once)"""
    model = make(a, a.ck); model.eval(); os.makedirs(a.out, exist_ok=True)
    for src in a.srcs.split(','):
        for split in a.splits.split(','):
            if os.path.exists(f'{a.out}/{src}_{split}_done.txt'): continue
            ds = Chunks(src, split, False, a.speech); N = len(ds.base); t0 = time.time(); seen = np.zeros(N, bool)
            mm = lambda name, shape, dt: np.lib.format.open_memmap(f'{a.out}/{src}_{split}_{name}.npy', 'w+', dt, shape)
            A = {'f': mm('f', (N, K, D), np.float16), 'a': mm('a', (N, D), np.float16), 's': mm('s', (N, D), np.float16),
                 'fl': mm('fl', (N, K), np.float32), 'st': mm('st', (N, 2), np.float32), 'dr': mm('dr', (N, 0), np.float32),
                 'sp': mm('sp', (N,), np.float32), 'gref': mm('gref', (N,), np.float32),
                 'fvalid': mm('fvalid', (N, K), bool), 'flabel': mm('flabel', (N, K), np.int8), 'box': mm('box', (N, K, 4), np.float16),
                 'state': mm('state', (N,), np.int8), 'wearer': mm('wearer', (N,), np.int8), 'off': mm('off', (N,), np.int8)}
            for bi, b in enumerate(loader(ds, a, False)):
                bd = T.to(b, a.device); out = model(bd); ao, so, fo = out['tok']
                for n_ in range(len(b['i0'])):
                    msk = (b['valid'][n_] & b['fresh'][n_]).numpy(); rows = int(b['i0'][n_]) + np.where(msk)[0]
                    if not len(rows): continue
                    assert not seen[rows].any(); seen[rows] = True; mt = torch.from_numpy(msk).to(a.device)
                    A['f'][rows] = fo[n_][mt].half().cpu().numpy(); A['a'][rows] = ao[n_][mt].half().cpu().numpy(); A['s'][rows] = so[n_][mt].half().cpu().numpy()
                    A['fl'][rows] = out['face'][n_][mt].float().cpu().numpy(); A['st'][rows] = out['cand'][n_][mt].float().cpu().numpy()
                    A['sp'][rows] = out['spk'][n_][mt].float().cpu().numpy(); A['gref'][rows] = T.gcc_itd(bd['gcc'][n_][mt]).float().cpu().numpy()
                    A['fvalid'][rows] = b['fvalid'][n_][msk].numpy(); A['flabel'][rows] = b['flabel'][n_][msk].numpy().astype(np.int8)
                    A['box'][rows] = b['box'][n_][msk].numpy().astype(np.float16); A['state'][rows] = b['state'][n_][msk].numpy().astype(np.int8)
                    A['wearer'][rows] = b['wearer'][n_][msk].numpy().astype(np.int8); A['off'][rows] = b['off'][n_][msk].numpy().astype(np.int8)
                if bi % 50 == 0: print(f'{src} {split} {int(seen.sum())}/{N} {time.time() - t0:.0f}s', flush=True)
            assert seen.all(), (src, split, int((~seen).sum()), 'samples not covered')
            for v in A.values(): v.flush()
            if split == 'test':
                fv, fy, fl = np.asarray(A['fvalid']), np.asarray(A['flabel']), np.asarray(A['fl']); rows, slots = np.where(fv & (fy >= 0))
                os.makedirs(f'{a.out}/test_{src}', exist_ok=True); sc = 1 / (1 + np.exp(-fl[rows, slots]))
                np.savez(f'{a.out}/test_{src}/per_sample_test.npz', face_score=sc, face_score_map=sc, face_label=fy[rows, slots].astype(float),
                         face_sample=rows.astype(float), face_slot=slots, ckpt=a.ck)
            open(f'{a.out}/{src}_{split}_done.txt', 'w').write(f'{N} rows {time.time() - t0:.0f}s ck {a.ck}\n')
            print('EXPORT_DONE', src, split, N, round(time.time() - t0), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--mode', default='train', choices=['train', 'export']); a.add_argument('--device', default='npu:0')
    a.add_argument('--out', required=True); a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--test_srcs', default='')
    a.add_argument('--speech', type=int, default=1); a.add_argument('--nlayer', type=int, default=2)
    a.add_argument('--lage', type=int, default=0, help='12-20: 1 = per-face lag evidence (P7) in the per-window fusion')
    a.add_argument('--lam_cand', type=float, default=1.0); a.add_argument('--lam_dir', type=float, default=0.0); a.add_argument('--lam_spk', type=float, default=1.0)
    a.add_argument('--bs', type=int, default=8, help='chunks per step (x TC windows)'); a.add_argument('--lr', type=float, default=5e-5); a.add_argument('--wd', type=float, default=1e-5)
    a.add_argument('--epochs', type=int, default=50); a.add_argument('--patience', type=int, default=10); a.add_argument('--min_delta', type=float, default=0.001)
    a.add_argument('--seed', type=int, default=1234); a.add_argument('--workers', type=int, default=24); a.add_argument('--smoke', type=int, default=0)
    a.add_argument('--resume', action='store_true'); a.add_argument('--chdrop', type=float, default=0.0)
    a.add_argument('--ck', default=''); a.add_argument('--splits', default='val,test'); a.add_argument('--src_w', default='')
    a = a.parse_args()
    T.ARGS = argparse.Namespace(model='dolphin', face=1, lam=0.1, lam_face=1.0, aux=2)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    if a.mode == 'train': train(a)
    else: export(a)


if __name__ == '__main__':
    main()
