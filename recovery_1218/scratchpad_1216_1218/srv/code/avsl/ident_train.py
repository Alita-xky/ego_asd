"""Learned voice identity space (11-30): a projection of the WavLM-SV window embedding (avsl.spk_feats, 2 s / 0.2 s grid)
trained to tell apart the PEOPLE OF THE SAME RECORDING, which is the question at test time (avsl.ident names an
off-screen voice among the people of this recording). The off-the-shelf vectors do that at chance on Ego4D (ident_diag).
Data: train-split windows with exactly one ground-truth speaker (ident_gt talk), label = (source, conversation, person);
EgoCom's three views of a part share persons and get one conversation. Batches = B windows of ONE conversation;
prototypical loss: each window is classified among the conversation's persons by cosine to the prototypes of the
other windows in the batch (leave-one-out), temperature tau. Validation: naming accuracy on val-split windows of
conversations with >= 2 persons (prototypes from the val windows, leave-one-out), raw embedding = the baseline.
记什么: <out>/proj.pt (state_dict + args, best val accuracy), <out>/log.jsonl; conv index cache <idx>/<src>_<split>_conv.npy
怎么用: python -m avsl.ident_train --srcs egocom,easycom9,ego4d --out $R/ident/proj1 --device npu:0
        then avsl.ident / avsl.ident_diag --proj $R/ident/proj1/proj.pt
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from . import joint_zhao as J
from .ident_gt import base_of, conv_cam
from .temporal import index_arrays

R = J.R; DS = 512


def conv_index(src, split, idx):
    """per sample: conversation id string (cached)"""
    p = f'{idx}/{src}_{split}_conv.npy'
    if os.path.exists(p): return np.load(p)
    vi, _, _ = index_arrays(src, split, idx); base = base_of(src, split)
    names = np.array([conv_cam(V)[0] for V in base.views]); out = names[vi]
    np.save(p, out); return out


class Proj(nn.Module):
    def __init__(self, d=128, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(DS), nn.Linear(DS, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x): return F.normalize(self.net(x), dim=-1)


def load_split(srcs, split, s1, idx):
    """solo-speaker windows: X [M, 512] fp16, cls [M] (global class id), conv [M] (global conv id), src [M]"""
    X, C, V, S, key, ckey = [], [], [], [], {}, {}
    for si, src in enumerate(srcs):
        spk = np.load(f'{J.SPK[src]}/{split}_spk.npy', mmap_mode='r'); g = np.load(f'{idx}/{src}_{split}_ident.npz'); cv = conv_index(src, split, idx)
        talk = g['talk']; solo = (talk >= 0).sum(1) == 1; pid = talk.max(1); rows = np.where(solo)[0]
        cls = np.array([key.setdefault((src, str(cv[i]), int(pid[i])), len(key)) for i in rows], np.int64)
        conv = np.array([ckey.setdefault((src, str(cv[i])), len(ckey)) for i in rows], np.int64)
        X.append(np.asarray(spk[rows], np.float16)); C.append(cls); V.append(conv); S.append(np.full(len(rows), si))
    return np.concatenate(X), np.concatenate(C), np.concatenate(V), np.concatenate(S)


def proto_logits(z, c, tau):
    """leave-one-out prototype cosine logits over the classes present in the batch; rows whose class has 1 member dropped"""
    cls, inv = torch.unique(c, return_inverse=True); n = cls.numel()
    oh = F.one_hot(inv, n).float(); sums = oh.t() @ z; cnt = oh.sum(0)
    P = sums[None] - oh[:, :, None] * z[:, None, :]                 # [B, n, d]: class sums without the row itself
    N = cnt[None] - oh                                               # [B, n]
    P = F.normalize(P / N.clamp(min=1)[..., None], dim=-1)
    logit = torch.einsum('bd,bnd->bn', z, P) / tau; logit = logit.masked_fill(N < 1, -1e4)
    ok = N[torch.arange(len(c)), inv] >= 1
    return logit[ok], inv[ok]


@torch.no_grad()
def val_acc(model, X, C, V, S, dev, srcs, bs=8192):
    """naming accuracy on val: within each conversation, leave-one-out prototypes over ALL its windows; conversations with 1 person skipped"""
    model.eval(); Z = torch.cat([model(torch.from_numpy(np.asarray(X[i:i + bs], np.float32)).to(dev)).cpu() for i in range(0, len(X), bs)])
    res = {}
    for si, src in enumerate(srcs):
        ok = n = 0
        for v in np.unique(V[S == si]):
            m = np.where(V == v)[0]; c = torch.from_numpy(C[m]); z = Z[m]
            if len(torch.unique(c)) < 2: continue
            lg, inv = proto_logits(z, c, 1.0); ok += int((lg.argmax(1) == inv).sum()); n += len(inv)
        res[src] = round(ok / max(n, 1), 4)
    model.train(); return res


def raw_model():
    class Raw(nn.Module):
        def forward(self, x): return F.normalize(x, dim=-1)
    return Raw()


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--s1', default=f'{R}/s1x/J4E9_W3_s1'); a.add_argument('--idx', default='')
    a.add_argument('--out', required=True); a.add_argument('--device', default='npu:0'); a.add_argument('--bs', type=int, default=256)
    a.add_argument('--tau', type=float, default=0.1); a.add_argument('--lr', type=float, default=1e-3); a.add_argument('--epochs', type=int, default=30)
    a.add_argument('--steps', type=int, default=400, help='batches (conversations) per epoch'); a.add_argument('--d', type=int, default=128)
    a.add_argument('--seed', type=int, default=1234); a.add_argument('--patience', type=int, default=5)
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'; os.makedirs(a.out, exist_ok=True); srcs = a.srcs.split(',')
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = a.device
    t0 = time.time(); Xt, Ct, Vt, St = load_split(srcs, 'train', a.s1, idx); Xv, Cv, Vv, Sv = load_split(srcs, 'val', a.s1, idx)
    convs = [np.where(Vt == v)[0] for v in np.unique(Vt)]; convs = [m for m in convs if len(np.unique(Ct[m])) >= 2 and len(m) >= 32]
    info = {'train_windows': int(len(Xt)), 'train_classes': int(len(np.unique(Ct))), 'train_convs': len(convs), 'val_windows': int(len(Xv)), 'load_s': round(time.time() - t0)}
    base = val_acc(raw_model(), Xv, Cv, Vv, Sv, 'cpu', srcs); info['val_raw'] = base; print(json.dumps(info), flush=True)
    open(a.out + '/log.jsonl', 'a').write(json.dumps(info) + '\n')
    model = Proj(a.d).to(dev); opt = torch.optim.Adam(model.parameters(), lr=a.lr); best, wait = -1, 0
    wts = np.array([len(m) for m in convs], float); wts /= wts.sum()
    for ep in range(a.epochs):
        tot = n = 0; t1 = time.time()
        for st in range(a.steps):
            m = convs[np.random.choice(len(convs), p=wts)]; sel = np.random.choice(m, min(a.bs, len(m)), replace=False)
            x = torch.from_numpy(np.asarray(Xt[sel], np.float32)).to(dev); c = torch.from_numpy(Ct[sel]).to(dev)
            lg, inv = proto_logits(model(x), c, a.tau)
            if len(inv) == 0: continue
            loss = F.cross_entropy(lg, inv); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); n += 1
        va = val_acc(model, Xv, Cv, Vv, Sv, dev, srcs); sel_ = float(np.mean(list(va.values())))
        r = {'epoch': ep, 'loss': round(tot / max(n, 1), 4), 'val': va, 'sel': round(sel_, 4), 'minutes': round((time.time() - t1) / 60, 1)}
        print('EPOCH', json.dumps(r), flush=True); open(a.out + '/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if sel_ > best + 1e-4:
            best, wait = sel_, 0; torch.save({'model': model.state_dict(), 'args': vars(a), 'epoch': ep, 'val': va}, a.out + '/proj.pt')
        else:
            wait += 1
            if wait >= a.patience: print('EARLY_STOP', ep, flush=True); break
    print('BEST', best, flush=True)


def load_proj(path):
    """numpy transform spk [N, 512] -> [N, d] unit vectors (for avsl.ident / ident_diag --proj)"""
    ck = torch.load(path, map_location='cpu'); m = Proj(ck['args']['d']); m.load_state_dict(ck['model']); m.eval()
    def f(x):
        with torch.no_grad():
            return torch.cat([m(torch.from_numpy(np.asarray(x[i:i + 65536], np.float32))) for i in range(0, len(x), 65536)]).numpy()
    return f


if __name__ == '__main__':
    main()
