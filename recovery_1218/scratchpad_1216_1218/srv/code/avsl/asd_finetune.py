"""Fine-tune an off-the-shelf ASD model (Light-ASD / TalkNet) on our train splits: the fair baseline.
--sources egocom,easycom9,ego4d (12-01) trains on the union of the train splits, model selection on the pooled val
segments of the sources that have a val split (EasyCom9 has none); default egocom = the 11-2x EgoCom-only runs.

Training follows Light-ASD's own recipe where it applies: loss = lossAV + 0.5 * lossV (BCE on softmax / r, r = 1.3 -
0.02 * (epoch - 1)), Adam, StepLR 0.95 per epoch, augmentation orig / flip / crop. Changes: segments of T = 50 frames
(2 s) cut from our face tracks (stride 25) instead of whole AVA tracks; frames without a label (unknown identity, -1)
are masked out of the loss; start from pretrain_AVA_CVPR.model with lr 1e-4. Model selection: AP on non-overlapping
val segments after every epoch, patience 3.
记什么 (--out): train.log, log.jsonl, best.model (Light-ASD key format: model.*, lossAV.FC.*, lossV.FC.*).
怎么用: python -m avsl.asd_finetune --out $R/avsl_runs/lightasd_ft --device npu:0
        then: python -m avsl.asd_infer --name lightasd_ft --weights $R/avsl_runs/lightasd_ft/best.model
        TalkNet: --arch talknet --init <talknet_*.model> --lr 1e-5 (a tenth of TalkNet's own lr, as 1e-4 is for Light-ASD)
"""
import argparse, csv, glob, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F, cv2
from torch.utils.data import Dataset, DataLoader
from labels.common import MODELS

T = 50
R = os.environ.get('EGO_R', '/home/ma-user/modelarts/user-job-dir/ego_asd')
SRC = {'egocom': (f'{R}/avsl_cache', f'{R}/asd_cache', f'{R}/meta'),            # (avsl cache, asd cache, meta) per source
       'easycom9': (f'{R}/ec/avsl_cache', f'{R}/ec/asd_cache', f'{R}/ec/meta9'),
       'ego4d': (f'{R}/ego4d/avsl_cache', f'{R}/ego4d/asd_cache', f'{R}/ego4d/meta')}


def ap(score, y):           # same as train_zhao.ap (not imported: train_zhao puts Zhao's 'model' package on sys.path)
    score, y = np.asarray(score, float), np.asarray(y, int)
    if len(y) == 0 or y.sum() == 0: return None
    o = np.argsort(-score); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


class Segs(Dataset):
    def __init__(self, name, train, sources=('egocom',)):
        self.train, self.views, self.segs, self.per_src = train, [], [], {}
        for src in sources:
            cache, asd, meta = SRC[src]; n0 = len(self.segs)
            rows = list(csv.DictReader(open(os.path.join(meta, 'video_info.csv'))))
            for c in sorted({r['conversation_id'] for r in rows if r[name] == 'True'}):
                for d in sorted(glob.glob(os.path.join(asd, c, 'P*'))):
                    if not os.path.exists(d + '/DONE'): continue
                    m = np.load(os.path.join(cache, c, os.path.basename(d), 'meta.npz'))
                    lab = np.where(np.repeat(m['note'], m['len']) == 2, -1, m['speaking']).astype(np.int64)
                    vi = len(self.views); self.views.append((d, m['off'].copy(), m['f0'].copy(), lab))
                    for ti, ln in enumerate(m['len']):
                        o = int(m['off'][ti])
                        for s in range(0, int(ln) - T + 1, T // 2 if train else T):
                            if (lab[o + s:o + s + T] >= 0).any():
                                self.segs.append((vi, ti, s))
            self.per_src[src] = len(self.segs) - n0
        self.cache = {}

    def __len__(self):
        return len(self.segs)

    def arr(self, vi):
        if vi not in self.cache:
            d = self.views[vi][0]
            self.cache[vi] = (np.load(d + '/face112.npy', mmap_mode='r'), np.load(d + '/mfcc.npy', mmap_mode='r'))
        return self.cache[vi]

    def __getitem__(self, i):
        vi, ti, s = self.segs[i]; d, off, f0, lab = self.views[vi]; face, mf = self.arr(vi)
        o = int(off[ti]) + s; k0 = int(f0[ti]) + s
        v = np.asarray(face[o:o + T]).astype(np.float32)
        a = np.zeros((4 * T, 13), np.float32); x = np.asarray(mf[4 * k0: 4 * (k0 + T)]); a[:len(x)] = x
        if self.train:
            aug = random.choice(['orig', 'flip', 'crop'])
            if aug == 'flip':
                v = v[:, :, ::-1].copy()
            elif aug == 'crop':
                cs = int(112 * random.uniform(0.7, 1.0)); y0, x0 = random.randint(0, 112 - cs), random.randint(0, 112 - cs)
                v = np.stack([cv2.resize(f[y0:y0 + cs, x0:x0 + cs], (112, 112)) for f in v])
        return torch.from_numpy(a), torch.from_numpy(v), torch.from_numpy(lab[o:o + T].copy())


def load(weights, arch):
    """-> model, heads (ModuleDict of the 2-way FC layers that the original loss modules own)."""
    sd = torch.load(weights, map_location='cpu')
    if arch == 'talknet':
        sys.path.insert(0, os.path.join(MODELS, 'TalkNet-ASD'))
        from model.talkNetModel import talkNetModel
        m = talkNetModel(); dims = {'lossAV': 256, 'lossA': 128, 'lossV': 128}
    else:
        sys.path.insert(0, glob.glob(os.path.join(MODELS, 'Light-ASD*'))[0])
        from model.Model import ASD_Model
        m = ASD_Model(); dims = {'lossAV': 128, 'lossV': 128}
    m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('model.')})
    heads = torch.nn.ModuleDict()
    for k, d in dims.items():
        h = torch.nn.Linear(d, 2)
        if f'{k}.FC.weight' in sd: h.load_state_dict({'weight': sd[f'{k}.FC.weight'], 'bias': sd[f'{k}.FC.bias']})
        heads[k] = h
    return m, heads


def forward(m, heads, a, v, dev, arch):
    ea, ev = m.forward_audio_frontend(a.to(dev)), m.forward_visual_frontend(v.to(dev))
    if arch == 'talknet':
        ea, ev = m.forward_cross_attention(ea, ev)
        return {'lossAV': heads['lossAV'](m.forward_audio_visual_backend(ea, ev)),
                'lossA': heads['lossA'](m.forward_audio_backend(ea)), 'lossV': heads['lossV'](m.forward_visual_backend(ev))}
    if dev.startswith('npu'):                  # GRU cannot be built on Ascend: backend on CPU (autograd crosses devices)
        ea, ev = ea.float().cpu(), ev.float().cpu()
    return {'lossAV': heads['lossAV'](m.forward_audio_visual_backend(ea, ev)), 'lossV': heads['lossV'](m.forward_visual_backend(ev))}


def masked_bce(logits, y, r):
    p = F.softmax(logits / r, -1)[:, 1]; k = y >= 0
    return F.binary_cross_entropy(p[k], y[k].float()) if k.any() else logits.sum() * 0


def total_loss(o, y, r, arch):
    """Light-ASD: lossAV + 0.5 lossV (BCE on softmax / r); TalkNet: CE(AV) + 0.4 CE(A) + 0.4 CE(V). -1 frames ignored."""
    if arch == 'talknet':
        y = y.to(o['lossAV'].device)
        return sum(w * F.cross_entropy(o[k], y, ignore_index=-1) for k, w in (('lossAV', 1.0), ('lossA', 0.4), ('lossV', 0.4)))
    return masked_bce(o['lossAV'], y, r) + 0.5 * masked_bce(o['lossV'], y, r)


def main():
    g = argparse.ArgumentParser()
    g.add_argument('--out', required=True); g.add_argument('--device', default='npu:0')
    g.add_argument('--init', default=os.path.join(MODELS, 'Light-ASD-main', 'weight', 'pretrain_AVA_CVPR.model'))
    g.add_argument('--lr', type=float, default=1e-4); g.add_argument('--epochs', type=int, default=15)
    g.add_argument('--bs', type=int, default=32); g.add_argument('--workers', type=int, default=16)
    g.add_argument('--patience', type=int, default=3); g.add_argument('--seed', type=int, default=1234)
    g.add_argument('--arch', default='lightasd', choices=['lightasd', 'talknet']); g.add_argument('--sources', default='egocom')
    g.add_argument('--val_sources', default='', help='sources whose val split selects the model (default: --sources; EasyCom9 val overlaps its train)'); a = g.parse_args()
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    m, heads = load(a.init, a.arch); m.to(a.device)
    if a.arch == 'talknet': heads.to(a.device)
    elif a.device.startswith('npu'): m.GRU.cpu()
    srcs = a.sources.split(','); tr, va = Segs('train', True, srcs), Segs('val', False, (a.val_sources or a.sources).split(','))
    print(json.dumps({'train_segs': len(tr), 'val_segs': len(va), 'train_per_src': tr.per_src, 'val_per_src': va.per_src}), flush=True)
    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True)
    vl = DataLoader(va, 64, num_workers=a.workers, persistent_workers=True)
    params = list(m.parameters()) + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=a.lr); sch = torch.optim.lr_scheduler.StepLR(opt, 1, 0.95)
    best, wait, log = -1, 0, open(a.out + '/log.jsonl', 'a')

    def val_ap():
        m.eval(); s, y = [], []
        with torch.no_grad():
            for au, v, lab in vl:
                o = forward(m, heads, au, v, a.device, a.arch)['lossAV'].float().cpu().numpy()
                s.append(o[:, 1] - o[:, 0]); y.append(lab.reshape(-1).numpy())
        m.train(); s, y = np.concatenate(s), np.concatenate(y); k = y >= 0
        return ap(s[k], y[k])

    ap0 = val_ap(); print(json.dumps({'epoch': 0, 'val_AP': ap0}), flush=True)
    for ep in range(1, a.epochs + 1):
        r = 1.3 - 0.02 * (ep - 1); t0 = time.time(); tot, n = 0.0, 0
        for i, (au, v, lab) in enumerate(tl):
            loss = total_loss(forward(m, heads, au, v, a.device, a.arch), lab.reshape(-1), r, a.arch)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); n += 1
            if i % 500 == 0: print(f'ep {ep} step {i}/{len(tl)} loss {tot / n:.4f} {time.time() - t0:.0f}s', flush=True)
        sch.step(); vap = val_ap()
        rec = {'epoch': ep, 'train_loss': tot / max(n, 1), 'val_AP': vap, 'sec': time.time() - t0}
        print('EPOCH', json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
        if vap > best:
            best, wait = vap, 0
            sd = {'model.' + k: v.cpu() for k, v in m.state_dict().items()}
            for hk, h in heads.items():
                sd.update({f'{hk}.FC.' + k: v.cpu() for k, v in h.state_dict().items()})
            torch.save(sd, a.out + '/best.model'); json.dump(rec, open(a.out + '/best.json', 'w'))
        else:
            wait += 1
            if wait >= a.patience: print('EARLY_STOP', ep, flush=True); break
    print('FT_DONE best val AP', best, flush=True)


if __name__ == '__main__':
    main()
