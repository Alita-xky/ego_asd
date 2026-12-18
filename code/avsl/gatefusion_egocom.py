"""GateFusion (Wang et al., WACV'26; best published egocentric ASD, Ego4D 77.8 mAP) trained and tested on EgoCom.

GateFusion releases training code but no trained weights, so it is trained here on the EgoCom train split with its own
recipe (Orpheusown/GateFusion train.py): Whisper-large-v3 + AV-HuBERT-large (noise-pretrained, noise-finetuned 433 h)
encoders, both cut to their first 12 layers, gated decoder on layers 0,3,6,9, n_av_state 1280; inputs = 112 x 112 gray
face crops / 255 (TalkNet-style crop = asd_cache face112.npy) and 128-band Whisper log-mel of the clip's int16 mono audio
normalised to RMS 0.1; loss = CE(av) + 0.01 alignment + 0.1 positive-bias penalty; AdamW (decoder 1e-4, encoders 5e-5,
heads 1e-7, wd 1e-4), StepLR 3000 steps x 0.95, max 30000 steps, eval every 2500. Batches of 1500 frames as in the
original (15 segments x 100 frames). Changes: segments of 100 frames (4 s) cut from our face tracks instead of whole
Ego4D tracks; unlabelled frames (-1) ignored by the losses; model selection = AP on EgoCom val segments, stop after 3
evaluations without improvement. Test scoring: each track in equal windows of <= 250 frames (10 s).
记什么 (--out): train.log, log.jsonl, best.pt; test: $ASD_CACHE/<conv>/P<p>/score_gatefusion.npy (logit difference)
怎么用: python -m avsl.gatefusion_egocom --out $R/avsl_runs/gatefusion --device npu:0 [--smoke 20]
        python -m avsl.gatefusion_egocom --out $R/avsl_runs/gatefusion --device npu:0 --test [--part i --nparts n]
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2, yaml
from torch.utils.data import Dataset, DataLoader
from .asd_crops import ASD_CACHE, CACHE, split
from labels.common import MODELS, conv_info

GF = os.path.join(MODELS, 'GateFusion')
WDIR = os.path.join(MODELS, 'gatefusion')
T, BS, H = 100, 15, 112


def ap(score, y):
    score, y = np.asarray(score, float), np.asarray(y, int)
    if len(y) == 0 or y.sum() == 0: return None
    o = np.argsort(-score); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def gf_import():
    if GF not in sys.path: sys.path.insert(0, GF)
    os.chdir(GF)                                          # loader.mel_filters reads assets/mel_filters.npz
    import importlib, fairseq_imp                          # released repo bug: avhubert.get_activation_fn does
    G = importlib.import_module('fairseq_imp.gelu')        # 'from fairseq_imp import gelu, gelu_accurate' (idempotent)
    fairseq_imp.gelu, fairseq_imp.gelu_accurate = G.gelu, G.gelu_accurate
    from data.loader import log_mel_spectrogram, normalize
    return log_mel_spectrogram, normalize


def views(name, need='DONE'):
    out = []
    for c in split(name):
        for p in conv_info(c)['cams']:
            d = os.path.join(ASD_CACHE, c, f'P{p}')
            if os.path.exists(d + '/' + need):
                out.append((c, p, d, os.path.join(CACHE, c, f'P{p}')))
    return out


def clip_mel(wav, k0, n, logmel, normalize):
    a = np.asarray(wav[k0 * 640:(k0 + n) * 640]).astype(np.float64).mean(1)      # int16 scale, mono
    if len(a) < n * 640: a = np.pad(a, (0, n * 640 - len(a)))
    m = logmel(normalize(a).astype(np.float32), n_mels=128)                      # [128, 4n]
    return m[:, :4 * n]


class Segs(Dataset):
    def __init__(self, name, train):
        self.train, self.V, self.segs, self.cache = train, [], [], {}
        for c, p, d, s in views(name):
            m = np.load(s + '/meta.npz')
            lab = np.where(np.repeat(m['note'], m['len']) == 2, -1, m['speaking']).astype(np.int64)
            vi = len(self.V); self.V.append((d, s, m['off'].copy(), m['f0'].copy(), lab))
            for ti, ln in enumerate(m['len']):
                o = int(m['off'][ti])
                for st in range(0, int(ln) - T + 1, T // 2 if train else T):
                    if (lab[o + st:o + st + T] >= 0).any(): self.segs.append((vi, ti, st))
        self.fn = None

    def __len__(self):
        return len(self.segs)

    def __getitem__(self, i):
        if self.fn is None: self.fn = gf_import()
        vi, ti, st = self.segs[i]; d, s, off, f0, lab = self.V[vi]
        if vi not in self.cache:
            self.cache[vi] = (np.load(d + '/face112.npy', mmap_mode='r'), np.load(s + '/audio16k.npy', mmap_mode='r'))
        face, wav = self.cache[vi]; o = int(off[ti]) + st; k0 = int(f0[ti]) + st
        v = np.asarray(face[o:o + T]).astype(np.float32)
        if self.train:                                    # GateFusion's visual augmentation
            aug = random.choice(['orig', 'flip', 'crop', 'rotate'])
            if aug == 'flip': v = v[:, :, ::-1].copy()
            elif aug == 'crop':
                new = int(H * random.uniform(0.7, 1)); x, y = random.randint(0, H - new), random.randint(0, H - new)
                v = np.stack([cv2.resize(f[y:y + new, x:x + new], (H, H)) for f in v])
            elif aug == 'rotate':
                M = cv2.getRotationMatrix2D((H / 2, H / 2), random.uniform(-15, 15), 1)
                v = np.stack([cv2.warpAffine(f, M, (H, H)) for f in v])
        mel = clip_mel(wav, k0, T, *self.fn)
        return mel, torch.from_numpy(v / 255.0).float(), torch.from_numpy(lab[o:o + T].copy())


def build(init=True):
    gf_import()
    from omegaconf import OmegaConf
    from model.gatefusion import GateFusion, load_model
    from train import prune_model_layers
    cfg = OmegaConf.create(yaml.safe_load(open(os.path.join(GF, 'config', 'model.yaml'))))
    m = GateFusion(audio_config=cfg.audio_encoder, video_config=cfg.video_encoder, n_av_state=1280, select_layers=[0, 3, 6, 9])
    if init:
        m = load_model(m, os.path.join(WDIR, 'large_noise_pt_noise_ft_433h_only_weights.pt'), 'v')
        m = load_model(m, os.path.join(WDIR, 'large-v3.pt'), 'a')
    return prune_model_layers(m, list(range(12)), list(range(12)))


def alignment(av, a, v, labels):                      # GateFusion train.py Alignment
    with torch.no_grad(): t = F.softmax(av.detach(), dim=-1)
    ka = F.kl_div(F.log_softmax(a, -1), t, reduction='none').sum(1); kv = F.kl_div(F.log_softmax(v, -1), t, reduction='none').sum(1)
    pos = labels == 1
    return 0.5 * (ka[pos].mean() + kv[pos].mean()) if pos.any() else av.sum() * 0


def bias_penalty(v, labels):                          # GateFusion train.py positive_bias_penalty (ignores -1 frames)
    return (F.softmax(v, -1)[:, 1] * (labels == 0).float()).mean()


def run(model, mel, vid, dev):
    out, pv, pa = model(mel=mel.to(dev), video=vid.unsqueeze(1).to(dev))
    return out['logits'], pv, pa


def train(a):
    dev = a.device; os.makedirs(a.out, exist_ok=True)
    tr, va = Segs('train', True), Segs('val', False)
    print(json.dumps({'train_segs': len(tr), 'val_segs': len(va)}), flush=True)
    ctx = 'spawn'                                         # fork + torch.stft in workers deadlocked on the NPU box (11-25)
    tl = DataLoader(tr, BS, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, multiprocessing_context=ctx)
    vl = DataLoader(va, BS, num_workers=a.workers, persistent_workers=True, multiprocessing_context=ctx)
    model = build().to(dev)
    print('params_M', round(sum(p.numel() for p in model.parameters()) / 1e6, 1), flush=True)
    groups = [{'params': model.av_decoder.parameters(), 'lr': a.lr * 2}, {'params': model.audio_encoder.parameters(), 'lr': a.lr},
              {'params': model.video_encoder.parameters(), 'lr': a.lr}, {'params': model.vcls.parameters(), 'lr': 1e-7},
              {'params': model.acls.parameters(), 'lr': 1e-7}]
    opt = torch.optim.AdamW(groups, eps=1e-8, weight_decay=1e-4); sch = torch.optim.lr_scheduler.StepLR(opt, 3000, 0.95)
    log = open(a.out + '/log.jsonl', 'a'); best, wait, step, t0, tot = -1, 0, 0, time.time(), 0.0

    def evaluate():
        model.eval(); s, y = [], []
        with torch.no_grad():
            for i, (mel, vid, lab) in enumerate(vl):
                if a.smoke and i >= 3: break
                o = run(model, mel, vid, dev)[0].float().cpu().numpy(); s.append(o[:, 1] - o[:, 0]); y.append(lab.reshape(-1).numpy())
        model.train(); s, y = np.concatenate(s), np.concatenate(y); k = y >= 0
        return ap(s[k], y[k])

    model.train()
    while step < a.max_steps:
        for mel, vid, lab in tl:
            y = lab.reshape(-1).to(dev); av, pv, pa = run(model, mel, vid, dev)
            loss = F.cross_entropy(av, y, ignore_index=-1) + 0.01 * alignment(av, pv, pa, y) + 0.1 * bias_penalty(pv, y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1; tot += float(loss)
            if step % 100 == 0 or a.smoke:
                print(f'step {step} loss {tot / (100 if not a.smoke else 1):.4f} {time.time() - t0:.0f}s', flush=True); tot = 0.0
            if step % (a.eval_every if not a.smoke else a.smoke) == 0:
                vap = evaluate(); rec = {'step': step, 'val_AP': vap, 'sec': time.time() - t0}
                print('EVAL', json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
                if vap is not None and vap > best:
                    best, wait = vap, 0; torch.save(model.state_dict(), a.out + '/best.pt'); json.dump(rec, open(a.out + '/best.json', 'w'))
                else:
                    wait += 1
                if a.smoke or wait >= 3 or step >= a.max_steps:
                    print('TRAIN_DONE best val AP', best, flush=True); return
    print('TRAIN_DONE best val AP', best, flush=True)


@torch.no_grad()
def test(a):
    logmel, normalize = gf_import(); dev = a.device
    model = build(init=False); model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'), map_location='cpu'))
    model.to(dev).eval()
    for c, p, d, s in views(a.split)[a.part::a.nparts]:
        out = d + '/score_gatefusion.npy'
        if os.path.exists(out): continue
        t0 = time.time(); m = np.load(s + '/meta.npz'); face = np.load(d + '/face112.npy', mmap_mode='r')
        wav = np.load(s + '/audio16k.npy', mmap_mode='r'); sc = np.full(len(face), np.nan, np.float32)
        for o, f0, ln in zip(m['off'].astype(int), m['f0'].astype(int), m['len'].astype(int)):
            nw = math.ceil(ln / 250); e = np.linspace(0, ln, nw + 1).astype(int)
            for w in range(nw):
                j0, j1 = e[w], e[w + 1]; n = j1 - j0
                mel = torch.from_numpy(np.asarray(clip_mel(wav, f0 + j0, n, logmel, normalize)))[None].float()
                vid = torch.from_numpy(np.asarray(face[o + j0:o + j1]).astype(np.float32) / 255.0)[None]
                lo = run(model, mel, vid, dev)[0].float().cpu().numpy()[:n]
                sc[o + j0:o + j0 + len(lo)] = lo[:, 1] - lo[:, 0]
        np.save(out + '.tmp.npy', sc); os.replace(out + '.tmp.npy', out)
        print(f'{c} P{p} rows {len(sc)} {time.time() - t0:.0f}s', flush=True)
    print('TEST_DONE', flush=True)


def main():
    g = argparse.ArgumentParser()
    g.add_argument('--out', required=True); g.add_argument('--device', default='npu:0')
    g.add_argument('--lr', type=float, default=5e-5); g.add_argument('--max_steps', type=int, default=30000)
    g.add_argument('--eval_every', type=int, default=2500); g.add_argument('--workers', type=int, default=16)
    g.add_argument('--smoke', type=int, default=0); g.add_argument('--seed', type=int, default=42)
    g.add_argument('--test', action='store_true'); g.add_argument('--split', default='test')
    g.add_argument('--part', type=int, default=0); g.add_argument('--nparts', type=int, default=1); a = g.parse_args()
    a.out = os.path.abspath(a.out)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    (test if a.test else train)(a)


if __name__ == '__main__':
    main()
