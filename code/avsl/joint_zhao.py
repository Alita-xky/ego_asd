"""One model for all (11-27): EgoCom + EasyCom (2 ear mics, 7-session split) + AVA trained together.

Recipe = the single-dataset W3 / G3 runs (train_zhao: bs 64, Adam 5e-5 wd 1e-5, max 50 epochs, early stop patience 10
min_delta 0.001, --model dolphin --fdims 0:1536 --face 1 --lam 0.1 --aux 2). The only change is the data:
  - every source keeps exactly the inputs of its own single-dataset run: EgoCom / EasyCom binaural GCC-PHAT + their
    direction labels; AVA direction input zeroed (film stereo is not a head-worn ear pair), no direction labels;
  - face slots padded to 8 (EgoCom features have 4 slots, EasyCom 5, AVA 8; padded slots are invalid);
  - one epoch = every training sample of the three sources once (natural sizes, no re-weighting);
  - selection = mean of the three per-source held-out selection losses (each source counts the same).
After training: <out>/test_<src>.json = train_zhao.evaluate on that source's test split with the best checkpoint.
AVA official mAP / AVTrack AP: avsl.analyze with that dataset's env + --ck <best>, then ava_eval / avt_ap (joint.sh).
记什么: <out>/log.jsonl (per epoch: loss = selection value, per-source losses), ckpt/, test_<src>.json
怎么用: python -m avsl.joint_zhao --device npu:0 --out <dir> --seed 1234 [--speech 1] [--smoke 30]
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import labels.common as LC
from . import zhao_data as ZD, train_zhao as T
from .zhao_dolphin import ZhaoDolphin, WithFeats

R = os.environ.get('EGO_R', '/home/ma-user/modelarts/user-job-dir/ego_asd')
# cfg = sensor configuration id (zhao_data.CFG; 11-29 ICML plan): 0 mono, 1 stereo film, 2 binaural head-worn, 3 6-mic array
SRC = {
    'egocom': dict(cache=f'{R}/avsl_cache', meta=f'{R}/meta', root=f'{R}/egocom', K=4, feats=f'{R}/dfeat_pre',
                   speech=f'{R}/wfeat', dirlab=f'{R}/labels_out/_qa/dircheck.npz', zero=False, cfg=2, calib=f'{R}/labels_out/_qa/egocom_box2itd.json'),
    # swap_lr (11-30): EasyCom's binaural wav channels are (right, left) relative to EgoCom's -> swapped at input so the
    # binaural direction cue means the same side in both (found by the leave-EasyCom-out run: 0.39 AP with direction, 0.86 without)
    'easycom': dict(cache=f'{R}/ec/avsl_cache', meta=f'{R}/ec/meta', root=f'{R}/ec/root', K=5, feats=f'{R}/ec/dfeat',
                    speech=f'{R}/ec/wfeat', dirlab=f'{R}/ec/meta/dircheck.npz', zero=False, cfg=2, swap_lr=True),
    'ava': dict(cache=f'{R}/ava/avsl_cache', meta=f'{R}/ava/meta', root=f'{R}/ava/root', K=8, feats=f'{R}/ava/dfeat',
                speech=f'{R}/ava/wfeat', dirlab='', zero=True, cfg=1),
    # 11-28 (joint4): Ego4D AV train (avsl.ego4d_prep): audio is mono (2 identical channels) -> direction input zeroed,
    # no direction labels; wearer / off-screen speech labels from the official voice segments
    'ego4d': dict(cache=f'{R}/ego4d/avsl_cache', meta=f'{R}/ego4d/meta', root=f'{R}/ego4d/root', K=8, feats=f'{R}/ego4d/dfeat',
                  speech=f'{R}/ego4d/wfeat', dirlab='', zero=True, cfg=0),
    # 11-28 EasyCom with the ASL papers' protocol (avsl.ec_split9): train = sessions 4-12, test = 1-3. Its 'val' split
    # (sessions 4, 12) is training data here -> noval: not built, not part of the selection mean (the other sources'
    # held-out losses pick the epoch; nothing of EasyCom's test is ever used for selection).
    # 12-01: Ego4D test clips with faces from OUR detector + tracker (avsl.ego4d_det) = the AV-diarization input condition
    'ego4d_det': dict(cache=f'{R}/ego4d/avsl_cache_det', meta=f'{R}/ego4d/meta_det', root=f'{R}/ego4d/root', K=8, feats=f'{R}/ego4d/dfeat_det',
                      speech=f'{R}/ego4d/wfeat_det', dirlab='', zero=True, noval=True, cfg=0),
    'easycom9': dict(cache=f'{R}/ec/avsl_cache', meta=f'{R}/ec/meta9', root=f'{R}/ec/root', K=5, feats=f'{R}/ec/dfeat9',
                     speech=f'{R}/ec/wfeat9', dirlab=f'{R}/ec/meta9/dircheck.npz', zero=False, noval=True, cfg=2, swap_lr=True,
                     calib=f'{R}/ec/trackgt/box2az.json', azlab=f'{R}/ec/meta9/az_labels.npz',         # 12-04 grid labels
                     array=f'{R}/ec/root/easycom_array'),                                                 # 12-04 AVSL_EC_ARRAY=1: 6-mic glasses array (15 GCC pairs)
    # AVTrack (test only, never trained on): for avsl.s1_export / the temporal stage's zero-shot test
    'avtrack': dict(cache=f'{R}/avt/avsl_cache', meta=f'{R}/avt/meta', root=f'{R}/avt/root', K=8, feats=f'{R}/avt/dfeat',
                    speech=f'{R}/avt/wfeat', dirlab='', zero=True, noval=True, cfg=1),
}
SPK = {'egocom': f'{R}/sfeat', 'easycom': f'{R}/ec/sfeat', 'easycom9': f'{R}/ec/sfeat9', 'ava': f'{R}/ava/sfeat',
       'ego4d': f'{R}/ego4d/sfeat', 'ego4d_det': f'{R}/ego4d/sfeat_det', 'avtrack': f'{R}/avt/sfeat'}                      # avsl.spk_feats rows per sample
KMAX = 8


class Pad(Dataset):
    """face-slot tensors padded to KMAX (padded slots: invalid, label -1)"""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]; p = KMAX - s['fvalid'].shape[0]
        if p > 0:
            z = lambda x, v=0: torch.cat([x, torch.full((p,) + tuple(x.shape[1:]), v, dtype=x.dtype)])
            s['box'], s['fvalid'], s['flabel'], s['faces'] = z(s['box']), z(s['fvalid']), z(s['flabel'], -1), z(s['faces'])
            if 'flag' in s: s['flag'] = z(s['flag'], -1.0)
        return s


_AZ = {}


def load_azlab(path):
    """avsl.ec_az_labels rows -> {(view, k): [azimuth deg, ...]}; silence rows (pid -1) give an empty list = a complete negative window"""
    if path not in _AZ:
        Z = np.load(path); d = {}
        for v, k, p, az in zip(Z['view'], Z['k'], Z['pid'], Z['az']):
            L = d.setdefault((str(v), int(k)), [])
            if p >= 0: L.append(float(az))
        _AZ[path] = d
    return _AZ[path]


def build(name, split_name, train, speech, degraded=False, src_w=1.0):
    """degraded: a binaural source read as if its ear mics were missing (direction input zero, cfg 0 = mono)"""
    c = SRC[name]
    LC.META, LC.EGO, T.META = c['meta'], c['root'], c['meta']          # conv_info / split() read these module globals
    base = ZD.EgoComZhao(T.split(split_name), train=train, K=c['K'], cache=c['cache'], dirlab=c['dirlab'], array=c.get('array', '') if ZD.EC_ARRAY else '')
    base.zero_gcc = c['zero'] or degraded; base.cfg = 0 if degraded else c['cfg']; base.swap_lr = c.get('swap_lr', False)
    base.src_w = src_w                                                  # 12-02: per-sample loss weight 'w' (perception --src_w)
    base.calib = json.load(open(c['calib'])) if c.get('calib') and os.path.exists(c['calib']) else None   # 12-04 grid labels + per-face lag
    base.azlab = load_azlab(c['azlab']) if c.get('azlab') and os.path.exists(c['azlab']) else None
    sp = f"{c['speech']}{os.environ.get('AVSL_SPEECH_SUFFIX', '')}/{split_name}_speech.npy" if speech else None   # 12-25 _c = online Whisper
    feats = os.environ.get(f'AVSL_FEATS_{name.upper()}', c['feats'])    # 12-03: fine-tuned DOLPHIN features live in another dir
    return Pad(WithFeats(base, f"{feats}/{split_name}_feats.npy", f"{feats}/{split_name}_fvalid.npy", 0, 1536, sp))


def step(model, b, a):
    """supervised loss on the batch; with --chdrop p: a random share p of the binaural samples (cfg 2) is seen a second
    time with the direction input removed (gcc zero, cfg -> 0 mono, no direction label) = channel dropout, supervised
    too; with --cons w: that degraded pass is also pulled towards the full-input prediction (detached): BCE on the face
    probabilities + KL on the state distribution, weight w."""
    out, aux = T.run(model, b); loss, parts = T.total_loss(out, aux, b)
    if a.chdrop > 0:
        sel = (b['cfg'] == 2) & (torch.rand(len(b['gt']), device=b['gt'].device) < a.chdrop)
        if bool(sel.any()):
            bd = {k: v[sel] for k, v in b.items()}
            bd['gcc'] = torch.zeros_like(bd['gcc']); bd['cfg'] = torch.zeros_like(bd['cfg']); bd['dir'] = torch.full_like(bd['dir'], -1)
            out_d, aux_d = T.run(model, bd); loss_d, _ = T.total_loss(out_d, aux_d, bd)
            loss = loss + loss_d; parts['drop'] = float(loss_d)
            if a.cons > 0:
                m = bd['fvalid']; pf = torch.sigmoid(aux['face'][sel].detach().float())
                cf = F.binary_cross_entropy_with_logits(aux_d['face'].float()[m], pf[m]) if bool(m.any()) else loss_d * 0
                cs = F.kl_div(F.log_softmax(aux_d['state'].float(), 1), torch.softmax(aux['state'][sel].detach().float(), 1), reduction='batchmean')
                loss = loss + a.cons * (cf + cs); parts['cons'] = float(cf + cs)
    return loss, parts


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--device', default='npu:0'); a.add_argument('--bs', type=int, default=64)
    a.add_argument('--lr', type=float, default=5e-5); a.add_argument('--wd', type=float, default=1e-5)
    a.add_argument('--epochs', type=int, default=50); a.add_argument('--patience', type=int, default=10)
    a.add_argument('--min_delta', type=float, default=0.001); a.add_argument('--seed', type=int, default=1234)
    a.add_argument('--workers', type=int, default=16); a.add_argument('--out', required=True)
    a.add_argument('--smoke', type=int, default=0); a.add_argument('--resume', action='store_true')
    a.add_argument('--speech', type=int, default=0); a.add_argument('--srcs', default='egocom,easycom,ava')
    a.add_argument('--test_srcs', default='', help='sources to test on after training (default = --srcs); others = zero-shot')
    a.add_argument('--cfg', type=int, default=0, help='1: sensor-configuration embedding on the audio CLS token')
    a.add_argument('--chdrop', type=float, default=0.0, help='channel dropout share of the binaural samples per batch')
    a.add_argument('--cons', type=float, default=0.0, help='consistency weight (degraded vs full input), needs --chdrop')
    a.add_argument('--test_degraded', type=int, default=0, help='1: also test binaural sources with the ear mics removed -> test_<src>_nodir.json')
    a = a.parse_args()
    a.model, a.face, a.lam, a.lam_face, a.aux = 'dolphin', 1, 0.1, 1.0, 2              # = train_zhao W3 / G3 flags
    T.ARGS = a; srcs = a.srcs.split(',')
    import torch_npu  # noqa: F401
    torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = a.device; os.makedirs(a.out + '/ckpt', exist_ok=True)
    model = ZhaoDolphin(1536, aux=2, face=1, speech=2560 if a.speech else 0, avh=0, in_ch=ZD.NPAIR, ncfg=4 if a.cfg else 0).to(dev)
    g = torch.Generator(); g.manual_seed(a.seed)
    tr_sets = {s: build(s, 'train', True, a.speech) for s in srcs}
    va = {s: DataLoader(build(s, 'val', False, a.speech), a.bs, num_workers=a.workers // 2) for s in srcs if not SRC[s].get('noval')}
    assert va, 'no source with a held-out split: nothing to select on'
    tr = DataLoader(ConcatDataset([tr_sets[s] for s in srcs]), a.bs, shuffle=True, num_workers=a.workers, generator=g,
                    persistent_workers=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    st = {'epoch': 0, 'best': [], 'best_loss': float('inf'), 'wait': 0}
    if a.resume and os.path.exists(a.out + '/ckpt/last.pt'):
        ck = torch.load(a.out + '/ckpt/last.pt', map_location='cpu'); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); st = ck['state']
    print(json.dumps({'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                      'train': {s: len(d) for s, d in tr_sets.items()}, 'val': {s: len(d.dataset) for s, d in va.items()},
                      'start_epoch': st['epoch']}), flush=True)
    if a.smoke:
        it = iter(tr); ts = []
        for s in range(a.smoke):
            t0 = time.time(); b = T.to(next(it), dev); loss, parts = step(model, b, a)
            opt.zero_grad(); loss.backward(); opt.step(); float(loss); ts.append(time.time() - t0)
            print(f'step {s} loss {float(loss):.4f} {parts} {ts[-1]:.2f}s', flush=True)
        rep = {'sec_per_step': round(float(np.median(ts[3:])), 3), 'steps_per_epoch': len(tr),
               'est_min_per_epoch': round(len(tr) * float(np.median(ts[3:])) / 60, 1),
               'val_smoke': {s: T.evaluate(model, d, dev, full=False, max_batches=5)['sel_loss'] for s, d in va.items()}}
        json.dump(rep, open(a.out + '/smoke.json', 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True); return
    for ep in range(st['epoch'], a.epochs):
        t0 = time.time(); tot, n = 0.0, 0
        for s, b in enumerate(tr):
            b = T.to(b, dev); loss, parts = step(model, b, a)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b['gt']); n += len(b['gt'])
            if s % 2000 == 0:
                print(f'ep {ep} step {s}/{len(tr)} loss {tot / n:.4f} {time.time() - t0:.0f}s', flush=True)
        per = {s: T.evaluate(model, d, dev, full=False) for s, d in va.items()}
        sel = float(np.mean([r['sel_loss'] for r in per.values()]))
        res = {'loss': sel, 'epoch': ep, 'train_loss': tot / n, 'minutes': round((time.time() - t0) / 60, 1),
               'val': {s: {k: r[k] for k in ('sel_loss', 'loss', 'face_loss', 'E1_mean', 'E2_mean')} for s, r in per.items()}}
        improved = sel < st['best_loss'] - a.min_delta
        if sel < st['best_loss']: st['best_loss'] = sel
        st['wait'] = 0 if improved else st['wait'] + 1
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        st['best'].append((sel, ep)); st['best'] = sorted(st['best'])[:3]
        if (sel, ep) in st['best']:
            torch.save({'model': sd, 'epoch': ep, 'val': res, 'args': vars(a)}, f"{a.out}/ckpt/best_ep{ep:02d}.pt")
        for f in os.listdir(a.out + '/ckpt'):
            if f.startswith('best_ep') and int(f[7:9]) not in [e for _, e in st['best']]:
                os.remove(f'{a.out}/ckpt/{f}')
        st['epoch'] = ep + 1; res['wait'] = st['wait']
        torch.save({'model': sd, 'opt': opt.state_dict(), 'state': st, 'args': vars(a)}, a.out + '/ckpt/last.pt')
        print('EPOCH', json.dumps(res), flush=True)
        with open(a.out + '/log.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
        if st['wait'] >= a.patience:
            print('EARLY_STOP', ep, flush=True); break
    ck = f"{a.out}/ckpt/best_ep{sorted(st['best'])[0][1]:02d}.pt"
    model.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    for s in (a.test_srcs.split(',') if a.test_srcs else srcs):
        r = T.evaluate(model, DataLoader(build(s, 'test', False, a.speech), a.bs, num_workers=a.workers), dev); r['ckpt'] = ck
        r['trained_on'] = s in srcs
        json.dump(r, open(f'{a.out}/test_{s}.json', 'w'), indent=1); print('TEST', s, r.get('face_AP'), flush=True)
        if a.test_degraded and SRC[s]['cfg'] == 2:
            r = T.evaluate(model, DataLoader(build(s, 'test', False, a.speech, degraded=True), a.bs, num_workers=a.workers), dev); r['ckpt'] = ck
            json.dump(r, open(f'{a.out}/test_{s}_nodir.json', 'w'), indent=1); print('TEST', s, 'nodir', r.get('face_AP'), flush=True)
    json.dump({'ckpt': ck}, open(f'{a.out}/test.json', 'w'))


if __name__ == '__main__':
    main()
