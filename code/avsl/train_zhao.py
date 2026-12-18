"""Faithful reproduction of Zhao et al. 2023 (EasyCom experiment, main.py + model_interface.py) on EgoCom, one card.

Same as their code: batch 64, Adam lr 5e-5 weight decay 1e-5, no LR schedule, max 50 epochs, early stopping on the
held-out loss (patience 10, min_delta 0.001), keep the 3 best checkpoints + last, seed 1234, cross-entropy on the
2 x 90 x 180 map with class weights [1, 100]. Test metric (their evaluate()): peaks = modified_nms(logits, 6, 0);
E1 = mean distance from each predicted peak to the nearest true speaker cell, E2 = from each true speaker cell to the
nearest predicted peak (grid cells), averaged over samples that have both; "invalid" = true speakers in samples
with no predicted peak.
Differences (data/hardware): EgoCom binaural (1 GCC pair) instead of 6 mics (15 pairs); image-plane grid instead of the
mocap sphere; every 5th 25 fps frame instead of every 20 fps frame; float32 instead of float64; model selection on
EgoCom's official val split (Zhao used the EasyCom test sessions for early stopping and reported on them too).
Extra numbers (not Zhao's): false alarms (peaks when no speaker is in view), distances in pixels, face-level AP.
记什么 (--out): log.jsonl (one line per epoch), ckpt/{last,best_*}.pt, test.json
Runs B/C/D (--model dolphin --feats <dir> --fdims lo:hi): DOLPHIN per-face features instead of the image ViT
(avsl.zhao_dolphin); everything else identical.
Direction experiment (11-23): --aux 1 adds a speaker-state head (nobody / wearer / visible / outside the image), --aux 2
adds a direction head trained with the multi-wearer direction labels (--dirlab labels_out/_qa/dircheck.npz); loss =
map CE + lam * state CE (+ lam * direction CE); early stopping still on the map loss so it stays comparable with B.
evaluate() also reports false alarms split by what is happening (wearer / outside / nobody), the same numbers with
peaks dropped when the state head says no visible speaker ("gated"), and direction accuracy (+ a GCC-peak reference).
怎么用: python -m avsl.train_zhao --device npu:0 --out <dir> [--smoke 30] [--resume] [--model dolphin --feats d --fdims 0:1536]
         [--aux 2 --dirlab <dircheck.npz>]
"""
import argparse, csv, json, os, random, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from .zhao_data import EgoComZhao, GH, GW, NPAIR, DIRK, DIRMAX, LAGS
from .zhao_model import AudioVisualTransformerAttention
from .zhao_dolphin import ZhaoDolphin, WithFeats
from .zhao_ref import modified_nms_fast, compute_distances

META = os.environ.get('EGO_META', '/scratch/ego_label/meta')
CELL_PX = (720 / GH, 1280 / GW)                       # (8.0, 7.1) px per cell


def split(name):
    rows = list(csv.DictReader(open(os.path.join(META, 'video_info.csv'))))
    return sorted({r['conversation_id'] for r in rows if r[name] == 'True'})


def ap(score, y):
    score, y = np.asarray(score, float), np.asarray(y, int)
    if len(y) == 0 or y.sum() == 0: return None
    o = np.argsort(-score); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def to(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


ARGS = None


def run(model, b):
    """-> (map logits, aux outputs or None)"""
    if ARGS.model == 'dolphin':
        o = model(b['gcc'], b['faces'], b['fvalid'], b['box'], b.get('speech'), b.get('avhv'), b.get('avha'), b.get('cfg'))
    else:
        o = model(b['gcc'], b['image'])
    return o if isinstance(o, tuple) else (o, None)


def ce(out, gt):
    return F.cross_entropy(out, gt, weight=torch.tensor([1.0, 100.0], device=out.device))


def total_loss(out, aux, b):
    """map CE (+ lam * state CE + lam * direction CE over the samples that have a direction label)"""
    lm = ce(out, b['gt']); parts = {'map': float(lm)}
    if aux is None:
        return lm, parts
    loss = lm
    if aux.get('state') is not None:
        ls = F.cross_entropy(aux['state'], b['state']); loss = loss + ARGS.lam * ls; parts['state'] = float(ls)
    if aux.get('face') is not None:                     # per-face speaking head: BCE over labelled visible faces
        lf = face_bce(aux['face'], b); loss = loss + ARGS.lam_face * lf; parts['face'] = float(lf)
    if aux.get('dir') is not None:
        m = (b['dir'] >= 0).float()
        ld = (F.cross_entropy(aux['dir'], b['dir'].clamp(min=0), reduction='none') * m).sum() / m.sum().clamp(min=1)
        loss = loss + ARGS.lam * ld; parts['dir'] = float(ld)
    return loss, parts


def face_bce(logit, b):
    k = b['fvalid'] & (b['flabel'] >= 0)
    if not bool(k.any()):
        return logit.sum() * 0
    return F.binary_cross_entropy_with_logits(logit[k].float(), b['flabel'][k].float())


def gcc_itd(gcc):
    """reference without learning: ITD (ms, dircheck's sign) at the peak of the time-averaged input GCC-PHAT"""
    lag = gcc[:, 0].mean(1).argmax(-1).float() - LAGS // 2              # model GCC = right x conj(left) -> -dircheck lag
    return -lag / 44.1


def rate(a, b):
    return round(a / b, 4) if b else None


@torch.no_grad()
def evaluate(model, dl, dev, full=True, max_batches=None):
    """held-out loss (sample-weighted mean) + Zhao's distance metric (+ extras when full)."""
    model.eval(); tot, n = 0.0, 0
    e1, e2, invalid, n_gt_spk, s_gt, s_pred_nogt, s_nogt, fs, fy = [], [], 0, 0, 0, 0, 0, [], []
    X = {k: [0, 0] for k in ['fa_faces', 'fa_nofaces', 'fa_wearer', 'fa_outside', 'fa_nobody',
                             'g_fa_faces', 'g_fa_wearer', 'g_fa_outside', 'g_fa_nobody', 'g_miss']}
    st_ok, st_n, gfs, D = 0, 0, [], {'pred': [], 'lab': [], 'vis': [], 'itd': [], 'ref': []}
    ftot, fmap = 0.0, []                                   # face-head loss; map-read face scores when a face head exists
    for bi, b in enumerate(dl):
        if max_batches and bi >= max_batches: break
        b = to(b, dev); out, aux = run(model, b)
        tot += float(ce(out, b['gt'])) * len(out); n += len(out)
        lo = out.float().cpu().numpy(); sp = b['spk'].cpu().numpy()
        state = b['state'].cpu().numpy(); hasface = b['fvalid'].any(1).cpu().numpy()
        hs = aux is not None and aux.get('state') is not None
        if aux is not None and aux.get('face') is not None:
            ftot += float(face_bce(aux['face'], b)) * len(out)
        if hs:
            ps = torch.softmax(aux['state'].float(), 1).cpu().numpy(); gate = ps.argmax(1) == 2
            st_ok += int((ps.argmax(1) == state).sum()); st_n += len(state)
        if aux is not None:
            if aux.get('dir') is not None:
                m = (b['dir'] >= 0).cpu().numpy()
                D['pred'] += aux['dir'].float().argmax(1).cpu().numpy()[m].tolist(); D['lab'] += b['dir'].cpu().numpy()[m].tolist()
                D['vis'] += b['dvis'].cpu().numpy()[m].tolist(); D['itd'] += b['itd'].cpu().numpy()[m].tolist()
                D['ref'] += gcc_itd(b['gcc']).cpu().numpy()[m].tolist()
        for i in range(len(lo)):
            pred = modified_nms_fast(lo[i], 6, 0); gt = np.argwhere(sp[i] == 1); fire = int(len(pred) > 0)
            gfire = fire if not hs else int(fire and gate[i])
            if len(gt):
                s_gt += 1; n_gt_spk += len(gt)
                if not len(pred): invalid += len(gt)
                X['g_miss'][0] += len(gt) * (1 - gfire); X['g_miss'][1] += len(gt)
            else:
                s_nogt += 1; s_pred_nogt += fire
                key = 'fa_faces' if hasface[i] else 'fa_nofaces'; X[key][0] += fire; X[key][1] += 1
                if hasface[i]:
                    for k2, sv in [('wearer', 1), ('outside', 3), ('nobody', 0)]:
                        if state[i] == sv:
                            X['fa_' + k2][0] += fire; X['fa_' + k2][1] += 1; X['g_fa_' + k2][0] += gfire; X['g_fa_' + k2][1] += 1
                    X['g_fa_faces'][0] += gfire; X['g_fa_faces'][1] += 1
            r = compute_distances(pred, gt.tolist())
            if not np.isnan(r[1]):
                e1.append(r[1]); e2.append(r[4])
        if full:
            prob = torch.softmax(out.float(), 1)[:, 1]; bx = b['box'].clone()
            fh = torch.sigmoid(aux['face'].float()).cpu().numpy() if aux is not None and aux.get('face') is not None else None
            bx[..., [0, 2]] *= GW; bx[..., [1, 3]] *= GH; bx = bx.long()
            for i in range(len(prob)):
                for k in range(bx.shape[1]):
                    if b['fvalid'][i, k] and b['flabel'][i, k] >= 0:
                        x1, y1, x2, y2 = bx[i, k].tolist()
                        mp = float(prob[i, y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].max())
                        fs.append(mp if fh is None else float(fh[i, k])); fy.append(int(b['flabel'][i, k]))
                        if fh is not None: fmap.append(mp)
                        if hs: gfs.append(fs[-1] * float(ps[i, 2]))
    model.train()
    res = {'loss': tot / max(n, 1), 'samples': n, 'E1_mean': float(np.mean(e1)) if e1 else None, 'E1_std': float(np.std(e1)) if e1 else None,
           'E2_mean': float(np.mean(e2)) if e2 else None, 'E2_std': float(np.std(e2)) if e2 else None, 'scored_samples': len(e1),
           'invalid': invalid, 'true_speakers': n_gt_spk, 'samples_with_speaker': s_gt}
    if ARGS.face:                                          # selection loss = map + lam_face * face BCE
        res['face_loss'] = ftot / max(n, 1); res['sel_loss'] = res['loss'] + ARGS.lam_face * res['face_loss']
        if full and fmap: res['face_AP_map'] = ap(fmap, fy)
    if full:
        res.update({'invalid_rate': invalid / max(n_gt_spk, 1), 'false_alarm_rate': s_pred_nogt / max(s_nogt, 1),
                    'samples_without_speaker': s_nogt, 'face_AP': ap(fs, fy),
                    'E1_px': res['E1_mean'] * float(np.mean(CELL_PX)) if e1 else None,
                    'E2_px': res['E2_mean'] * float(np.mean(CELL_PX)) if e2 else None})
        res['breakdown'] = {k: rate(*v) for k, v in X.items() if not k.startswith('g_')}
        res['breakdown_n'] = {k: v[1] for k, v in X.items() if not k.startswith('g_')}
        if st_n:
            res['state_acc'] = rate(st_ok, st_n); res['gated'] = {k[2:]: rate(*v) for k, v in X.items() if k.startswith('g_')}
            res['gated']['face_AP'] = ap(gfs, fy)
        if D['lab']:
            P, Lb, V, T, Rf = (np.array(D[k]) for k in ['pred', 'lab', 'vis', 'itd', 'ref'])
            ctr = lambda bn: (bn + 0.5) / DIRK * 2 * DIRMAX - DIRMAX
            side = np.abs(T) >= 0.05                                       # clear left / right cases only
            dres = {}
            for name, sel in [('all', V >= 0), ('outside', V == 0), ('visible', V == 1)]:
                s2 = sel & side
                dres[name] = {'n': int(sel.sum()), 'bin_acc': rate(int((P[sel] == Lb[sel]).sum()), int(sel.sum())),
                              'bin_pm1': rate(int((np.abs(P[sel] - Lb[sel]) <= 1).sum()), int(sel.sum())),
                              'mae_ms': round(float(np.abs(ctr(P[sel]) - T[sel]).mean()), 4) if sel.any() else None,
                              'lr_acc': rate(int((np.sign(ctr(P[s2])) == np.sign(T[s2])).sum()), int(s2.sum())),
                              'ref_gcc_mae_ms': round(float(np.abs(Rf[sel] - T[sel]).mean()), 4) if sel.any() else None,
                              'ref_gcc_lr_acc': rate(int((np.sign(Rf[s2]) == np.sign(T[s2])).sum()), int(s2.sum()))}
            res['direction'] = dres
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--device', default='npu:0'); a.add_argument('--bs', type=int, default=64)
    a.add_argument('--lr', type=float, default=5e-5); a.add_argument('--wd', type=float, default=1e-5)
    a.add_argument('--epochs', type=int, default=50); a.add_argument('--patience', type=int, default=10)
    a.add_argument('--min_delta', type=float, default=0.001); a.add_argument('--seed', type=int, default=1234)
    a.add_argument('--workers', type=int, default=16); a.add_argument('--out', required=True)
    a.add_argument('--smoke', type=int, default=0); a.add_argument('--resume', action='store_true')
    a.add_argument('--test_only', default=''); a.add_argument('--hf32', action='store_true')
    a.add_argument('--model', default='zhao'); a.add_argument('--feats', default=''); a.add_argument('--fdims', default='0:1536')
    a.add_argument('--aux', type=int, default=0); a.add_argument('--lam', type=float, default=1.0); a.add_argument('--dirlab', default='')
    a.add_argument('--face', type=int, default=0); a.add_argument('--lam_face', type=float, default=1.0)
    a.add_argument('--speech', default='')                              # dir with <split>_speech.npy (avsl.whisper_feats)
    a.add_argument('--avh', default='')                                 # dir with <split>_avhv/avha.npy (avsl.avhubert_feats)
    a.add_argument('--eval_split', default='test')                     # test_only on another split (val peeks while training)
    a = a.parse_args()
    global ARGS; ARGS = a
    flo, fhi = (int(x) for x in a.fdims.split(':'))
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = a.hf32; torch.npu.conv.allow_hf32 = a.hf32
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = a.device; os.makedirs(a.out + '/ckpt', exist_ok=True)
    model = (ZhaoDolphin(fhi - flo, aux=a.aux, face=a.face, speech=2560 if a.speech else 0,
                         avh=1024 if a.avh else 0, in_ch=NPAIR) if a.model == 'dolphin' else AudioVisualTransformerAttention(in_ch=NPAIR)).to(dev)
    g = torch.Generator(); g.manual_seed(a.seed)
    def ds(name, train):
        base = EgoComZhao(split(name), train=train, dirlab=a.dirlab)
        if a.model != 'dolphin':
            return base
        return WithFeats(base, f'{a.feats}/{name}_feats.npy', f'{a.feats}/{name}_fvalid.npy', flo, fhi,
                         f'{a.speech}/{name}_speech.npy' if a.speech else None, f'{a.avh}/{name}' if a.avh else None)
    mk = lambda name, train: DataLoader(ds(name, train), a.bs, shuffle=train, num_workers=a.workers,
                                         generator=g if train else None, persistent_workers=a.workers > 0)
    if a.test_only:
        model.load_state_dict(torch.load(a.test_only, map_location='cpu')['model'])
        res = evaluate(model, mk(a.eval_split, False), dev); res['ckpt'] = a.test_only; res['split'] = a.eval_split
        fn = 'test.json' if a.eval_split == 'test' else f'{a.eval_split}.json'
        json.dump(res, open(f'{a.out}/{fn}', 'w'), indent=1); print('TEST', json.dumps(res), flush=True); return
    tr, va = mk('train', True), mk('val', False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    st = {'epoch': 0, 'best': [], 'best_loss': float('inf'), 'wait': 0}
    if a.resume and os.path.exists(a.out + '/ckpt/last.pt'):
        ck = torch.load(a.out + '/ckpt/last.pt', map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); st = ck['state']
    print(json.dumps({'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'train_samples': len(tr.dataset),
                      'val_samples': len(va.dataset), 'device': dev, 'start_epoch': st['epoch']}), flush=True)
    if a.smoke:
        acc = getattr(torch, dev.split(':')[0]); acc.reset_peak_memory_stats(); it = iter(tr); ts, td = [], []
        for s in range(a.smoke):
            t0 = time.time(); b = to(next(it), dev); t1 = time.time()
            loss, parts = total_loss(*run(model, b), b); opt.zero_grad(); loss.backward(); opt.step(); float(loss); t2 = time.time()
            ts.append(t2 - t1); td.append(t1 - t0)
            print(f'step {s} loss {float(loss):.4f} {parts} data {t1 - t0:.2f}s compute {t2 - t1:.2f}s', flush=True)
        step, data = float(np.median(ts[3:])), float(np.median(td[3:]))
        rep = {'sec_per_step_compute': round(step, 3), 'sec_per_step_data': round(data, 3), 'steps_per_epoch': len(tr),
               'est_min_per_epoch': round(len(tr) * max(step, data) / 60, 1), 'peak_mem_GB': round(acc.max_memory_allocated() / 1e9, 2),
               'eval_smoke': evaluate(model, va, dev, max_batches=10)}
        json.dump(rep, open(a.out + '/smoke.json', 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True); return
    for ep in range(st['epoch'], a.epochs):
        t0 = time.time(); tot, n, pt = 0.0, 0, {}
        for s, b in enumerate(tr):
            b = to(b, dev); loss, parts = total_loss(*run(model, b), b)
            opt.zero_grad(); loss.backward(); opt.step(); tot += parts['map'] * len(b['gt']); n += len(b['gt'])
            for k, v in parts.items(): pt[k] = pt.get(k, 0.0) + v * len(b['gt'])
            if s % 500 == 0:
                print(f'ep {ep} step {s}/{len(tr)} loss {tot / n:.4f} {time.time() - t0:.0f}s', flush=True)
        res = evaluate(model, va, dev, full=False); res.update(epoch=ep, train_loss=tot / n, minutes=round((time.time() - t0) / 60, 1),
                                                              train_parts={k: v / n for k, v in pt.items()})
        sel = res.get('sel_loss', res['loss'])             # face-head runs select on map + face loss
        improved = sel < st['best_loss'] - a.min_delta
        if sel < st['best_loss']: st['best_loss'] = sel
        st['wait'] = 0 if improved else st['wait'] + 1
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        st['best'].append((sel, ep)); st['best'] = sorted(st['best'])[:3]
        if (sel, ep) in st['best']:
            torch.save({'model': sd, 'epoch': ep, 'val': res}, f"{a.out}/ckpt/best_ep{ep:02d}.pt")
        for f in os.listdir(a.out + '/ckpt'):
            if f.startswith('best_ep') and int(f[7:9]) not in [e for _, e in st['best']]:
                os.remove(f'{a.out}/ckpt/{f}')
        st['epoch'] = ep + 1; res['wait'] = st['wait']
        torch.save({'model': sd, 'opt': opt.state_dict(), 'state': st}, a.out + '/ckpt/last.pt')
        print('EPOCH', json.dumps(res), flush=True)
        with open(a.out + '/log.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
        if st['wait'] >= a.patience:
            print('EARLY_STOP', ep, flush=True); break
    best_ep = sorted(st['best'])[0][1]; ck = f'{a.out}/ckpt/best_ep{best_ep:02d}.pt'
    model.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    res = evaluate(model, mk('test', False), dev); res['ckpt'] = ck
    json.dump(res, open(a.out + '/test.json', 'w'), indent=1); print('TEST', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
