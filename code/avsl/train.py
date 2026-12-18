"""Train / evaluate / smoke-test the speaker-localization framework on EgoCom (one card).

Loss (Zhao): weighted CE on the 2-class map (weight 1 / 100); added: BCE per face (DOLPHIN model only), wearer,
off-screen. Metrics: Zhao's peak distances (modified_nms, threshold 6 cells; A->B = predicted peaks to true speakers,
B->A = true speakers to predicted peaks, in map cells), face AP (per-face speaking; for the Zhao model the face score
= max map probability inside the box), wearer AP, off-screen AP.
记什么: --smoke N: parameter counts, seconds per step (forward+backward+Adam), peak memory, estimated hours per epoch
of the official train split; otherwise checkpoints + metrics json in --out.
怎么用: python -m avsl.train --model zhao|dolphin|dolphin_sep [--smoke 20] [--bs 16] [--epochs 10] [--convs a,b]
"""
import argparse, csv, json, os, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import EgoComAVSL
from .models import build, count
from .zhao_ref import modified_nms, compute_distances

META = os.environ.get('EGO_META', '/scratch/ego_label/meta')


def split(name):
    rows = list(csv.DictReader(open(os.path.join(META, 'video_info.csv'))))
    return sorted({r['conversation_id'] for r in rows if r[name] == 'True'})


def ap(score, y):
    score, y = np.asarray(score, float), np.asarray(y, int)
    if y.sum() == 0 or len(y) == 0:
        return None
    o = np.argsort(-score); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def to(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def losses(out, b):
    w = torch.tensor([1.0, 100.0], device=out['map'].device)
    L = {'map': F.cross_entropy(out['map'], b['map'], weight=w),
         'wearer': F.binary_cross_entropy_with_logits(out['wearer'], b['wearer']),
         'off': F.binary_cross_entropy_with_logits(out['off'], b['off'])}
    if 'face' in out:
        m = (b['flabel'] >= 0) & b['fvalid']
        if m.any():
            L['face'] = F.binary_cross_entropy_with_logits(out['face'][m], b['flabel'][m].float())
    return L


def face_scores(out, b):
    if 'face' in out:
        return torch.sigmoid(out['face'])
    prob = torch.softmax(out['map'], 1)[:, 1]                         # Zhao model: max map prob inside the box
    B, K = b['fvalid'].shape; Hm, Wm = prob.shape[1:]; s = torch.zeros(B, K, device=prob.device)
    bx = (b['box'] * torch.tensor([Wm, Hm, Wm, Hm], device=prob.device)).long()
    for i in range(B):
        for k in range(K):
            if b['fvalid'][i, k]:
                x1, y1, x2, y2 = bx[i, k].tolist()
                s[i, k] = prob[i, y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].max()
    return s


@torch.no_grad()
def evaluate(model, dl, dev, max_batches=None):
    model.eval(); fs, fy, ws, wy, os_, oy, d_ab, d_ba, invalid, n = [], [], [], [], [], [], [], [], 0, 0
    for bi, b in enumerate(dl):
        if max_batches and bi >= max_batches:
            break
        b = to(b, dev); out = model(b)
        s = face_scores(out, b); m = (b['flabel'] >= 0) & b['fvalid']
        fs += s[m].tolist(); fy += b['flabel'][m].tolist()
        ws += out['wearer'].tolist(); wy += b['wearer'].tolist(); os_ += out['off'].tolist(); oy += b['off'].tolist()
        mp = out['map'].float().cpu().numpy(); pk = b['peaks'].cpu().numpy()
        for i in range(len(mp)):
            pred = modified_nms(mp[i], threshold_distance=6, peak_confidence=0); gt = np.argwhere(pk[i] == 1)
            if len(gt) and not len(pred):
                invalid += len(gt)
            r = compute_distances(pred, gt)
            if not np.isnan(r[1]):
                d_ab.append(r[1]); d_ba.append(r[4])
            n += 1
    model.train()
    return {'face_AP': ap(fs, fy), 'wearer_AP': ap(ws, wy), 'offscreen_AP': ap(os_, oy),
            'dist_pred_to_true_cells': float(np.mean(d_ab)) if d_ab else None,
            'dist_true_to_pred_cells': float(np.mean(d_ba)) if d_ba else None, 'missed_speakers': invalid, 'samples': n}


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--model', default='zhao'); ap_.add_argument('--bs', type=int, default=16)
    ap_.add_argument('--lr', type=float, default=5e-5); ap_.add_argument('--wd', type=float, default=1e-5)
    ap_.add_argument('--epochs', type=int, default=10); ap_.add_argument('--smoke', type=int, default=0)
    ap_.add_argument('--convs', default=''); ap_.add_argument('--workers', type=int, default=6)
    ap_.add_argument('--dolphin_dir', default=os.environ.get('DOLPHIN_DIR', '/scratch/ego_label/dolphin'))
    ap_.add_argument('--dolphin_weights', default=os.environ.get('DOLPHIN_WEIGHTS', 'JusperLee/Dolphin'))
    ap_.add_argument('--out', default='/scratch/ego_label/avsl_runs/run'); ap_.add_argument('--device', default='cuda')
    a = ap_.parse_args()
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401  (Ascend)
    acc = getattr(torch, a.device.split(':')[0], None)                    # torch.cuda / torch.npu
    dev = a.device if (a.device == 'cpu' or (acc is not None and acc.is_available())) else 'cpu'
    kw = {} if a.model == 'zhao' else {'dolphin_weights': a.dolphin_weights}
    model = build(a.model, a.dolphin_dir, **kw).to(dev)
    tr_c = a.convs.split(',') if a.convs else split('train'); te_c = a.convs.split(',') if a.convs else split('test')
    ds = EgoComAVSL(tr_c, train=True)
    dl = DataLoader(ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    os.makedirs(a.out, exist_ok=True)
    print(json.dumps({'model': a.model, 'params_M_total_trainable': count(model), 'train_samples': len(ds), 'device': dev}), flush=True)
    if a.smoke:
        if dev != 'cpu':
            acc.reset_peak_memory_stats()
        it, times, t_data = iter(dl), [], []
        for s in range(a.smoke):
            t0 = time.time(); b = to(next(it), dev); t1 = time.time()
            L = losses(model(b), b); loss = sum(L.values()); opt.zero_grad(); loss.backward(); opt.step()
            float(loss.item()); t2 = time.time()                                  # .item() forces the device to finish
            t_data.append(t1 - t0); times.append(t2 - t1)
            print(f'step {s} loss {float(loss):.3f} ' + ' '.join(f'{k}={float(v):.3f}' for k, v in L.items()) + f' data {t1 - t0:.2f}s compute {t2 - t1:.2f}s', flush=True)
        step = float(np.median(times[2:] or times)); data = float(np.median(t_data[2:] or t_data))
        rows = list(csv.DictReader(open(os.path.join(META, 'video_info.csv'))))
        n_full = sum(int(r['duration_seconds']) * 25 // 5 for r in rows if r['train'] == 'True')   # 5 fps samples
        rep = {'model': a.model, 'bs': a.bs, 'sec_per_step_compute': round(step, 3), 'sec_per_step_data': round(data, 3),
               'train_split_samples': n_full, 'est_hours_per_epoch': round(n_full / a.bs * max(step, data) / 3600, 1),
               'peak_mem_GB': round(acc.max_memory_allocated() / 1e9, 2) if dev != 'cpu' else None, 'device': dev,
               'params_M_total_trainable': count(model)}
        rep['eval_smoke'] = evaluate(model, DataLoader(EgoComAVSL(te_c, train=False), a.bs, num_workers=a.workers), dev, max_batches=5)
        json.dump(rep, open(os.path.join(a.out, 'smoke.json'), 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True)
        return
    te = DataLoader(EgoComAVSL(split('val'), train=False), a.bs, num_workers=a.workers)
    for ep in range(a.epochs):
        t0 = time.time(); tot = 0.0
        for s, b in enumerate(dl):
            b = to(b, dev); L = losses(model(b), b); loss = sum(L.values())
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
            if s % 200 == 0:
                print(f'ep {ep} step {s}/{len(dl)} loss {tot / (s + 1):.3f} {time.time() - t0:.0f}s', flush=True)
        res = evaluate(model, te, dev); res.update(epoch=ep, train_loss=tot / max(len(dl), 1), minutes=(time.time() - t0) / 60)
        print('EVAL', json.dumps(res), flush=True)
        with open(os.path.join(a.out, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps(res) + '\n')
        torch.save(model.state_dict(), os.path.join(a.out, f'ep{ep}.pt'))


if __name__ == '__main__':
    main()
