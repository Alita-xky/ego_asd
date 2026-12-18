"""Per-sample test outputs of a trained run + head motion, for breakdowns (motion speed, number of visible faces).

记什么 (<run>/per_sample_test.npz): for every test sample (EgoComZhao order): n_pred, n_gt, e1, e2 (nan when not
scored), n_faces (visible faces), face scores + labels (flattened with sample ids), and once per split
<runs>/motion_test.npz: horizontal image shift between the frames 0.2 s before and after (phase correlation on the
224 px frames, in image widths per second; sign = direction).
怎么用: python -m avsl.analyze --run <dir> [--model dolphin --feats d --fdims 0:1536 --aux 1|2 --ck <best.pt>] --device npu:0
        python -m avsl.analyze --motion <runs_dir>
"""
import argparse, json, os
import numpy as np, torch, cv2
from torch.utils.data import DataLoader, Dataset
from .zhao_data import EgoComZhao, GH, GW, NPAIR
from .zhao_model import AudioVisualTransformerAttention
from .zhao_dolphin import ZhaoDolphin, WithFeats
from .zhao_ref import modified_nms_fast, compute_distances
from . import train_zhao as T


class Motion(Dataset):
    def __init__(self, base):
        self.b = base

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        vi, k = self.b.index[i]; V = self.b.views[vi]; s = k // V.step
        if s == 0 or s + 1 >= len(V.frames): return np.float32(np.nan)
        g = lambda j: cv2.cvtColor(np.ascontiguousarray(V.frames[j]), cv2.COLOR_RGB2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(g(s - 1), g(s + 1))
        dt = 2 * V.step / 25.0
        return np.float32(dx / 224.0 / dt)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--run', default=''); a.add_argument('--motion', default=''); a.add_argument('--device', default='npu:0')
    a.add_argument('--model', default='zhao'); a.add_argument('--feats', default=''); a.add_argument('--fdims', default='0:1536')
    a.add_argument('--workers', type=int, default=16); a.add_argument('--aux', type=int, default=0)
    a.add_argument('--ck', default=''); a.add_argument('--face', type=int, default=0)
    a.add_argument('--speech', default=''); a.add_argument('--avh', default=''); a = a.parse_args()
    if a.motion:
        base = EgoComZhao(T.split('test'), train=False)
        mv = np.concatenate([np.atleast_1d(x.numpy()) for x in DataLoader(Motion(base), 512, num_workers=a.workers)])
        np.savez(os.path.join(a.motion, 'motion_test.npz'), shift_w_per_s=mv); print('MOTION', len(mv), np.nanpercentile(np.abs(mv), [25, 50, 75, 95])); return
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
    T.ARGS = a; flo, fhi = (int(x) for x in a.fdims.split(':'))
    logs = [json.loads(l) for l in open(os.path.join(a.run, 'log.jsonl'))]
    ep = sorted([(l['loss'], l['epoch']) for l in logs])[0][1]
    ck = a.ck or os.path.join(a.run, 'ckpt', f'best_ep{ep:02d}.pt')
    sd = torch.load(ck, map_location='cpu'); ncfg = 4 if (sd.get('args') or {}).get('cfg') else 0     # joint_zhao --cfg models
    model = (ZhaoDolphin(fhi - flo, aux=a.aux, face=a.face, speech=2560 if a.speech else 0, avh=1024 if a.avh else 0, in_ch=NPAIR, ncfg=ncfg) if a.model == 'dolphin' else AudioVisualTransformerAttention(in_ch=NPAIR)).to(a.device)
    model.load_state_dict(sd['model']); model.eval()
    base = EgoComZhao(T.split('test'), train=False)
    ds = base if a.model != 'dolphin' else WithFeats(base, f'{a.feats}/test_feats.npy', f'{a.feats}/test_fvalid.npy', flo, fhi,
                                                              f'{a.speech}/test_speech.npy' if a.speech else None,
                                                              f'{a.avh}/test' if a.avh else None)
    out = {k: [] for k in ('n_pred', 'n_gt', 'e1', 'e2', 'n_faces', 'p_visible')}; fs, fy, fsid, fm = [], [], [], []; sid = 0
    with torch.no_grad():
        for b in DataLoader(ds, 64, num_workers=a.workers):
            b = T.to(b, a.device); o, ax = T.run(model, b); o = o.float()
            pv = torch.softmax(ax['state'].float(), 1)[:, 2].cpu().numpy() if ax is not None and ax.get('state') is not None else np.full(len(o), np.nan)
            fh = torch.sigmoid(ax['face'].float()).cpu().numpy() if ax is not None and ax.get('face') is not None else None
            lo = o.cpu().numpy(); sp = b['spk'].cpu().numpy(); prob = torch.softmax(o, 1)[:, 1]
            bx = b['box'].clone(); bx[..., [0, 2]] *= GW; bx[..., [1, 3]] *= GH; bx = bx.long()
            for i in range(len(lo)):
                pred = modified_nms_fast(lo[i], 6, 0); gt = np.argwhere(sp[i] == 1)
                r = compute_distances(pred, gt.tolist())
                out['n_pred'].append(len(pred)); out['n_gt'].append(len(gt)); out['e1'].append(r[1]); out['e2'].append(r[4])
                out['n_faces'].append(int(b['fvalid'][i].sum())); out['p_visible'].append(float(pv[i]))
                for k in range(bx.shape[1]):
                    if b['fvalid'][i, k] and b['flabel'][i, k] >= 0:
                        x1, y1, x2, y2 = bx[i, k].tolist()
                        mp = float(prob[i, y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].max())
                        fs.append(mp if fh is None else float(fh[i, k])); fm.append(mp); fy.append(int(b['flabel'][i, k])); fsid.append(sid + i)
            sid += len(lo)
    np.savez(os.path.join(a.run, 'per_sample_test.npz'), **{k: np.array(v, float) for k, v in out.items()},
             face_score=np.array(fs), face_score_map=np.array(fm), face_label=np.array(fy), face_sample=np.array(fsid), ckpt=ck)
    print('PER_SAMPLE', a.run, sid, ck, flush=True)


if __name__ == '__main__':
    main()
