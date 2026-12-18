"""No-audio reference points for the Zhao metric (E1, E2, invalid, false alarms), on val and test:
  center      one peak at the image centre in every sample
  largest     one peak at the centre of the largest visible face (none when no face is visible)
  all_faces   one peak at the centre of every visible face
Same samples, same speaker cells and same compute_distances as avsl.train_zhao.evaluate.
记什么: <out>/baselines.json
怎么用: python -m avsl.baselines <out_dir>
"""
import json, os, sys
import numpy as np
from torch.utils.data import DataLoader
from .zhao_data import EgoComZhao, GH, GW
from .zhao_ref import compute_distances
from .train_zhao import split, CELL_PX


class NoAudio(EgoComZhao):
    def audio(self, V, k):
        return np.zeros((1, 188, 48), np.float32)


def score(preds, spks):
    e1, e2, inv, ngt, nog, fa = [], [], 0, 0, 0, 0
    for pred, sp in zip(preds, spks):
        gt = np.argwhere(sp == 1)
        if len(gt):
            ngt += len(gt); inv += len(gt) if not len(pred) else 0
        else:
            nog += 1; fa += int(len(pred) > 0)
        r = compute_distances(pred, gt.tolist())
        if not np.isnan(r[1]): e1.append(r[1]); e2.append(r[4])
    px = float(np.mean(CELL_PX))
    return {'E1_mean': float(np.mean(e1)), 'E1_std': float(np.std(e1)), 'E2_mean': float(np.mean(e2)), 'E2_std': float(np.std(e2)),
            'E1_px': float(np.mean(e1)) * px, 'E2_px': float(np.mean(e2)) * px, 'scored_samples': len(e1),
            'invalid': inv, 'true_speakers': ngt, 'invalid_rate': inv / max(ngt, 1), 'false_alarm_rate': fa / max(nog, 1)}


def main():
    out = sys.argv[1]; res = {}
    for name in ('val', 'test'):
        P = {'center': [], 'largest': [], 'all_faces': []}; S = []
        for b in DataLoader(NoAudio(split(name), train=False), 256, num_workers=16):
            box, fv, sp = b['box'].numpy(), b['fvalid'].numpy(), b['spk'].numpy()
            for i in range(len(sp)):
                S.append(sp[i]); P['center'].append([[GH // 2, GW // 2]])
                c = [[min(int((bx[1] + bx[3]) / 2 * GH), GH - 1), min(int((bx[0] + bx[2]) / 2 * GW), GW - 1)] for bx, v in zip(box[i], fv[i]) if v]
                area = [(bx[2] - bx[0]) * (bx[3] - bx[1]) for bx, v in zip(box[i], fv[i]) if v]
                P['all_faces'].append(c); P['largest'].append([c[int(np.argmax(area))]] if c else [])
        res[name] = {k: score(v, S) for k, v in P.items()}; res[name]['samples'] = len(S)
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(os.path.join(out, 'baselines.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
