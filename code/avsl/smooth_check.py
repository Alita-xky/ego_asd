"""How much would temporal context help? Average each face's score over its neighbouring test samples (same face track,
|frame difference| <= w) and recompute AP per hard subset. Diagnostic only (not a method).
怎么用: python -m avsl.smooth_check --runs $R/avsl_runs --models G3_face_dir_gated,gatefusion --w 0,5,10,25,50
"""
import argparse, os
import numpy as np
from .hard_boot import ap, TAGS


def smooth(s, vi, ti, k, w):
    if w == 0: return s
    out = s.copy(); key = vi.astype(np.int64) * 100000 + ti
    for g in np.unique(key):
        idx = np.where(key == g)[0]; o = idx[np.argsort(k[idx])]; kk = k[o]; ss = s[o]
        cs = np.concatenate(([0.0], np.cumsum(ss)))
        lo = np.searchsorted(kk, kk - w, 'left'); hi = np.searchsorted(kk, kk + w, 'right')
        out[o] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def main():
    g = argparse.ArgumentParser(); g.add_argument('--runs', required=True); g.add_argument('--models', required=True)
    g.add_argument('--w', default='0,5,10,25,50'); a = g.parse_args()
    z = np.load(os.path.join(a.runs, 'hard_eval_scores.npz')); y = z['label'].astype(int)
    tag = {t: z['tag_' + t] for t in TAGS}; show = ['all', 'motion', 'multiface', 'side', 'occluded', 'truncated']
    print('model                 w(frames) ' + ' '.join(f'{t:>9}' for t in show))
    for m in a.models.split(','):
        for w in [int(x) for x in a.w.split(',')]:
            s = smooth(z['s_' + m].astype(np.float64), z['vi'], z['ti'], z['k'], w)
            print(f'{m:<22}{w:>9} ' + ' '.join(f'{ap(s[tag[t]], y[tag[t]]):9.3f}' for t in show))


if __name__ == '__main__':
    main()
