"""One ASD table (12-01): face AP of baselines and of our runs on the SAME labelled test faces of each source.

Faces = the test samples of avsl.zhao_data (0.2 s grid, <= K faces per sample in slot order, reflections (note 2)
and unlabelled faces excluded) = what avsl.perception / train_zhao report as face_AP. Baseline scores come from the
ASD caches (<asd_cache>/<conv>/P<p>/score_<name>.npy, one row per face-frame, avsl.asd_infer / loconet_infer);
our runs from <run>/test_<src>/per_sample_test.npz (face_score in sample order, avsl.perception export / temporal).
记什么: printed table + <out> json
怎么用: python -m avsl.asd_table --srcs egocom,easycom9,ego4d --names talknet_ava,lightasd_ava,loconet_ava --runs P1:$R/s1x/P1_s1 --out $R/ident/asd_table.json
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J, train_zhao as T
from .ident_gt import base_of
from .temporal import index_arrays

R = J.R
ASD = {'egocom': f'{R}/asd_cache', 'easycom9': f'{R}/ec/asd_cache', 'ego4d': f'{R}/ego4d/asd_cache'}


def faces(src, idx):
    """labelled test faces -> sample, slot, label, (conv, p, row) per face"""
    base = base_of(src, 'test'); vi, kk, tid = index_arrays(src, 'test', idx); out = []
    for i in range(len(vi)):
        V = base.views[int(vi[i])]; m = V.m; conv = os.path.basename(os.path.dirname(V.dir)); p = int(os.path.basename(V.dir)[1:]); k = int(kk[i])
        for s in range(tid.shape[1]):
            t = int(tid[i, s])
            if t < 0: continue
            ti = t % 1000000
            if m['note'][ti] == 2: continue
            r = int(m['off'][ti] + k - m['f0'][ti]); y = int(m['speaking'][r])
            if y < 0: continue
            out.append((i, s, y, conv, p, r))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--names', default='')
    a.add_argument('--runs', default='', help='name:dir,.. with <dir>/test_<src>/per_sample_test.npz')
    a.add_argument('--idx', default=f'{R}/s1x/J4E9_W3_s1/idx'); a.add_argument('--out', default='')
    a = a.parse_args(); res = {}
    for src in a.srcs.split(','):
        F = faces(src, a.idx); y = np.array([f[2] for f in F]); res[src] = {'faces': len(F), 'speaking': int(y.sum())}
        for name in [x for x in a.names.split(',') if x]:
            sc = np.full(len(F), np.nan, np.float32); cache = {}
            for j, (i, s, _, conv, p, r) in enumerate(F):
                key = (conv, p)
                if key not in cache:
                    f = f'{ASD[src]}/{conv}/P{p}/score_{name}.npy'; cache[key] = np.load(f, mmap_mode='r') if os.path.exists(f) else None
                if cache[key] is not None and r < len(cache[key]): sc[j] = cache[key][r]
            ok = np.isfinite(sc); res[src][name] = round(T.ap(sc[ok], y[ok]), 4) if ok.all() else f'incomplete {int(ok.sum())}/{len(F)}'
        for item in [x for x in a.runs.split(',') if x]:
            name, d = item.split(':'); f = f'{d}/test_{src}/per_sample_test.npz'
            if not os.path.exists(f): res[src][name] = 'missing'; continue
            z = np.load(f); key = {(int(i), int(s)): float(v) for i, s, v in zip(z['face_sample'], z['face_slot'], z['face_score'])}
            sc = np.array([key.get((i, s), np.nan) for i, s, *_ in F]); ok = np.isfinite(sc)
            res[src][name] = round(T.ap(sc[ok], y[ok]), 4) if ok.all() else f'incomplete {int(ok.sum())}/{len(F)}'
        print('ASD', src, json.dumps(res[src]), flush=True)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
