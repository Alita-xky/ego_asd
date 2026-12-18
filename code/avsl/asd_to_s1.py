"""Off-the-shelf ASD scores (avsl.asd_infer / avsl.loconet_infer, one logit per face-frame of the asd_cache) as a stage-1
export dir, so the identity step and the tracking metric run on a baseline exactly as on ours (12-04, glue for the ASD
rows of the tracking table). The baseline knows nothing about the wearer or off-screen speech: cand logits are set to
-20 (p = 0). Everything else (boxes, slots, index, direction output) is linked from the reference export, so the
baseline's visible heads sit in the same slots and get the same face linking (--link arc) as ours.
记什么: <out>/easycom9_<split>_fl.npy (+ st.npy of -20) and symlinks f,a,s,dr,fvalid,flabel,box -> <ref>; idx -> <ref>/idx
怎么用: python -m avsl.asd_to_s1 --src easycom9 --split test --score talknet_ava --ref $R/s1x/P1_s1 --out $R/s1x/ASD_talknet_ava
        python -m avsl.ident --srcs easycom9 --s1 $R/s1x/ASD_talknet_ava --idx $R/s1x/P1_s1/idx --link arc --mem none --out .. --name .. --save_tracks ..
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J
from .ident_gt import base_of
from .temporal import index_arrays, K

R = J.R


def main():
    a = argparse.ArgumentParser(); a.add_argument('--src', default='easycom9'); a.add_argument('--split', default='test')
    a.add_argument('--score', required=True, help='score_<name>.npy of the asd_cache'); a.add_argument('--ref', default=f'{R}/s1x/P1_s1')
    a.add_argument('--asd_cache', default=os.environ.get('ASD_CACHE', f'{R}/ec/asd_cache')); a.add_argument('--out', required=True)
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    base = base_of(a.src, a.split); vi, kk, tid = index_arrays(a.src, a.split, f'{a.ref}/idx')
    ref_fl = np.load(f'{a.ref}/{a.src}_{a.split}_fl.npy', mmap_mode='r'); fl = np.full(ref_fl.shape, -20.0, np.float32)
    sc = {}; n_ok = n_nan = n_slot = 0
    for i in range(len(vi)):
        v = int(vi[i]); V = base.views[v]
        if v not in sc:
            d = os.path.join(a.asd_cache, os.path.basename(os.path.dirname(V.dir)), os.path.basename(V.dir), f'score_{a.score}.npy')
            sc[v] = np.load(d) if os.path.exists(d) else None
            if sc[v] is None: print('MISSING', d, flush=True)
        for s in range(K):
            t = int(tid[i, s])
            if t < 0: continue
            n_slot += 1; ti = t - v * 1000000; m = V.m; row = int(m['off'][ti]) + int(kk[i]) - int(m['f0'][ti])
            x = sc[v][row] if sc[v] is not None and 0 <= row < len(sc[v]) else np.nan
            if np.isfinite(x): fl[i, s] = float(x); n_ok += 1
            else: n_nan += 1
    np.save(f'{a.out}/{a.src}_{a.split}_fl.npy', fl)
    st = np.full(np.load(f'{a.ref}/{a.src}_{a.split}_st.npy', mmap_mode='r').shape, -20.0, np.float32); np.save(f'{a.out}/{a.src}_{a.split}_st.npy', st)
    for n in ('f', 'a', 's', 'dr', 'fvalid', 'flabel', 'box'):
        dst = f'{a.out}/{a.src}_{a.split}_{n}.npy'
        if not os.path.exists(dst): os.symlink(f'{a.ref}/{a.src}_{a.split}_{n}.npy', dst)
    if not os.path.exists(f'{a.out}/idx'): os.symlink(f'{a.ref}/idx', f'{a.out}/idx')
    rep = dict(score=a.score, slots=n_slot, scored=n_ok, unscored=n_nan, out=a.out); json.dump(rep, open(f'{a.out}/{a.src}_{a.split}_asd_to_s1.json', 'w'))
    print('ASD_TO_S1', json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
