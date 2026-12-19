"""2026-12-19 preflight before the C2 / C2_np15 trainings on huawei-modelarts3.

记什么: per source, views per split in the meta (must equal the numbers the lost box had, from the recovered
*_ident.json), the feature done marks and that features and meta rows agree; the label files training reads.
怎么用: python preflight_m3.py <R> <nshards>     prints PREFLIGHT_OK or PREFLIGHT_FAIL <reasons>, exit code 0 / 1
"""
import csv, glob, os, sys
import numpy as np

R, NS = sys.argv[1], int(sys.argv[2])
WANT = {'egocom': (131, 18, 26), 'easycom9': (19, 3, 5), 'ego4d': (350, 39, 50)}
SRC = {'egocom': (f'{R}/meta', f'{R}/dfeat_pre', f'{R}/wfeat'),
       'easycom9': (f'{R}/ec/meta9', f'{R}/ec/dfeat9', f'{R}/ec/wfeat9'),
       'ego4d': (f'{R}/ego4d/meta', f'{R}/ego4d/dfeat', f'{R}/ego4d/wfeat')}
FILES = [f'{R}/labels_out/_qa/dircheck.npz', f'{R}/labels_out/_qa/egocom_box2itd.json', f'{R}/ec/meta9/dircheck.npz',
         f'{R}/ec/trackgt/box2az.json', f'{R}/ec/meta9/az_labels.npz']
bad = []
for src, (meta, df, wf) in SRC.items():
    rows = list(csv.DictReader(open(f'{meta}/video_info.csv')))
    if 'train' in rows[0]:
        got = tuple(sum(r[s] == 'True' for r in rows) for s in ('train', 'val', 'test'))
    else:
        got = tuple(sum(r.get('split') == s for r in rows) for s in ('train', 'val', 'test'))
    print(src, 'views train/val/test', got, 'want', WANT[src], flush=True)
    if got != WANT[src]:
        bad.append(f'{src} views {got} != {WANT[src]}')
    for s in ('train', 'val', 'test'):
        fd, fv, fw = f'{df}/{s}_feats.npy', f'{df}/{s}_fvalid.npy', f'{wf}/{s}_speech.npy'   # dolphin_feats / whisper_feats outputs
        miss = [f for f in (fd, fv, fw) if not os.path.exists(f)]
        if miss:
            bad.append(f'{src} {s}: missing {miss}'); continue
        nd, nw = np.load(fd, mmap_mode='r').shape[0], np.load(fw, mmap_mode='r').shape[0]
        frac = float(np.asarray(np.load(fv, mmap_mode='r')).mean())
        print(f'  {s}: dfeat rows {nd} (valid {frac:.3f})  wfeat rows {nw}', flush=True)
        if nd != nw:
            bad.append(f'{src} {s}: dfeat rows {nd} != wfeat rows {nw}')
        if frac < 0.05:
            bad.append(f'{src} {s}: only {frac:.3f} valid dfeat rows')
for f in FILES:
    if not os.path.exists(f):
        bad.append(f'missing {f}')
print('PREFLIGHT_OK' if not bad else 'PREFLIGHT_FAIL ' + ' | '.join(bad), flush=True)
sys.exit(1 if bad else 0)
