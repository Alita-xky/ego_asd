"""EasyCom with the ASL papers' training set: train on sessions 4-12 (9 sessions), test on 1-3 (Jiang CVPR22, MuST ECCV24).

Sessions 4 and 12 were our validation set (checkpoint picking). Here they are training data too; 'val' stays = 4, 12 only
so that train_zhao runs, its val loss and best_ep checkpoints mean nothing. The checkpoint used is the last epoch, and the
number of epochs is fixed beforehand from the 7-session runs (validated best epoch per config), never from the test set.
Feature rows (DOLPHIN, Whisper) are per sample in EgoComZhao(split) order, so the new train rows are copied from the old
train / val files by (view, frame) -- the features themselves do not depend on the split.
记什么: $E/meta9 (video_info.csv with S04/S12 train=True; timelines, dircheck copied; parts linked),
        $E/dfeat9/train_{feats,fvalid}.npy, $E/wfeat9/train_speech.npy (val/test: links to the old files)
怎么用: E=$R/ec EGO_META=$E/meta AVSL_CACHE=$E/avsl_cache python -m avsl.ec_split9
"""
import csv, os, shutil
import numpy as np
from .zhao_data import EgoComZhao

E = os.environ['E']; SM, DM = f'{E}/meta', f'{E}/meta9'
rows = list(csv.DictReader(open(f'{SM}/video_info.csv')))
cv = lambda name, rr: sorted({r['conversation_id'] for r in rr if r[name] == 'True'})
old_tr, old_va = cv('train', rows), cv('val', rows)
os.makedirs(DM, exist_ok=True)
for f in ('timelines.json', 'dircheck.npz'): shutil.copy(f'{SM}/{f}', DM)
if not os.path.exists(f'{DM}/parts'): os.symlink(f'{SM}/parts', f'{DM}/parts')
new = [dict(r, train='True') if r['val'] == 'True' else r for r in rows]
with open(f'{DM}/video_info.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(new)
new_tr = cv('train', new)
print('old train', old_tr, '\nold val', old_va, '\nnew train', new_tr, flush=True)


def keys(convs):
    d = EgoComZhao(convs, train=False)
    return [(os.path.dirname(d.views[vi].frames.filename), int(k)) for vi, k in d.index]


ktr, kva, knew = keys(old_tr), keys(old_va), keys(new_tr)
src = {k: ('train', i) for i, k in enumerate(ktr)}; src.update({k: ('val', i) for i, k in enumerate(kva)})
assert len(knew) == len(ktr) + len(kva) == len(src) and all(k in src for k in knew), (len(knew), len(ktr), len(kva))
for d, names in ((f'{E}/dfeat', ['feats', 'fvalid']), (f'{E}/wfeat', ['speech'])):
    o = d + '9'; os.makedirs(o, exist_ok=True)
    for nm in names:
        A = {s: np.load(f'{d}/{s}_{nm}.npy', mmap_mode='r') for s in ('train', 'val')}
        assert len(A['train']) == len(ktr) and len(A['val']) == len(kva), (nm, A['train'].shape, A['val'].shape)
        out = np.lib.format.open_memmap(f'{o}/train_{nm}.npy', 'w+', A['train'].dtype, (len(knew),) + A['train'].shape[1:])
        for s in ('train', 'val'):
            inew = np.array([i for i, k in enumerate(knew) if src[k][0] == s]); iold = np.array([src[knew[i]][1] for i in inew])
            out[inew] = A[s][iold]
        out.flush()
        for s in ('val', 'test'):
            if not os.path.exists(f'{o}/{s}_{nm}.npy'): os.symlink(f'{d}/{s}_{nm}.npy', f'{o}/{s}_{nm}.npy')
        print(nm, 'train rows', len(knew), out.shape, out.dtype, flush=True)
# spot check: a few new rows equal their source rows
rng = np.random.default_rng(0); F = np.load(f'{E}/dfeat9/train_feats.npy', mmap_mode='r'); bad = 0
for i in rng.choice(len(knew), 200, replace=False):
    s, j = src[knew[i]]; bad += int(not np.array_equal(F[i], np.load(f'{E}/dfeat/{s}_feats.npy', mmap_mode='r')[j]))
print('SPLIT9', 'OK' if bad == 0 else f'FAIL {bad}', 'train samples', len(knew), '(old train', len(ktr), '+ val', len(kva), ')')
