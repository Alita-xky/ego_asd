"""Online voice embeddings for the memory table (12-25). avsl.spk_feats gives a sample the WavLM-SV window CENTRED on
its frame (2 s window -> 1 s of future audio). Here a sample at frame k takes the latest grid window that ends no later
than centre + 0.64 s (the look-ahead of every other input): grid row j covers [0.2 j - 1, 0.2 j + 1] s, so
j = floor((centre - 0.36) / 0.2); a sample whose window would start before any grid window ends (centre < 0.36 s) gets zeros.
Same rows, same order, same 512-d raw embeddings as <J.SPK[src]>/<split>_spk.npy, read from the saved spk_grid.npy
of each view; the learned projection (ident/proj1) is applied unchanged downstream.
Check: the old file is rebuilt from the same grids with the old rule (nearest centre) and must match exactly.
记什么: <J.SPK[src]>_c/<split>_spk.npy  (avsl.ident reads it with AVSL_SPK_SUFFIX=_c)
怎么用: python -m avsl.spk_causal --srcs egocom,easycom9,ego4d,ego4d_det --splits val,test
"""
import argparse, os
import numpy as np
from . import joint_zhao as J
from .ident_gt import base_of
from .zhao_data import FPS

HOP, HALF, LOOK = 0.2, 1.0, 0.64


def main():
    g = argparse.ArgumentParser(); g.add_argument('--srcs', default='egocom,easycom9,ego4d,ego4d_det'); g.add_argument('--splits', default='val,test')
    a = g.parse_args()
    for src in a.srcs.split(','):
        for split in a.splits.split(','):
            if split == 'val' and J.SRC[src].get('noval'): continue
            old_f = f'{J.SPK[src]}/{split}_spk.npy'
            if not os.path.exists(old_f): print('SKIP no', old_f, flush=True); continue
            old = np.load(old_f, mmap_mode='r'); base = base_of(src, split); assert len(base.index) == len(old), (len(base.index), old.shape)
            new = np.zeros(old.shape, np.float16); chk = np.zeros(old.shape, np.float16); grids = {}; nz = 0
            for i, (vi, k) in enumerate(base.index):
                if vi not in grids: grids[vi] = np.load(os.path.join(base.views[vi].dir, 'spk_grid.npy'))
                gr = grids[vi]; c = (k + 0.5) / FPS
                chk[i] = gr[min(max(int(round(c / HOP)), 0), len(gr) - 1)]                  # avsl.spk_feats.sample_row
                j = int(np.floor((c - (HALF - LOOK)) / HOP + 1e-9))
                if j >= 0: new[i] = gr[min(j, len(gr) - 1)]
                else: nz += 1
            same = bool(np.array_equal(chk, np.asarray(old)))
            os.makedirs(f'{J.SPK[src]}_c', exist_ok=True); np.save(f'{J.SPK[src]}_c/{split}_spk.npy', new)
            print(f'SPK_CAUSAL {src} {split} rows {len(new)} zero_rows {nz} old_rule_matches {same}', flush=True)
            assert same, 'grid files do not reproduce the old features'


if __name__ == '__main__':
    main()
