"""coverage of direction labels per split (no audio reads)"""
import json, os, numpy as np
from avsl.zhao_data import EgoComZhao
from avsl.train_zhao import split
R = os.environ['R']
out = {}
for name in ['train', 'val', 'test']:
    ds = EgoComZhao(split(name), dirlab=R + '/labels_out/_qa/dircheck.npz')
    n = len(ds.index); lab = vis = 0; st = np.zeros(4, int)
    for vi, k in ds.index:
        V = ds.views[vi]; t = V.dl.get(k)
        if t: lab += 1; vis += t[1] == 1
        w, o = int(V.m['wearer'][k]) == 1, int(V.m['offscreen'][k]) == 1
        st[1 if w else 3 if o else 0] += 1
    out[name] = {'samples': n, 'with_dir': lab, 'dir_frac': round(lab / n, 3), 'dir_outside': lab - vis,
                 'state_counts_ignoring_visible(nobody,wearer,-,outside)': st.tolist()}
print(json.dumps(out, indent=1))
