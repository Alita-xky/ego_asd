import os, numpy as np, torch
from scipy.stats import spearmanr
from avsl.zhao_data import EgoComZhao
from avsl.train_zhao import split, gcc_itd
R = os.environ['R']
ds = EgoComZhao(split('val'), dirlab=R + '/labels_out/_qa/dircheck.npz')
idx = [i for i, (vi, k) in enumerate(ds.index) if k in ds.views[vi].dl]
rng = np.random.default_rng(0); idx = rng.choice(idx, 1500, replace=False)
T, Rf, Vs = [], [], []
for i in idx:
    vi, k = ds.index[i]; V = ds.views[vi]; t, v = V.dl[k]
    g = torch.from_numpy(ds.audio(V, k))[None]
    T.append(t); Rf.append(float(gcc_itd(g)[0])); Vs.append(v)
T, Rf, Vs = map(np.array, (T, Rf, Vs)); s = np.abs(T) >= 0.05
print('n', len(T), 'side', int(s.sum()), 'spearman', round(spearmanr(T, Rf).correlation, 3),
      'lr_agree', round(float(np.mean(np.sign(T[s]) == np.sign(Rf[s]))), 3), 'mae', round(float(np.abs(T - Rf).mean()), 4),
      'mae_flipped', round(float(np.abs(T + Rf).mean()), 4))
print('label itd pct', np.percentile(T, [5, 25, 50, 75, 95]).round(3), 'ref pct', np.percentile(Rf, [5, 25, 50, 75, 95]).round(3))
