"""per-view channel statistics of the 16 kHz 2-channel audio (11-30): correlation, fraction of identical samples,
level difference -> META/ch_stats.json {view_dir: {...}}; a view whose channels are (near-)identical carries no direction"""
import json, os, sys, numpy as np
from avsl import joint_zhao as J, train_zhao as T, zhao_data as ZD
import labels.common as LC
src = sys.argv[1]; c = J.SRC[src]; LC.META, LC.EGO, T.META = c['meta'], c['root'], c['meta']
convs = sorted(set(T.split('train') + T.split('val') + T.split('test')))
base = ZD.EgoComZhao(convs, train=False, K=c['K'], cache=c['cache']); out = {}
for V in base.views:
    x = np.load(os.path.join(V.dir, 'audio16k.npy'), mmap_mode='r')
    n = len(x); sel = np.arange(0, n, 7)[:2_000_000]; a = np.asarray(x[sel], np.float64)
    if a.shape[1] < 2: a = np.repeat(a[:, :1], 2, 1)
    corr = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) if a[:, 0].std() > 0 and a[:, 1].std() > 0 else 1.0
    ident = float((a[:, 0] == a[:, 1]).mean()); lvl = 10 * np.log10((a[:, 0] ** 2).mean() + 1) - 10 * np.log10((a[:, 1] ** 2).mean() + 1)
    key = os.path.relpath(V.dir, c['cache']); out[key] = {'ch_corr': round(corr, 5), 'ch_identical': round(ident, 4), 'ch_level_db': round(float(lvl), 2), 'seconds': round(n / 16000)}
    print(key, out[key], flush=True)
json.dump(out, open(os.path.join(c['meta'], 'ch_stats.json'), 'w'), indent=1)
v = np.array([o['ch_corr'] for o in out.values()]); print('CH_STATS_DONE', src, len(out), 'corr>0.999:', int((v > 0.999).sum()), 'corr>0.99:', int((v > 0.99).sum()), '0.9-0.99:', int(((v > 0.9) & (v <= 0.99)).sum()), '<0.9:', int((v <= 0.9).sum()), flush=True)
