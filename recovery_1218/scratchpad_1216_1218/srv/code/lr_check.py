"""per-recording left/right agreement between the raw GCC-PHAT peak side and the direction labels (11-30 L/R check)"""
import numpy as np, torch, os, sys
from avsl import joint_zhao as J, train_zhao as T, zhao_data as ZD
import labels.common as LC
def per_conv(src, swap, per=60):
    c = J.SRC[src]; LC.META, LC.EGO, T.META = c['meta'], c['root'], c['meta']
    convs = sorted(set(T.split('train') + T.split('val') + T.split('test')))
    base = ZD.EgoComZhao(convs, train=False, K=c['K'], cache=c['cache'], dirlab=c['dirlab']); base.swap_lr = swap
    byv = {}
    for i, (vi, k) in enumerate(base.index):
        V = base.views[vi]; itd, _ = V.dl.get(k, (np.nan, -1))
        if np.isfinite(itd) and abs(itd) >= 0.05: byv.setdefault(vi, []).append((k, itd))
    rng = np.random.default_rng(0); rows = []
    for vi, L in sorted(byv.items()):
        V = base.views[vi]; sel = [L[j] for j in rng.permutation(len(L))[:per]]; ok = 0; lags = []
        for k, itd in sel:
            ref = float(T.gcc_itd(torch.from_numpy(base.audio(V, k))[None])[0]); ok += int(np.sign(ref) == np.sign(itd)); lags.append(abs(ref))
        name = os.path.basename(os.path.dirname(V.dir)) + '/' + os.path.basename(V.dir)
        rows.append((name, len(L), round(ok / len(sel), 2), round(float(np.mean(lags)), 3))); print('  ', rows[-1], flush=True)
    return rows
for src, swap in (('egocom', False), ('easycom', False)):
    rows = per_conv(src, swap); a = np.array([r[2] for r in rows])
    print(src, 'views', len(rows), 'agreement: mean', round(float(a.mean()), 3), '<0.3:', int((a < 0.3).sum()), '0.3-0.7:', int(((a >= 0.3) & (a <= 0.7)).sum()), '>0.7:', int((a > 0.7).sum()), flush=True)
print('LR_CHECK_DONE', flush=True)
