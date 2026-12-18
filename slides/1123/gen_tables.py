"""LaTeX table bodies for the report from ./data (re-run after B/C/D finish)."""
import json, os
import numpy as np
D = 'data'; T = 'tables'; os.makedirs(T, exist_ok=True)
SHORT = {'A': 'A\\ Zhao 原版', 'B': 'B\\ DOLPHIN', 'C': 'C\\ 随机参数', 'D': 'D\\ +分离器'}
RUN = {'A': 'zhao_repro', 'B': 'B_dolphin', 'C': 'C_dolphin_rand', 'D': 'D_dolphin_sep'}
NAME = {'A': 'A\\ Zhao 原版（复现）', 'B': 'B\\ DOLPHIN', 'C': 'C\\ DOLPHIN 随机参数', 'D': 'D\\ DOLPHIN + 分离器'}
pct = lambda x: f'{100 * x:.1f}\\%'
bl = json.load(open(f'{D}/baselines.json'))['test']
rows = []
for k, lab in [('center', '不听声音：只猜画面中心'), ('largest', '不听声音：只猜最大的脸'), ('all_faces', '不听声音：所有脸都报')]:
    b = bl[k]; rows.append(f'{lab} & {b["E1_mean"]:.1f} & {b["E2_mean"]:.1f} & {pct(b["invalid_rate"])} & {pct(b["false_alarm_rate"])} & -- \\\\')
rows.append('\\midrule')
for k in 'ABCD':
    p = f'{D}/{RUN[k]}/test.json'
    if os.path.exists(p):
        t = json.load(open(p))
        r = f'{NAME[k]} & {t["E1_mean"]:.1f} & {t["E2_mean"]:.1f} & {pct(t["invalid_rate"])} & {pct(t["false_alarm_rate"])} & {t["face_AP"]:.3f} \\\\'
        if k == 'A': r = '\\textbf{' + r.replace(' & ', '} & \\textbf{', 1) if False else r
        rows.append(r)
    else:
        rows.append(f'{NAME[k]} & \\multicolumn{{5}}{{c}}{{\\color{{gray}}训练中，结束后在测试集上评一次}} \\\\')
open(f'{T}/test.tex', 'w').write('\n'.join(rows) + '\n')
vr = []
for k in 'ABCD':
    p = f'{D}/{RUN[k]}/log.jsonl'
    if not os.path.exists(p): continue
    L = [json.loads(l) for l in open(p)]; b = min(L, key=lambda e: e['loss'])
    done = os.path.exists(f'{D}/{RUN[k]}/test.json')
    vr.append(f'{SHORT[k]} & {b["epoch"] + 1}/{len(L)}{"" if done else "*"} & {b["loss"]:.3f} & {b["E1_mean"]:.1f} & {b["E2_mean"]:.1f} & {b["invalid"]} \\\\')
open(f'{T}/val.tex', 'w').write('\n'.join(vr) + '\n')
print(open(f'{T}/test.tex').read()); print(open(f'{T}/val.tex').read())

# breakdown table (faces in view) from per-sample outputs
def ap(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(y) == 0 or y.sum() == 0: return float('nan')
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())
br = []
for k in 'ABCD':
    p = f'{D}/{RUN[k]}/per_sample_test.npz'
    if not os.path.exists(p): continue
    P = np.load(p); fs = P['face_sample'].astype(int)
    one, two, zero, anyf = P['n_faces'] == 1, P['n_faces'] >= 2, P['n_faces'] == 0, P['n_faces'] >= 1
    fa = lambda s: ((P['n_pred'] > 0) & s & (P['n_gt'] == 0)).sum() / max((s & (P['n_gt'] == 0)).sum(), 1)
    br.append(f'{SHORT[k]} & {ap(P["face_score"][one[fs]], P["face_label"][one[fs]]):.3f} & {ap(P["face_score"][two[fs]], P["face_label"][two[fs]]):.3f} & {pct(fa(anyf))} & {pct(fa(zero))} \\\\')
open(f'{T}/breakdown.tex', 'w').write('\n'.join(br) + '\n'); print('\n'.join(br))
