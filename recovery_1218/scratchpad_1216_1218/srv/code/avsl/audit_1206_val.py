"""12-06: off-screen speech detector choice on VAL (no test data): S1 state head (cand) vs grid peak, per window type.
EgoCom grid uses the measured box->ITD calibration (labels_out/_qa/egocom_box2itd.json). 怎么用: python -m avsl.audit_1206_val"""
import json
import numpy as np
from sklearn.metrics import average_precision_score
from .ident import load, grid_off_prob

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; S1 = f'{R}/s1x/P7_s1'


def cat(d, i):
    Tk = {int(q) for q in d['talk'][i] if q >= 0}; P = {int(q) for q in d['pid'][i] if q >= 0}; w = int(d['wpid'][i])
    vis, off, wr = bool((Tk & P) - {w}), bool(Tk - P - {w}), w in Tk
    return 'off_speech' if off else 'wearer_only' if wr and not vis else 'wearer+vis' if wr else 'vis_only' if vis else 'silence'


for src, cal_f in [('easycom9', f'{R}/ec/trackgt/box2az.json'), ('egocom', f'{R}/labels_out/_qa/egocom_box2itd.json')]:
    d = load(src, 'val', S1, f'{S1}/idx', '', '', '', 'oracle')
    C = np.array([cat(d, i) for i in range(len(d['poff']))]); y = C == 'off_speech'
    for nm, p in [('cand', np.asarray(d['poff'])), ('grid', grid_off_prob(d, json.load(open(cal_f)), 0.5))]:
        print(f'{src} val {nm}: AP {average_precision_score(y, p):.3f} (base {y.mean():.3f})  fire>0.5 by type',
              {c: round(float((p[C == c] > 0.5).mean()), 3) for c in ['off_speech', 'wearer_only', 'vis_only', 'silence']}, flush=True)
