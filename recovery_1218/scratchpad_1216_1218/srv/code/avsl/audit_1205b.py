"""12-05 audit b: cand state-head off-screen probability per window type (read-only). 怎么用: python -m avsl.audit_1205b"""
import numpy as np
from .ident import load
from .audit_1205 import cat
R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; S1 = f'{R}/s1x/P7_s1'; S2 = f'{R}/temporal/P7_ctx'
for src in ['easycom9', 'egocom']:
    d = load(src, 'test', S1, f'{S1}/idx', S2, f'{R}/ident/proj1/proj.pt', S2, 'oracle')
    C = np.array([cat(d, i) for i in range(len(d['poff']))]); y = C == 'off_speech'
    print(src, 'cand poff>0.5 by window type:', {c: round(float((d['poff'][C == c] > 0.5).mean()), 3) for c in ['off_speech', 'wearer_only', 'wearer+vis', 'vis_only', 'silence']})
    from sklearn.metrics import average_precision_score
    print(src, 'cand poff AP for off-screen speech', round(average_precision_score(y, d['poff']), 3), 'base rate', round(float(y.mean()), 3))
