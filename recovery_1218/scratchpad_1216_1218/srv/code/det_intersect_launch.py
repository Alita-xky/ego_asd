"""Same faces, two crops (12-02): P1 stage-1 face scores on Ego4D test, annotated head boxes vs our detected faces,
scored on the pairs (det face inside an annotated box at the same 25 fps frame, intersection >= 0.6 of the det box).
Separates 'the det run only sees easier faces' from 'the det crop is better' for the 74.2 vs 76.8 gap."""
import os, sys, json, glob, numpy as np, cv2
from avsl import joint_zhao as J, train_zhao as T
from avsl.ident_gt import base_of
from avsl.temporal import index_arrays
R = J.R; IDX = f'{R}/s1x/P1_s1/idx'; E = f'{R}/ego4d'

def faces(src):
    base = base_of(src, 'test'); vi, kk, tid = index_arrays(src, 'test', IDX)
    z = np.load(f'{R}/s1x/P1_s1/test_{src}/per_sample_test.npz')
    sc = {(int(i), int(s)): float(v) for i, s, v in zip(z['face_sample'], z['face_slot'], z['face_score'])}
    out = {}; n = 0
    for i in range(len(vi)):
        V = base.views[int(vi[i])]; m = V.m; conv = os.path.basename(os.path.dirname(V.dir)); k = int(kk[i])
        for s in range(tid.shape[1]):
            t = int(tid[i, s])
            if t < 0: continue
            ti = t % 1000000; r = int(m['off'][ti] + k - m['f0'][ti]); y = int(m['speaking'][r]); v = sc.get((i, s))
            if v is None: continue
            ent = str(m['ent'][ti]) if 'ent' in m else ''
            out.setdefault((conv, k), []).append((m['boxes'][r].astype(float), y, v, ent)); n += 1
    print(src, 'faces with score', n, 'frames', len(out), flush=True); return out

A = faces('ego4d'); D = faces('ego4d_det')
kf = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f'{E}/kpsflag/*.json')}
pairs = []; used = set()
for key, dl in D.items():
    al = A.get(key, [])
    if not al: continue
    for bd, yd, sd, _ in dl:
        best, bo = -1, 0.6
        for j, (ba, ya, sa, ea) in enumerate(al):
            ix = max(0, min(bd[2], ba[2]) - max(bd[0], ba[0])) * max(0, min(bd[3], ba[3]) - max(bd[1], ba[1]))
            o = ix / max((bd[2] - bd[0]) * (bd[3] - bd[1]), 1)
            if o >= bo: best, bo = j, o
        if best >= 0 and al[best][1] >= 0:
            ba, ya, sa, ea = al[best]; pairs.append((ya, sa, sd, int(kf.get(key[0], {}).get(ea, [0, 0])[1] > 0), ba[3] - ba[1])); used.add((key, best))
P = np.array([(p[0], p[1], p[2], p[3], p[4]) for p in pairs], float)
allA = [(ya, sa, int(kf.get(key[0], {}).get(ea, [0, 0])[1] > 0), ba[3] - ba[1], (key, j) in used) for key, al in A.items() for j, (ba, ya, sa, ea) in enumerate(al) if ya >= 0]
Y = np.array([x[0] for x in allA]); S = np.array([x[1] for x in allA]); KP = np.array([x[2] for x in allA]); H = np.array([x[3] for x in allA]); U = np.array([x[4] for x in allA])
res = dict(annotated_faces=len(Y), annotated_pos=int(Y.sum()), paired=len(P), paired_pos=int(P[:, 0].sum()),
           AP_annot_all=round(T.ap(S, Y), 4), AP_annot_paired=round(T.ap(S[U], Y[U]), 4), AP_annot_unpaired=round(T.ap(S[~U], Y[~U]), 4),
           AP_det_on_pairs=round(T.ap(P[:, 2], P[:, 0]), 4), AP_annot_on_pairs=round(T.ap(P[:, 1], P[:, 0]), 4),
           unpaired_pos_share=round(float(Y[~U].sum() / max(Y.sum(), 1)), 4),
           unpaired_kps_share=round(float(KP[~U].mean()), 4), paired_kps_share=round(float(KP[U].mean()), 4))
for name, msk in (('kps', P[:, 3] == 1), ('nokps', P[:, 3] == 0)):
    if msk.sum() > 50: res[f'pairs_{name}'] = dict(n=int(msk.sum()), pos=int(P[msk, 0].sum()), AP_annot=round(T.ap(P[msk, 1], P[msk, 0]), 4), AP_det=round(T.ap(P[msk, 2], P[msk, 0]), 4))
hh = {}
for conv in {k[0] for k in A}:
    c = cv2.VideoCapture(f'{E}/v2/clips/{conv}.mp4'); hh[conv] = c.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080; c.release()
HN = np.array([(ba[3] - ba[1]) / hh[key[0]] for key, al in A.items() for j, (ba, ya, sa, ea) in enumerate(al) if ya >= 0])
for name, msk in (('paired', U), ('unpaired', ~U), ('kps', KP == 1), ('nokps', KP == 0)):
    res[f'height_{name}'] = dict(n=int(msk.sum()), median=round(float(np.median(HN[msk])), 3), p25=round(float(np.percentile(HN[msk], 25)), 3), under6pct=round(float((HN[msk] < 0.06).mean()), 3))
print('INTERSECT', json.dumps(res), flush=True)
json.dump(res, open(f'{R}/ident/det_intersect.json', 'w'), indent=1)
