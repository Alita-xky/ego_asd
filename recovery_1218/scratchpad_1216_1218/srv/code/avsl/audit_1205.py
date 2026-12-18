"""12-05 audit: (1) does the grid off-screen probability fire on the wearer's own voice, (2) where the off-screen false
positives of the tracker come from, (3) EasyCom track GT vs the ASD labels. Read-only.
怎么用: . $R/zhao_env.sh; python -m avsl.audit_1205"""
import json
import numpy as np
from collections import Counter
from .ident import load, grid_off_prob
from .track_eval import match

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; S1 = f'{R}/s1x/P7_s1'; S2 = f'{R}/temporal/P7_ctx'
T = f'{R}/ident/tracks'; G = f'{R}/ec/trackgt'


def cat(d, i):
    Tk = {int(q) for q in d['talk'][i] if q >= 0}; P = {int(q) for q in d['pid'][i] if q >= 0}; w = int(d['wpid'][i])
    vis, off, wr = bool((Tk & P) - {w}), bool(Tk - P - {w}), w in Tk
    return 'off_speech' if off else 'wearer_only' if wr and not vis else 'wearer+vis' if wr else 'vis_only' if vis else 'silence'


for src, cal_f, gt_f, full, nomem, names in [
        ('egocom', 'egocom_box2az.json', 'egocom_test_gt_v2.json', 'P7_egocom_v2', 'P7_ego_nomem', json.load(open(f'{G}/egocom_test_view_names.json'))),
        ('easycom9', 'box2az.json', 'easycom9_test_gt.json', 'P7_tr_vid', 'P7_noMem_tr', json.load(open(f'{R}/ec/meta9/view_names.json')))]:
    print('=' * 20, src, flush=True)
    d = load(src, 'test', S1, f'{S1}/idx', S2, f'{R}/ident/proj1/proj.pt', S2, 'oracle')
    cal = json.load(open(f'{G}/{cal_f}')); poff = grid_off_prob(d, cal, 0.5)
    C = np.array([cat(d, i) for i in range(len(poff))])
    for c in ['off_speech', 'wearer_only', 'wearer+vis', 'vis_only', 'silence']:
        m = C == c; print(f'  {c:12s} windows {int(m.sum()):6d}  share poff>0.5 {float((poff[m] > 0.5).mean()):.3f}  pw>0.5 {float((d["pw"][m] > 0.5).mean()):.3f}')
    pos = {(names[int(v)], int(k)): i for i, (v, k) in enumerate(zip(d['vi'], d['k']))}
    gt = json.load(open(f'{G}/{gt_f}')); F = json.load(open(f'{T}/{full}_{src}_tracks.json')); N = json.load(open(f'{T}/{nomem}_{src}_tracks.json'))
    fp = Counter(); tp = Counter(); voice = Counter(); n_off = Counter()
    for vn, L in gt.items():
        pf = {k: x for k, x in F.get(vn, [])}; pn = {k: {(q[0], q[1]) for q in x} for k, x in N.get(vn, [])}
        for k, gd in L:
            i = pos[(vn, k)]; c = cat(d, i); ign = any(x[1] is None for x in gd)
            g = [(x[0], x[1], x[3]) for x in gd if x[1] is not None]; p = pf.get(k, [])
            m, ug, up = match(g, p, 20)
            for gi, pj, e in m:
                if p[pj][2] == 'off': tp[c] += 1
            for pj in up:
                if p[pj][2] != 'off': continue
                n_off[c] += 1
                if ign: continue
                fp[c] += 1; voice[c] += (p[pj][0], p[pj][1]) not in pn.get(k, set())
    print('  off-screen dets per window type :', dict(n_off))
    print('  off-screen FP (scored)          :', dict(fp), 'total', sum(fp.values()))
    print('  ... of which voice-memory added :', dict(voice), 'total', sum(voice.values()))
    print('  off-screen TP                   :', dict(tp), 'total', sum(tp.values()))
    if src == 'easycom9':
        a = dict(gt_vis=0, gt_vis_no_face_track=0, lab_vis=0, lab_vis_not_gt=0, gt_off=0, gt_off_null=0, lab_off=0, gt_off_but_face_track=0)
        for vn, L in gt.items():
            for k, gd in L:
                i = pos[(vn, k)]; Tk = {int(q) for q in d['talk'][i] if q >= 0}; P = {int(q) for q in d['pid'][i] if q >= 0}; w = int(d['wpid'][i])
                gv = {x[0] for x in gd if x[3] == 1}; go = {x[0] for x in gd if x[3] == 0}; lv = (Tk & P) - {w}; lo = Tk - P - {w}
                a['gt_vis'] += len(gv); a['gt_vis_no_face_track'] += len(gv - P); a['lab_vis'] += len(lv); a['lab_vis_not_gt'] += len(lv - gv)
                a['gt_off'] += len(go); a['gt_off_null'] += sum(1 for x in gd if x[3] == 0 and x[1] is None); a['lab_off'] += len(lo); a['gt_off_but_face_track'] += len(go & P)
        print('  EasyCom GT vs labels:', a)
        r = json.load(open(f'{R}/ec/trackeval/P7_tr_vid.json'))['results']['20']['offscreen']; print('  EasyCom full offscreen row:', r)
