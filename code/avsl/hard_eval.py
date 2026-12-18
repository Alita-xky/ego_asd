"""Face-level ASD comparison on the EgoCom test split, overall and per hard scenario, for our runs and ASD baselines.

Every model is scored on exactly the face-frames that train_zhao.evaluate() uses for face_AP (test samples = every
5th frame, <= 4 faces per sample, faces with a label). Hard scenarios (tags of the sample the face is in):
  offscreen  someone outside the picture speaks          wearer   the camera wearer speaks
  overlap    >= 2 people speak (wearer + outside + visible, from frames_P<p>.csv)
  motion     fastest 10 % head turning (|horizontal image shift|, avsl_runs/motion_test.npz)
  multiface  >= 2 faces in the picture                  small    face box height < 10 % of the frame height
Face-level proxies (11-25; rules, not human labels -- check a random sample by eye before reporting):
  side       turned-away face: |nose x - eye-midpoint x| / eye distance >= 0.6 (about >= 45 deg yaw), detected frames
  occluded   face not detected in this frame (track interpolated) or detector score < 0.6
  faceover   another face's box covers > 20 % of the smaller of the two boxes in the same frame
  truncated  box touches the image border
Metrics per subset: AP, and the false-alarm rate on non-speaking faces at the threshold that gives 90 % recall on the
whole test set (fa@r90; comparable across subsets that have few speaking faces).
记什么: <runs>/hard_eval.json + a printed table.
怎么用: python -m avsl.hard_eval --runs $R/avsl_runs
"""
import argparse, csv, json, os, re
import numpy as np
from .zhao_data import EgoComZhao, View
from .train_zhao import split, ap
from .asd_crops import ASD_CACHE, CACHE
from labels.common import conv_info, OUT, WORK

RUNS = [('A_zhao', 'zhao_repro'), ('B_dolphin', 'B_dolphin'), ('C_rand', 'C_dolphin_rand'), ('D_sep', 'D_dolphin_sep'),
        ('E_state_l1', 'E_state'), ('F_dir_l1', 'F_state_dir'), ('E_state_l01', 'E_state_l01'), ('F_dir_l01', 'F_state_dir_l01'),
        ('G1_face', 'G1_face'), ('G2_face_state', 'G2_face_state'), ('G3_face_dir', 'G3_face_dir'),
        ('G3_s2', 'G3_s2'), ('G3_s3', 'G3_s3'), ('W3_s1', 'W3_s1'), ('W3_s2', 'W3_s2'), ('W3_s3', 'W3_s3'),
        ('X3_s1', 'X3_s1'), ('X3_s2', 'X3_s2'), ('X3_s3', 'X3_s3')]
TAGS = ['all', 'offscreen', 'wearer', 'overlap', 'motion', 'multiface', 'small', 'side', 'occluded', 'faceover', 'truncated']


def entries():
    """face entries in evaluate() order + sample tags."""
    convs = split('test'); ds = EgoComZhao(convs, train=False)
    vkeys = [(c, p) for c in convs for p in conv_info(c)['cams'] if os.path.exists(os.path.join(CACHE, c, f'P{p}', 'meta.npz'))]
    assert len(vkeys) == len(ds.views)
    nspk = {}
    for vi, (c, p) in enumerate(vkeys):
        rows = list(csv.DictReader(open(os.path.join(OUT, c, f'frames_P{p}.csv'))))
        ids = lambda s: set(re.findall(r'\d+', s or ''))
        nspk[vi] = np.array([int(r['wearer_speaking'] == '1') + len(ids(r['offscreen_who']) | ids(r['visible_speaking'])) for r in rows])
    E = {k: [] for k in ('sample', 'vi', 'ti', 'k', 'row', 'label', 'h', 'side', 'occluded', 'faceover', 'truncated')}
    S = {k: [] for k in ('offscreen', 'wearer', 'overlap', 'nfaces')}
    fz = {}
    def ftrack(vi, ti):                                   # labelling-stage track (det flags, scores, 5 keypoints)
        if vi not in fz:
            c, p = vkeys[vi]; f = os.path.join(OUT, c, 'work', f'faces_P{p}.npz')
            fz[vi] = np.load(f if os.path.exists(f) else os.path.join(WORK, c, f'faces_P{p}.npz'), allow_pickle=True)['tracks']
        return fz[vi][int(str(ds.views[vi].m['tid'][ti]).split('_T')[1])]
    for i, (vi, k) in enumerate(ds.index):
        V = ds.views[vi]; m = V.m
        tis = sorted(V.at.get(k, []), key=lambda ti: (m['note'][ti] == 2, ti))[:ds.K]
        S['offscreen'].append(int(m['offscreen'][k]) == 1); S['wearer'].append(int(m['wearer'][k]) == 1)
        S['overlap'].append(k < len(nspk[vi]) and nspk[vi][k] >= 2); S['nfaces'].append(len(tis))
        for ti in tis:
            r = int(m['off'][ti] + k - m['f0'][ti]); lab = max(int(m['speaking'][r]), -1) if m['note'][ti] != 2 else -1
            if lab < 0: continue
            bx = m['boxes'][r]; t = ftrack(vi, ti); j = int(np.searchsorted(t['frames'], k))
            ok = j < len(t['frames']) and t['frames'][j] == k
            det = bool(t['det'][j]) if ok else False; sc = float(t['score'][j]) if ok else 0.0
            side = False
            if ok and det and np.isfinite(t['kps'][j]).all():
                le, re_, no = t['kps'][j][0], t['kps'][j][1], t['kps'][j][2]
                side = abs(no[0] - (le[0] + re_[0]) / 2) / max(abs(re_[0] - le[0]), 1.0) >= 0.6
            fo = False
            for u in V.at.get(k, []):                     # all faces in the frame, not only the 4 scored slots
                if u == ti: continue
                ob = m['boxes'][int(m['off'][u] + k - m['f0'][u])]
                iw = min(bx[2], ob[2]) - max(bx[0], ob[0]); ih = min(bx[3], ob[3]) - max(bx[1], ob[1])
                small_a = min((bx[2] - bx[0]) * (bx[3] - bx[1]), (ob[2] - ob[0]) * (ob[3] - ob[1]))
                if iw > 0 and ih > 0 and iw * ih > 0.2 * max(small_a, 1.0): fo = True; break
            tr = bx[0] <= 1 or bx[1] <= 1 or bx[2] >= V.W - 1 or bx[3] >= V.H - 1
            for key, v in (('sample', i), ('vi', vi), ('ti', ti), ('k', k), ('row', r), ('label', lab), ('h', (bx[3] - bx[1]) / V.H),
                           ('side', side), ('occluded', (not det) or sc < 0.6), ('faceover', fo), ('truncated', tr)):
                E[key].append(v)
    E = {k: np.array(v) for k, v in E.items()}; S = {k: np.array(v) for k, v in S.items()}
    return ds, vkeys, E, S


def main():
    a = argparse.ArgumentParser(); a.add_argument('--runs', required=True)
    a.add_argument('--baselines', default='lightasd_ava,lightasd_talkset,lightasd_ft')
    a.add_argument('--list', default='')                     # name:dir,name:dir (other datasets, e.g. EasyCom runs)
    a.add_argument('--out', default='', help='folder for hard_eval.json / hard_eval_scores.npz (default --runs)')
    a = a.parse_args()
    global RUNS
    if a.list: RUNS = [tuple(x.split(':')) for x in a.list.split(',')]
    ds, vkeys, E, S = entries(); smp = E['sample']
    mv = np.abs(np.load(os.path.join(a.runs, 'motion_test.npz'))['shift_w_per_s'])
    thr_m = np.nanpercentile(mv, 90)
    tag = {'all': np.ones(len(smp), bool), 'offscreen': S['offscreen'][smp], 'wearer': S['wearer'][smp],
           'overlap': S['overlap'][smp], 'motion': np.nan_to_num(mv[smp]) >= thr_m, 'multiface': S['nfaces'][smp] >= 2,
           'small': E['h'] < 0.10, 'side': E['side'], 'occluded': E['occluded'], 'faceover': E['faceover'],
           'truncated': E['truncated']}
    scores = {}
    for name, d in RUNS:
        f = os.path.join(a.runs, d, 'per_sample_test.npz')
        if not os.path.exists(f): print('missing', f); continue
        z = np.load(f)
        if len(z['face_score']) != len(smp) or not np.array_equal(z['face_label'].astype(int), E['label']):
            print('ORDER MISMATCH', name, len(z['face_score']), len(smp)); continue
        scores[name] = z['face_score']
        if 'p_visible' in z.files and np.isfinite(z['p_visible']).all():
            scores[name + '_gated'] = z['face_score'] * z['p_visible'][smp]
    # Light-ASD as stored by the labelling run (TalkSet-finetuned weights, view's own audio)
    st = np.full(len(smp), np.nan); cache = {}
    for j in range(len(smp)):
        c, p = vkeys[E['vi'][j]]
        if (c, p) not in cache:
            fz = os.path.join(OUT, c, 'work', f'faces_P{p}.npz')
            if not os.path.exists(fz): fz = os.path.join(WORK, c, f'faces_P{p}.npz')
            cache[(c, p)] = np.load(fz, allow_pickle=True)['tracks'] if os.path.exists(fz) else None
        tr = cache[(c, p)]
        if tr is None: continue
        t = tr[int(str(ds.views[E['vi'][j]].m['tid'][E['ti'][j]]).split('_T')[1])]
        idx = np.searchsorted(t['frames'], E['k'][j])
        if idx < len(t['frames']) and t['frames'][idx] == E['k'][j]: st[j] = t['asd'][idx]
    if np.isfinite(st).all(): scores['LightASD_stored'] = st
    else: print('LightASD_stored incomplete', int(np.isfinite(st).sum()), len(st))
    for b in [x for x in a.baselines.split(',') if x]:
        sc = np.full(len(smp), np.nan); ok = True
        for vi, (c, p) in enumerate(vkeys):
            f = os.path.join(ASD_CACHE, c, f'P{p}', f'score_{b}.npy')
            sel = E['vi'] == vi
            if not sel.any(): continue
            if not os.path.exists(f): ok = False; break
            sc[sel] = np.load(f)[E['row'][sel]]
        if ok and np.isfinite(sc).all(): scores[b] = sc
        else: print('baseline not ready', b)
    y = E['label']; res = {'n': {t: [int(tag[t].sum()), int(y[tag[t]].sum())] for t in TAGS}, 'models': {}}
    for name, s in scores.items():
        pos = np.sort(s[y == 1]); thr = pos[int(0.10 * len(pos))]          # 90 % of speaking faces score >= thr
        r = {}
        for t in TAGS:
            sel = tag[t]; neg = sel & (y == 0)
            r[t] = {'AP': ap(s[sel], y[sel]), 'fa_r90': float((s[neg] >= thr).mean()) if neg.any() else None}
        res['models'][name] = r
    od = a.out or a.runs; os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, 'hard_eval.json'), 'w'), indent=1)
    conv = np.array([vkeys[v][0] for v in E['vi']])            # per-face scores + tags for hard_boot.py
    np.savez(os.path.join(od, 'hard_eval_scores.npz'), conv=conv, label=y, vi=E['vi'], ti=E['ti'], k=E['k'],
             **{'tag_' + t: tag[t] for t in TAGS},
             **{'s_' + n: s for n, s in scores.items()})
    print('subset sizes (faces, speaking):', res['n'])
    print('AP        ' + ' '.join(f'{t:>9}' for t in TAGS))
    for name, r in res['models'].items():
        print(f'{name:<22}' + ' '.join(f'{(r[t]["AP"] or float("nan")):9.3f}' for t in TAGS))
    print('fa@r90    ' + ' '.join(f'{t:>9}' for t in TAGS))
    for name, r in res['models'].items():
        print(f'{name:<22}' + ' '.join(f'{(r[t]["fa_r90"] if r[t]["fa_r90"] is not None else float("nan")):9.3f}' for t in TAGS))


if __name__ == '__main__':
    main()
