"""Where do we win / fail (12-02)? Face AP of our run and the joint-trained rivals on the SAME labelled test faces, split by
condition: face height, visible faces in the window, speakers at once (faces + wearer + outside), outside / wearer voice
present, length of the speech run a positive belongs to (short interjections: recall at a threshold matched to 10 % false
positives on the silent faces of that source), Ego4D tracks with / without face keypoints. Plus ours only: outside /
wearer AP by condition and (EasyCom) angle error of the direction head by condition.
Faces and rival scores exactly as avsl.asd_table; conditions from the stage-1 export arrays (<s1>/<src>_test_*.npy).
记什么: printed COND lines + <out> json {src: {overall, by: {cond: {bin: {n, pos, method: AP}}}, runs: {...}, off/wearer/angle}}
怎么用: python -m avsl.cond_analysis --s1 $R/s1x/P1_s1 --ctx $R/temporal/P1_ctx --names talknet_ft_joint,lightasd_ft_joint --out $R/ident/cond_P1.json
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J, train_zhao as T
from .asd_table import faces, ASD
from .ident_gt import base_of, conv_cam
from .temporal import index_arrays

R = J.R
HBIN = [(0, 0.08, 'h<8%'), (0.08, 0.16, 'h8-16%'), (0.16, 9, 'h>=16%')]
RBIN = [(0, 3, 'run<=0.6s'), (3, 10, 'run0.6-2s'), (10, 10 ** 9, 'run>2s')]


def ap_by(sel_bins, sc, y):
    out = {}
    for name, sel in sel_bins:
        if sel.sum() < 50 or y[sel].sum() < 10 or (y[sel] == 0).sum() < 10: continue
        out[name] = dict(n=int(sel.sum()), pos=int(y[sel].sum()), **{m: round(T.ap(s[sel], y[sel]), 4) for m, s in sc.items()})
    return out


def run_len(m, ti, r):
    """length (0.2 s steps) of the speaking run of row r inside track ti"""
    a, b = int(m['off'][ti]), int(m['off'][ti] + m['len'][ti]); sp = m['speaking'][a:b]; j = r - a
    lo = j
    while lo > 0 and sp[lo - 1] == 1: lo -= 1
    hi = j
    while hi + 1 < len(sp) and sp[hi + 1] == 1: hi += 1
    return hi - lo + 1


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--s1', default=f'{R}/s1x/P1_s1')
    a.add_argument('--ctx', default=f'{R}/temporal/P1_ctx'); a.add_argument('--names', default='talknet_ft_joint,lightasd_ft_joint')
    a.add_argument('--idx', default=f'{R}/s1x/J4E9_W3_s1/idx'); a.add_argument('--fpr', type=float, default=0.1); a.add_argument('--out', default='')
    a = a.parse_args(); res = {}
    for src in a.srcs.split(','):
        base = base_of(src, 'test'); F = faces(src, a.idx); n = len(F)
        I = np.array([f[0] for f in F]); S = np.array([f[1] for f in F]); y = np.array([f[2] for f in F])
        sc = {}
        z = np.load(f'{a.ctx}/test_{src}/per_sample_test.npz')
        key = {(int(i), int(s)): j for j, (i, s) in enumerate(zip(z['face_sample'], z['face_slot']))}
        jj = np.array([key[(int(i), int(s))] for i, s in zip(I, S)])
        sc['ours'] = z['face_score'][jj].astype(np.float32); sc['ours_s1'] = z['face_score_s1'][jj].astype(np.float32)
        for name in [x for x in a.names.split(',') if x]:
            v = np.full(n, np.nan, np.float32); cache = {}
            for j, (i, s, _, conv, p, r) in enumerate(F):
                if (conv, p) not in cache: cache[(conv, p)] = np.load(f'{ASD[src]}/{conv}/P{p}/score_{name}.npy', mmap_mode='r')
                v[j] = cache[(conv, p)][r]
            assert np.isfinite(v).all(), name; sc[name] = v
        # window-level conditions
        fl = np.load(f'{a.s1}/{src}_test_flabel.npy'); fv = np.load(f'{a.s1}/{src}_test_fvalid.npy')
        off = np.load(f'{a.s1}/{src}_test_off.npy').astype(int); wea = np.load(f'{a.s1}/{src}_test_wearer.npy').astype(int)
        box = np.asarray(np.load(f'{a.s1}/{src}_test_box.npy', mmap_mode='r'), np.float32)
        nface = (fv & (fl >= 0)).sum(1); nspk = (fl == 1).sum(1) + (wea == 1) + (off == 1)
        h = box[I, S, 3] - box[I, S, 1]; nf = nface[I]; ns = nspk[I]; of = off[I]; we = wea[I]
        vi, kk, tid = index_arrays(src, 'test', a.idx)
        rl = np.zeros(n, int)
        for j, (i, s, yy, conv, p, r) in enumerate(F):
            if yy == 1: rl[j] = run_len(base.views[int(vi[i])].m, int(tid[i, s]) % 1000000, r)
        by = {}
        by['face_height'] = ap_by([(nm, (h >= lo) & (h < hi)) for lo, hi, nm in HBIN], sc, y)
        by['faces_in_window'] = ap_by([('1', nf == 1), ('2', nf == 2), ('3+', nf >= 3)], sc, y)
        by['speakers_at_once'] = ap_by([('1', ns == 1), ('2+', ns >= 2)], sc, y)
        by['outside_voice'] = ap_by([('no', of == 0), ('yes', of == 1)], sc, y)
        by['wearer_voice'] = ap_by([('no', we == 0), ('yes', we == 1)], sc, y)
        by['silent_face_while_other_speaks'] = ap_by([('other_face', (y == 0) & ((ns - of - we) >= 1) | (y == 1)),
                                                    ('wearer_or_outside_only', (y == 0) & ((ns - of - we) == 0) & (ns >= 1) | (y == 1)),
                                                    ('nobody', (y == 0) & (ns == 0) | (y == 1))], sc, y)
        if src.startswith('ego4d'):
            E4D = os.path.dirname(ASD[src]); flag = {}
            for V in base.views:
                conv, _ = conv_cam(V); f = f'{E4D}/kpsflag/{conv}.json'
                if os.path.exists(f): flag[conv] = {k: v[1] > 0 for k, v in json.load(open(f)).items()}
            kp = np.full(n, -1)
            for j, (i, s, _, conv, p, r) in enumerate(F):
                m = base.views[int(vi[i])].m; e = str(m['ent'][int(tid[i, s]) % 1000000]); d = flag.get(conv)
                if d is not None and e in d: kp[j] = int(d[e])
            by['keypoints'] = ap_by([('kps', kp == 1), ('nokps', kp == 0)], sc, y); by['keypoints']['unflagged'] = int((kp < 0).sum())
        # short runs: recall at matched false-positive rate
        thr = {m: float(np.quantile(s[y == 0], 1 - a.fpr)) for m, s in sc.items()}
        rec = {}
        for lo, hi, nm in RBIN:
            sel = (y == 1) & (rl > lo) & (rl <= hi) if lo else (y == 1) & (rl <= hi)
            if sel.sum() < 10: continue
            rec[nm] = dict(pos=int(sel.sum()), **{m: round(float((s[sel] > thr[m]).mean()), 4) for m, s in sc.items()})
        by['recall_by_run_length@fpr%.2f' % a.fpr] = rec
        # ours only: outside / wearer AP by condition (window level)
        w = np.load(f'{a.ctx}/test_{src}/win_test.npz'); ws, wl = w['score'], w['label']; ours_w = {}
        for col, nm, other in ((1, 'outside', wea), (0, 'wearer', off)):
            yy = wl[:, col]; ok = yy >= 0
            if yy[ok].sum() < 10: continue
            bins = [('all', ok), ('faces0', ok & (nface == 0)), ('faces1', ok & (nface == 1)), ('faces2+', ok & (nface >= 2)),
                    ('other_voice_no', ok & (other == 0)), ('other_voice_yes', ok & (other == 1)),
                    ('face_speaking_no', ok & ((fl == 1).sum(1) == 0)), ('face_speaking_yes', ok & ((fl == 1).sum(1) >= 1))]
            ours_w[nm] = ap_by(bins, {'ours': ws[:, col]}, yy)
        res[src] = dict(faces=n, speaking=int(y.sum()), overall={m: round(T.ap(s, y), 4) for m, s in sc.items()}, thr_at_fpr=thr, by=by, window=ours_w)
        if J.SRC[src].get('dirlab'):
            res[src]['angle'] = angle_by(src, a.s1, vi, kk, base, nface, nspk, off, wea)
        print('COND', src, json.dumps(res[src]), flush=True)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


def angle_by(src, s1, vi, kk, base, nface, nspk, off, wea):
    """per-sample angle error of the direction head (expected ITD, as avsl.loc_eval) split by window condition"""
    from .zhao_data import DIRK, DIRMAX, ITD_MAX, itd2deg, DIRWIN
    Z = np.load(J.SRC[src]['dirlab']); dl = {}
    for cv, L, kc, t, v in zip(Z['conv'], Z['L'], Z['frame'], Z['itd_ms'], Z['visible']):
        if np.isfinite(t):
            d = dl.setdefault((str(cv), int(L)), {})
            for f in range(int(kc) - DIRWIN // 2, int(kc) + DIRWIN // 2): d[f] = (float(t), int(v))
    N = len(vi); lab = np.full(N, np.nan); vis = np.full(N, -1)
    for i in range(N):
        conv, p = conv_cam(base.views[int(vi[i])]); t = dl.get((conv, p), {}).get(int(kk[i]))
        if t: lab[i], vis[i] = t
    dr = np.asarray(np.load(f'{s1}/{src}_test_dr.npy', mmap_mode='r'), np.float32)
    if dr.shape[1] == 1: pitd = dr[:, 0] * ITD_MAX
    else:
        ctr = (np.arange(DIRK) + 0.5) / DIRK * 2 * DIRMAX - DIRMAX
        pr = np.exp(dr - dr.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); pitd = pr @ ctr
    ok = np.isfinite(lab); err = np.full(N, np.nan); err[ok] = np.abs(itd2deg(pitd[ok]) - itd2deg(lab[ok]))
    out = {}
    for vn, vs in (('visible', vis == 1), ('outside', vis == 0)):
        for cn, cs in (('all', np.ones(N, bool)), ('spk1', nspk == 1), ('spk2+', nspk >= 2), ('wearer_no', wea == 0), ('wearer_yes', wea == 1),
                       ('faces0', nface == 0), ('faces1', nface == 1), ('faces2+', nface >= 2)):
            sel = ok & vs & cs
            if sel.sum() < 30: continue
            e = err[sel]; out[f'{vn}/{cn}'] = dict(n=int(sel.sum()), mae=round(float(e.mean()), 1), median=round(float(np.median(e)), 1), within20=round(float((e <= 20).mean()), 3))
    return out


if __name__ == '__main__':
    main()
