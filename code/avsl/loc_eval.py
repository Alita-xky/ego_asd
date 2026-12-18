"""Localization the way the published numbers are reported (12-01), from the clean-method exports (avsl.perception).
Part 1, Zhao 2023's e1 / e2 (visible speakers): predicted peaks = grid cells (zhao_data GH x GW over the 720 x 1280 image)
at the centre of every labelled face judged speaking (score > --t_f; scores from <run>/test_<src>/per_sample_test.npz of
the context rescoring or the window network), ground truth = Zhao's speaker cells (note 0, speaking) as in avsl.zhao_data;
scored with Zhao's own compute_distances like avsl.baselines.score: E1 = mean distance ground-truth speaker -> nearest
predicted peak, E2 = predicted peak -> nearest speaker (cells and px), invalid rate (speakers with no prediction), false
alarm rate (no-speaker samples with a prediction). Only labelled faces can be predicted (reflections excluded).
Part 2, angle (EasyCom only, labels from motion capture): the direction head gives 8 bins of interaural time difference
over +-DIRMAX ms; predicted ITD = softmax-expected bin centre (and the argmax centre), turned into an azimuth with the
same Woodworth head model avsl.easycom_prep used for the label (r = 8.75 cm, front/back folded; inverting the label is
exact). Reported: mean / median absolute angle error (deg), share within 10 / 20 deg, split visible / outside the image,
and separately for |true azimuth| <= the bin range (about 49 deg, where +-0.4 ms saturates) and beyond.
记什么: printed LOC lines + <out> json
怎么用: python -m avsl.loc_eval --src easycom9 --s1 $R/s1x/P1_s1 --runs ctx:$R/temporal/P1_ctx,win:$R/s1x/P1_s1 --out $R/ident/loc_P1_easycom9.json
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J, train_zhao as T
from .zhao_data import GH, GW, DIRK, DIRMAX, ITD_MAX, itd2deg
from .zhao_ref import compute_distances
from .ident_gt import base_of, conv_cam
from .temporal import index_arrays

R = J.R


def e12(src, s1, runs, t_f):
    base = base_of(src, 'test'); vi, kk, tid = index_arrays(src, 'test', f'{s1}/idx'); out = {}
    cells = {}                                                       # (sample, slot) -> (row, col) cell of the face centre, gt flag
    gtc = [[] for _ in range(len(vi))]
    for i in range(len(vi)):
        V = base.views[int(vi[i])]; m = V.m; k = int(kk[i])
        for s in range(tid.shape[1]):
            t = int(tid[i, s])
            if t < 0: continue
            ti = t % 1000000; r = int(m['off'][ti] + k - m['f0'][ti]); bx = m['boxes'][r]
            row = min(max(int((bx[1] + bx[3]) / 2 / V.H * GH), 0), GH - 1); col = min(max(int((bx[0] + bx[2]) / 2 / V.W * GW), 0), GW - 1)
            cells[(i, s)] = (row, col)
            if m['note'][ti] == 0 and m['speaking'][r] == 1: gtc[i].append([row, col])
    for name, d in runs.items():
        z = np.load(f'{d}/test_{src}/per_sample_test.npz'); pred = [[] for _ in range(len(vi))]
        for i, s, sc in zip(z['face_sample'].astype(int), z['face_slot'].astype(int), z['face_score']):
            if sc > t_f and (i, s) in cells: pred[i].append(list(cells[(i, s)]))
        e1, e2, inv, ngt, nog, fa = [], [], 0, 0, 0, 0
        for p, g in zip(pred, gtc):
            if g: ngt += len(g); inv += len(g) if not p else 0
            else: nog += 1; fa += int(len(p) > 0)
            rr = compute_distances(p, g)
            if not np.isnan(rr[1]): e1.append(rr[1]); e2.append(rr[4])
        px = float(np.mean(T.CELL_PX))
        out[name] = dict(E1_cells=round(float(np.mean(e1)), 3), E2_cells=round(float(np.mean(e2)), 3), E1_px=round(float(np.mean(e1)) * px, 1),
                         E2_px=round(float(np.mean(e2)) * px, 1), invalid_rate=round(inv / max(ngt, 1), 4), false_alarm_rate=round(fa / max(nog, 1), 4),
                         scored=len(e1), samples=len(vi), speakers=ngt, no_speaker_samples=nog)
        print('LOC e12', src, name, json.dumps(out[name]), flush=True)
    return out


def angle(src, s1):
    base = base_of(src, 'test'); vi, kk, _ = index_arrays(src, 'test', f'{s1}/idx'); c = J.SRC[src]
    Z = np.load(c['dirlab']); dl = {}
    from .zhao_data import DIRWIN
    for cv, L, kc, t, v in zip(Z['conv'], Z['L'], Z['frame'], Z['itd_ms'], Z['visible']):
        if np.isfinite(t):
            d = dl.setdefault((str(cv), int(L)), {})
            for f in range(int(kc) - DIRWIN // 2, int(kc) + DIRWIN // 2): d[f] = (float(t), int(v))
    lab = np.full(len(vi), np.nan); vis = np.full(len(vi), -1)
    for i in range(len(vi)):
        conv, p = conv_cam(base.views[int(vi[i])]); t = dl.get((conv, p), {}).get(int(kk[i]))
        if t: lab[i], vis[i] = t
    dr = np.asarray(np.load(f'{s1}/{src}_test_dr.npy', mmap_mode='r'), np.float32); ok = np.isfinite(lab)
    if dr.shape[1] == 1: exp_itd = arg_itd = dr[:, 0] * ITD_MAX; rng = ITD_MAX          # --dir_mode reg: ITD regression
    else:
        ctr = (np.arange(DIRK) + 0.5) / DIRK * 2 * DIRMAX - DIRMAX; rng = DIRMAX
        pr = np.exp(dr - dr.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); exp_itd = pr @ ctr; arg_itd = ctr[dr.argmax(1)]
    deg_t = itd2deg(lab[ok]); out = {}; inrange = np.abs(lab[ok]) <= rng
    for pname, pitd in (('expected', exp_itd[ok]), ('argmax', arg_itd[ok])):
        dp = itd2deg(pitd); err = np.abs(dp - deg_t); out[pname] = {}
        for sname, sel in (('all', np.ones(len(err), bool)), ('visible', vis[ok] == 1), ('outside', vis[ok] == 0),
                           ('within_bin_range', inrange), ('beyond_bin_range', ~inrange)):
            if not sel.any(): continue
            out[pname][sname] = dict(n=int(sel.sum()), mae_deg=round(float(err[sel].mean()), 2), median_deg=round(float(np.median(err[sel])), 2),
                                    within10=round(float((err[sel] <= 10).mean()), 4), within20=round(float((err[sel] <= 20).mean()), 4))
    out['label_abs_deg_mean'] = round(float(np.abs(deg_t).mean()), 2); out['bin_range_deg'] = round(float(itd2deg(np.array([rng]))[0]), 1)
    out['labelled'] = int(ok.sum()); out['share_beyond_bin_range'] = round(float((~inrange).mean()), 4)
    print('LOC angle', src, json.dumps(out), flush=True)
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument('--src', default='easycom9'); a.add_argument('--s1', default=f'{R}/s1x/P1_s1')
    a.add_argument('--runs', default='', help='name:dir,..'); a.add_argument('--t_f', type=float, default=0.5); a.add_argument('--what', default='e12,angle')
    a.add_argument('--out', default=''); a = a.parse_args(); res = {}
    runs = dict(x.split(':') for x in a.runs.split(',') if x)
    if 'e12' in a.what and runs: res['e12'] = e12(a.src, a.s1, runs, a.t_f)
    if 'angle' in a.what: res['angle'] = angle(a.src, a.s1)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
