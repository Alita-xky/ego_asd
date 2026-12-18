"""Angle-HOTA for sounding-person tracks (12-04): every speaker is a direction (deg, 360, +left) with a recording-wide id;
no boxes, no pixels. A prediction hits a ground-truth speaker of the same window when the circular angle difference is
<= --thr deg (20, the user's choice; DCASE SELD convention), one-to-one per window (Hungarian on the angle error).
  DetA = TP / (TP + FN + FP)
  AssA = mean over TPs of TPA / (|gt id| + |pred id| - TPA)   TPA = windows where that gt id and that pred id are matched
  HOTA = sqrt(DetA * AssA)            (one threshold, not the 0.05..0.95 average: the user wants a plain count)
  LocA = mean angle error (deg) over TPs;  IDF1 = global one-to-one id mapping, 2 IDTP / (gt dets + pred dets)
Rows: all / visible (gt visible, FPs of kind 'face') / offscreen (gt not visible, FPs of kind 'off') / on_and_off (windows
where the gt has both) / multi (windows with >= 2 gt speakers) / reentry (AssA over gt ids with >= 2 visibility runs).
Formats: gt {view: [[k, [[id, az, el, visible], ...]], ...]} (avsl.ec_track_gt); pred {view: [[k, [[id, az, kind], ...]], ...]}
(avsl.ident --save_tracks; kind 'face' | 'off'). Windows missing from pred count as no prediction. A gt entry with a null angle marks an ignore window
(off-screen speech without mocap): it is not scored and unmatched 'off' predictions there are not false positives. --pred gt = self-test (100).
记什么: <out>.json (all rows, both thresholds) + printed table
怎么用: python -m avsl.track_eval --gt $R/ec/trackgt/easycom9_test_gt.json --pred <tracks.json> --out $R/ec/trackeval/<name>
"""
import argparse, json
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment


def adiff(a, b):
    d = np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180); return d


def match(gt, pred, thr):
    """gt [(id, az, vis)], pred [(id, az, kind)] of one window -> list of (gi, pi, err), unmatched gt idx, unmatched pred idx"""
    if not gt or not pred: return [], list(range(len(gt))), list(range(len(pred)))
    C = adiff(np.array([g[1] for g in gt])[:, None], np.array([p[1] for p in pred])[None, :])
    r, c = linear_sum_assignment(np.where(C <= thr, C, 1e6))
    m = [(int(i), int(j), float(C[i, j])) for i, j in zip(r, c) if C[i, j] <= thr]
    mg, mp = {i for i, _, _ in m}, {j for _, j, _ in m}
    return m, [i for i in range(len(gt)) if i not in mg], [j for j in range(len(pred)) if j not in mp]


def evaluate(GT, PR, thr):
    """one pass of matching, then the rows"""
    tp = []                                          # (view, k, gid, pid, err, gvis, pkind)
    fn = []                                          # (view, k, gid, gvis)
    fp = []                                          # (view, k, pid, pkind)
    gcount, pcount = defaultdict(int), defaultdict(int)
    vis_runs = defaultdict(list)                     # (view, gid) -> list of (k, vis) for re-entry detection
    frame_kinds = {}
    for view, L in GT.items():
        pm = {k: dets for k, dets in PR.get(view, [])}
        for k, gdets in L:
            ign = any(d[1] is None for d in gdets)                      # ignore marker: off-screen speech without a ground-truth angle
            g = [(f'{view}:{d[0]}', d[1], d[3]) for d in gdets if d[1] is not None]
            p = [(f'{view}:{d[0]}', d[1], d[2]) for d in pm.get(k, [])]
            for gid, _, gv in g: gcount[gid] += 1; vis_runs[gid].append((k, gv))
            for pid, _, _ in p: pcount[pid] += 1
            frame_kinds[(view, k)] = (any(x[2] for x in g), any(not x[2] for x in g), len(g))
            m, ug, up = match(g, p, thr)
            for i, j, e in m: tp.append((view, k, g[i][0], p[j][0], e, g[i][2], p[j][2]))
            for i in ug: fn.append((view, k, g[i][0], g[i][2]))
            for j in up:
                if ign and p[j][2] == 'off': pcount[p[j][0]] -= 1; continue   # unmatched off-screen prediction in an ignore window: not a false positive
                fp.append((view, k, p[j][0], p[j][2]))
    tpa = defaultdict(int)
    for _, _, gid, pid, _, _, _ in tp: tpa[(gid, pid)] += 1

    def row(sel_tp, sel_fn, sel_fp):
        n_tp, n_fn, n_fp = len(sel_tp), len(sel_fn), len(sel_fp)
        det = n_tp / max(n_tp + n_fn + n_fp, 1)
        ass = float(np.mean([tpa[(g, p)] / (gcount[g] + pcount[p] - tpa[(g, p)]) for _, _, g, p, _, _, _ in sel_tp])) if sel_tp else 0.0
        loc = float(np.mean([e for *_, e, _, _ in [(t[0], t[1], t[2], t[3], t[4], t[5], t[6]) for t in sel_tp]])) if sel_tp else float('nan')
        return dict(HOTA=round(100 * np.sqrt(det * ass), 2), DetA=round(100 * det, 2), AssA=round(100 * ass, 2), LocA_deg=round(loc, 2),
                    TP=n_tp, FN=n_fn, FP=n_fp, gt=n_tp + n_fn, recall=round(100 * n_tp / max(n_tp + n_fn, 1), 2), precision=round(100 * n_tp / max(n_tp + n_fp, 1), 2))

    out = {'all': row(tp, fn, fp)}
    # IDF1 over everything: global one-to-one id mapping that maximises matched windows
    gids, pids = sorted(gcount), sorted(pcount)
    if gids and pids:
        M = np.zeros((len(gids), len(pids)))
        for (g, p), n in tpa.items(): M[gids.index(g), pids.index(p)] = n
        r, c = linear_sum_assignment(-M); idtp = float(M[r, c].sum())
    else: idtp = 0.0
    out['all']['IDF1'] = round(100 * 2 * idtp / max(sum(gcount.values()) + sum(pcount.values()), 1), 2)
    out['visible'] = row([t for t in tp if t[5]], [f for f in fn if f[3]], [f for f in fp if f[3] == 'face'])
    out['offscreen'] = row([t for t in tp if not t[5]], [f for f in fn if not f[3]], [f for f in fp if f[3] == 'off'])
    both = {fk for fk, (a, b, _) in frame_kinds.items() if a and b}
    out['on_and_off'] = row([t for t in tp if (t[0], t[1]) in both], [f for f in fn if (f[0], f[1]) in both], [f for f in fp if (f[0], f[1]) in both])
    multi = {fk for fk, (_, _, n) in frame_kinds.items() if n >= 2}
    out['multi'] = row([t for t in tp if (t[0], t[1]) in multi], [f for f in fn if (f[0], f[1]) in multi], [f for f in fp if (f[0], f[1]) in multi])
    # re-entry: for every gt id, the windows from its SECOND visible run on (it was visible, left or was silent off-screen,
    # and came back): AssA there says whether the id was kept across the gap
    re_from = {}
    for gid, L in vis_runs.items():
        L = sorted(L); starts = [k for i, (k, x) in enumerate(L) if x and (i == 0 or not L[i - 1][1])]
        if len(starts) >= 2: re_from[gid] = starts[1]
    out['reentry'] = row([t for t in tp if t[2] in re_from and t[1] >= re_from[t[2]]], [f for f in fn if f[2] in re_from and f[1] >= re_from[f[2]]], [])
    out['reentry']['n_ids'] = len(re_from); out['n_gt_ids'] = len(gcount); out['n_pred_ids'] = len(pcount); out['thr_deg'] = thr
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument('--gt', required=True); a.add_argument('--pred', required=True)
    a.add_argument('--thr', default='20,10'); a.add_argument('--out', default='')
    a = a.parse_args(); GT = json.load(open(a.gt))
    PR = {v: [[k, [[d[0], d[1], 'face' if d[3] else 'off'] for d in dets]] for k, dets in L] for v, L in GT.items()} if a.pred == 'gt' else json.load(open(a.pred))
    res = {}
    for thr in [float(t) for t in a.thr.split(',')]:
        r = evaluate(GT, PR, thr); res[str(int(thr))] = r
        print(f'thr {thr:.0f} deg   {"row":<11}{"HOTA":>7}{"DetA":>7}{"AssA":>7}{"LocA":>7}{"IDF1":>7}{"TP":>7}{"FN":>7}{"FP":>7}')
        for k in ('all', 'visible', 'offscreen', 'on_and_off', 'multi', 'reentry'):
            x = r[k]; print(f'{"":14}{k:<11}{x["HOTA"]:>7}{x["DetA"]:>7}{x["AssA"]:>7}{x["LocA_deg"]:>7}{x.get("IDF1", ""):>7}{x["TP"]:>7}{x["FN"]:>7}{x["FP"]:>7}')
    if a.out: json.dump(dict(gt=a.gt, pred=a.pred, results=res), open(a.out + '.json', 'w'), indent=1)
    print('TRACKEVAL', a.pred, json.dumps({t: {k: r[k]['HOTA'] for k in ('all', 'visible', 'offscreen')} for t, r in res.items()}), flush=True)


if __name__ == '__main__':
    main()
