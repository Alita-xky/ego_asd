"""Paper analysis (12-26): are off-screen speakers strangers, and where do the errors fall?
Runs the final memory exactly as avsl.mem_diag (same loader, same run_view flags = paper defaults) and, per test split:
  seen      share of ground-truth off-screen speaker-windows (not the wearer, no face in this window) whose person was
            visible (had a face) in some EARLIER window of the same view; gap = seconds since last visible (median / p90)
  correct   per speaker class (W wearer / vis visible / off off-screen), the share of ground-truth speaker-windows that
            are reported with the right identity = 1 - (missed + confused onto that class) / class windows, using the
            same one-to-one mapping as DER (avsl.mem_diag.diag_view); split by single-speaker vs overlapped windows
记什么: printed SEEN line per source (json)
  recall_by_gap (12-27) the off-screen identity recall by seconds since last visible ([lo, hi, recall %, windows]; 'never' last)
怎么用: python -m avsl.seen_before --srcs easycom9,egocom --s1 $R/s1x/C2Lc_s1 --link_suffix _on \
            --cal $G/box2az.json,$G/egocom_box2az_v2.json --video_yaw $R/ec/meta9/video_yaw_v2.json [--name_by direction|none --fallback 0]
"""
import argparse, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import joint_zhao as J
from .ident import load
from .memory import extra_inputs, run_view

R = J.R


def view_counts(P, G, offpred, d, rows, cnt, seen):
    w = int(d['wpid'][rows[0]])
    cl = sorted({x for p in P for x in p if x not in ('W', 'U')} | {w}); gp = sorted({x for g in G for x in g})
    C = np.zeros((len(cl), len(gp)))
    for p, g in zip(P, G):
        for x in p:
            if x in ('W', 'U'): continue
            for y in g: C[cl.index(x), gp.index(y)] += 1
    mp = {}
    if len(cl) and len(gp):
        r, c = linear_sum_assignment(-C); mp = {cl[i]: gp[j] for i, j in zip(r, c) if C[i, j] > 0}
    mp['W'] = w
    def add(key, n=1): cnt[key] = cnt.get(key, 0) + n
    last = {}
    for p, g, op, i in zip(P, G, offpred, rows):
        k = int(d['k'][i]); vis = {int(q) for q in d['pid'][i] if q >= 0}
        offs = []
        for y in g:                                              # off-screen speakers: seen before?
            if y != w and y not in vis:
                seen['n'] += 1; offs.append((y, k - last[y] if y in last else None))
                if y in last: seen['hit'] += 1; seen['gap'].append(k - last[y])
        for y in vis: last[y] = k
        def gcls(y): return 'W' if y == w else ('vis' if y in vis else 'off')
        ov = 'ovl' if len(g) >= 2 else 'one'
        items = []
        for x in p:
            y = mp.get(x, None)
            pc = 'W' if x == 'W' else 'newrow' if (x == 'U' or y is None) else 'offname' if x == op else 'face'
            items.append((x, y, pc))
        pm = {y for _, y, _ in items if y is not None}
        wrong = [it for it in items if it[1] not in g]; missed = [y for y in g if y not in pm]
        for y, gp_ in offs: seen['pairs'].append((gp_, y in pm))    # 12-27: identity recall vs time since last visible
        for y in missed: add(('bad', gcls(y), ov))                   # missed or confused (another label took its place)
        for y in g: add(('gt', gcls(y), ov))


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='easycom9,egocom'); a.add_argument('--split', default='test')
    a.add_argument('--s1', required=True); a.add_argument('--idx', default=''); a.add_argument('--s2', default=''); a.add_argument('--win', default='')
    a.add_argument('--proj', default=f'{R}/ident/proj1/proj.pt'); a.add_argument('--link_suffix', default='')
    a.add_argument('--t', type=float, default=0.5); a.add_argument('--t_voice', type=float, default=-1.0); a.add_argument('--t_merge', type=float, default=0.4)
    a.add_argument('--voice_rows', type=int, default=1); a.add_argument('--fallback', type=int, default=1); a.add_argument('--merge', type=int, default=1); a.add_argument('--solo', type=int, default=1)
    a.add_argument('--off_dir', default='memory'); a.add_argument('--turn', type=int, default=0); a.add_argument('--need_voice', type=int, default=1)
    a.add_argument('--claim', default='off', choices=['off', 'all', 'invisible']); a.add_argument('--relabel', type=int, default=0)
    a.add_argument('--name_by', default='voice', choices=['voice', 'direction', 'none'])
    a.add_argument('--cal', default='', help='box2az json(s), comma-separated per source (needed by --name_by direction)'); a.add_argument('--video_yaw', default='')
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'
    for src in a.srcs.split(','):
        d = load(src, a.split, a.s1, idx, a.s2, a.proj, a.win, 'arc', a.link_suffix); d = extra_inputs(d, src, a.split, a.s1, a.win)
        cnt, seen = {}, dict(n=0, hit=0, gap=[], pairs=[]); steps = []
        cals = dict(zip(a.srcs.split(','), a.cal.split(','))) if a.cal else {}
        cal = json.load(open(cals[src])) if src in cals else None; names = None; vyaw = {}
        if cal is not None:
            import os
            from .ident_gt import base_of
            V = base_of(src, a.split).views; names = [os.path.basename(os.path.dirname(x.dir)) for x in V]
            if len(names) != len(set(names)): names = [os.path.basename(os.path.dirname(x.dir)) + '/' + os.path.basename(x.dir) for x in V]
            vyaw = json.load(open(a.video_yaw)) if a.video_yaw else {}
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            steps.append(np.median(np.diff(d['k'][rows])) if len(rows) > 1 else 0)
            yaw = {int(k2): float(v2) for k2, v2 in vyaw[names[int(v)]].items()} if (cal is not None and names[int(v)] in vyaw) else None
            P, G, op, L = run_view(d, rows, a, cal, yaw)
            view_counts(P, G, op, d, rows, cnt, seen)
        fps = 25.0; gap = np.array(seen['gap']) / fps
        out = dict(src=src, k_step=float(np.median(steps)),
                   seen=dict(off_windows=seen['n'], seen_before=round(100.0 * seen['hit'] / max(seen['n'], 1), 1),
                             gap_median_s=round(float(np.median(gap)), 2) if len(gap) else None,
                             gap_p90_s=round(float(np.percentile(gap, 90)), 2) if len(gap) else None))
        corr = {}
        for c in ('W', 'vis', 'off'):
            for ov in ('one', 'ovl', 'all'):
                ovs = ('one', 'ovl') if ov == 'all' else (ov,)
                n = sum(cnt.get(('gt', c, o), 0) for o in ovs); b = sum(cnt.get(('bad', c, o), 0) for o in ovs)
                corr[f'{c}_{ov}'] = [round(100.0 * (1 - b / n), 1) if n else None, n]
        out['correct'] = corr
        bins = [0, 2, 5, 10, 30, 1e9]; rec = []                  # 12-27: off-screen identity recall by seconds since last visible
        for lo, hi in zip(bins[:-1], bins[1:]):
            z = [c for gp_, c in seen['pairs'] if gp_ is not None and lo <= gp_ / fps < hi]
            rec.append([lo, hi if hi < 1e9 else None, round(100.0 * sum(z) / len(z), 1) if z else None, len(z)])
        z = [c for gp_, c in seen['pairs'] if gp_ is None]; rec.append(['never', None, round(100.0 * sum(z) / len(z), 1) if z else None, len(z)])
        out['recall_by_gap'] = rec
        ng = {o: sum(cnt.get(('gt', c, o), 0) for c in ('W', 'vis', 'off')) for o in ('one', 'ovl')}
        out['overlap_share'] = round(100.0 * ng['ovl'] / max(ng['one'] + ng['ovl'], 1), 1)
        print('SEEN', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
