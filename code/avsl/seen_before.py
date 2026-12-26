"""Paper analysis (12-26): are off-screen speakers strangers, and where do the errors fall?
Runs the final memory exactly as avsl.mem_diag (same loader, same run_view flags = paper defaults) and, per test split:
  seen      share of ground-truth off-screen speaker-windows (not the wearer, no face in this window) whose person was
            visible (had a face) in some EARLIER window of the same view; gap = seconds since last visible (median / p90)
  correct   per speaker class (W wearer / vis visible / off off-screen), the share of ground-truth speaker-windows that
            are reported with the right identity = 1 - (missed + confused onto that class) / class windows, using the
            same one-to-one mapping as DER (avsl.mem_diag.diag_view); split by single-speaker vs overlapped windows
记什么: printed SEEN line per source (json)
怎么用: python -m avsl.seen_before --srcs easycom9,egocom --s1 $R/s1x/C2Lc_s1 --link_suffix _on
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
        for y in g:                                              # off-screen speakers: seen before?
            if y != w and y not in vis:
                seen['n'] += 1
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
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'
    for src in a.srcs.split(','):
        d = load(src, a.split, a.s1, idx, a.s2, a.proj, a.win, 'arc', a.link_suffix); d = extra_inputs(d, src, a.split, a.s1, a.win)
        cnt, seen = {}, dict(n=0, hit=0, gap=[]); steps = []
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            steps.append(np.median(np.diff(d['k'][rows])) if len(rows) > 1 else 0)
            P, G, op, L = run_view(d, rows, a, None, None)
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
        ng = {o: sum(cnt.get(('gt', c, o), 0) for c in ('W', 'vis', 'off')) for o in ('one', 'ovl')}
        out['overlap_share'] = round(100.0 * ng['ovl'] / max(ng['one'] + ng['ovl'], 1), 1)
        print('SEEN', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
