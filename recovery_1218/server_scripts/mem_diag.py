"""12-18 diagnosis of the memory table (avsl.memory): where do DER errors come from, by speaker class.
Runs run_view exactly as avsl.memory does (same flags), maps predicted persons to ground-truth persons like score_view,
then splits every error window into
  miss  by the class of the missed speaker:    W (wearer) / vis (visible, has a head box in this window) / off (not visible)
  fa    by the class of the wrong label:       W / face (a visible face) / offname (the off-screen name) / newrow (unmapped row)
  conf  by (wrong label class, missed class)
All numbers are in % of the ground-truth speaker-windows (same denominator as DER), so they add up to the DER parts.
Also: naming count and how often naming had no candidate with a voice.
怎么用: python -m avsl.mem_diag --srcs egocom --s1 $R/s1x/C1_s1 --s2 $R/temporal/C1_ctx --win $R/temporal/C1_ctx [memory flags]
"""
import argparse, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import joint_zhao as J
from .ident import load
from .memory import extra_inputs, run_view

R = J.R


def diag_view(P, G, offpred, d, rows):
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
    cnt = {}
    def add(key, n=1): cnt[key] = cnt.get(key, 0) + n
    for p, g, op, i in zip(P, G, offpred, rows):
        vis = {int(q) for q in d['pid'][i] if q >= 0}
        def gcls(y): return 'W' if y == w else ('vis' if y in vis else 'off')
        items = []
        for x in p:
            y = mp.get(x, None)
            pc = 'W' if x == 'W' else 'newrow' if (x == 'U' or y is None) else 'offname' if x == op else 'face'
            items.append((x, y, pc))
        pm = {y for _, y, _ in items if y is not None}
        wrong = [it for it in items if it[1] not in g]; missed = [y for y in g if y not in pm]
        add('gt', len(g))
        nconf = min(len(wrong), len(missed))
        for j in range(nconf): add(('conf', wrong[j][2], gcls(missed[j])))
        for x, y, pc in wrong[nconf:]: add(('fa', pc, '-'))
        for y in missed[nconf:]: add(('miss', '-', gcls(y)))
        for y in g:
            add(('gtclass', gcls(y)))
    return cnt


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom'); a.add_argument('--split', default='test')
    a.add_argument('--s1', required=True); a.add_argument('--idx', default=''); a.add_argument('--s2', default=''); a.add_argument('--win', default='')
    a.add_argument('--proj', default=f'{R}/ident/proj1/proj.pt'); a.add_argument('--link_suffix', default='')
    a.add_argument('--t', type=float, default=0.5); a.add_argument('--t_voice', type=float, default=-1.0); a.add_argument('--t_merge', type=float, default=0.4)
    a.add_argument('--voice_rows', type=int, default=1); a.add_argument('--fallback', type=int, default=1); a.add_argument('--merge', type=int, default=1); a.add_argument('--solo', type=int, default=1)
    a.add_argument('--off_dir', default='memory'); a.add_argument('--turn', type=int, default=0); a.add_argument('--need_voice', type=int, default=1)
    a.add_argument('--claim', default='off', choices=['off', 'all', 'invisible']); a.add_argument('--relabel', type=int, default=0)
    a.add_argument('--name', default='diag')
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'
    for src in a.srcs.split(','):
        d = load(src, a.split, a.s1, idx, a.s2, a.proj, a.win, 'arc', a.link_suffix); d = extra_inputs(d, src, a.split, a.s1, a.win)
        tot = {}
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            P, G, op, L = run_view(d, rows, a, None, None)
            for k2, v2 in diag_view(P, G, op, d, rows).items(): tot[k2] = tot.get(k2, 0) + v2
        gt = max(tot.get('gt', 1), 1); pct = lambda n: round(100.0 * n / gt, 2)
        out = dict(src=src, split=a.split, gt_windows=gt, turn=a.turn, need_voice=a.need_voice, fallback=a.fallback,
                   gt_share={c: pct(tot.get(('gtclass', c), 0)) for c in ('W', 'vis', 'off')},
                   miss={c: pct(tot.get(('miss', '-', c), 0)) for c in ('W', 'vis', 'off')},
                   fa={c: pct(tot.get(('fa', c, '-'), 0)) for c in ('W', 'face', 'offname', 'newrow')},
                   conf={f'{pc}->{gc}': pct(tot.get(('conf', pc, gc), 0)) for pc in ('W', 'face', 'offname', 'newrow') for gc in ('W', 'vis', 'off') if tot.get(('conf', pc, gc), 0)},
                   namings=getattr(run_view, 'nstats', [0, 0]))
        run_view.nstats = [0, 0]; run_view.stats = [0, 0, 0]
        out['DER'] = round(sum(out['miss'].values()) + sum(out['fa'].values()) + sum(out['conf'].values()), 2)
        print('DIAG', a.name, json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
