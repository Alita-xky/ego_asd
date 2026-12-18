"""Where does the Ego4D missed speech come from? (12-03, user: 漏检语音主要是画面外的人没报上吗)
Every gt speaker-window of the ego4d_det test split (official val clips, our own face tracks) is classified by speaker:
  wearer      the camera wearer
  face_det    the person has a labelled face slot in this window (our detector found the face, matched to the person)
  face_undet  no slot here, but the official annotation has a head box for the person around this frame (face lost)
  offscreen   no annotated head box either (really off-screen)
and by whether our outputs report it, with the scores avsl.ident uses (stage-2 face scores, stage-2 window heads):
  wearer: p_w > t_w; face_det: p_f(slot) > t_f; face_undet / offscreen: p_off > t_off, and then whether the memory named
  somebody or left it 'U' (unnamed = missed speech in the official-style DER, avsl.ego4d_der).
Printed: per type the share of all speaker-windows, the share not reported, the contribution to the total miss; and the
would-be reported share per type at other thresholds (what a threshold change can buy).
记什么: printed table + --out json
怎么用: python -m avsl.miss_breakdown --s1 $R/s1x/P1_s1 --ctx $R/temporal/P1_ctx --pred $R/ident/runs_P1/det/M_voice_arcvoice_ego4d_det_pred.json --out $R/ident/miss_breakdown_P1.json
"""
import argparse, json
from collections import defaultdict
import numpy as np
from . import joint_zhao as J
from .ident import load
from .ident_gt import base_of, conv_cam
from .temporal import index_arrays

R = J.R
TYPES = ['wearer', 'face_det', 'face_undet', 'offscreen']


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--s1', default=f'{R}/s1x/P1_s1'); a.add_argument('--idx', default=''); a.add_argument('--ctx', required=True)
    a.add_argument('--pred', required=True); a.add_argument('--src', default='ego4d_det'); a.add_argument('--ann_src', default='ego4d')
    a.add_argument('--t_f', type=float, default=0.5); a.add_argument('--t_w', type=float, default=0.5); a.add_argument('--t_off', type=float, default=0.5)
    a.add_argument('--grid', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7'); a.add_argument('--out', required=True)
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'
    d = load(a.src, 'test', a.s1, idx, a.ctx, win=a.ctx, link='oracle')
    base = base_of(a.src, 'test'); conv_of = [conv_cam(V)[0] for V in base.views]
    # annotated head boxes per (clip, frame) from the official-track source
    via, ka, _ = index_arrays(a.ann_src, 'test', idx); ga = np.load(f'{idx}/{a.ann_src}_test_ident.npz')['pid']
    base_a = base_of(a.ann_src, 'test'); conv_a = [conv_cam(V)[0] for V in base_a.views]
    ann = defaultdict(set)
    for i in range(len(via)):
        ps = ga[i][ga[i] >= 0]
        if len(ps): ann[(conv_a[via[i]], int(ka[i]))].update(int(p) for p in ps)
    preds = json.load(open(a.pred)); pred = {(int(v), int(k)): set(l) for v, rows in preds.items() for k, l in rows}
    grid = [float(x) for x in a.grid.split(',')]
    n = {t: 0 for t in TYPES}; unrep = {t: 0 for t in TYPES}; unnamed = {t: 0 for t in TYPES}; named = {t: 0 for t in TYPES}
    rep_at = {t: {g: 0 for g in grid} for t in TYPES}; score_of = {t: [] for t in TYPES}
    for i in range(len(d['vi'])):
        v, k = int(d['vi'][i]), int(d['k'][i]); conv = conv_of[v]; w = int(d['wpid'][i])
        gt = [int(q) for q in d['talk'][i] if q >= 0]
        if not gt: continue
        slots = {int(q): s for s, q in enumerate(d['pid'][i]) if q >= 0}
        vis_ann = set()
        for dk in range(-2, 3): vis_ann |= ann.get((conv, k + dk), set())
        P = pred.get((v, k), set())
        for p in gt:
            if p == w: t, sc, thr = 'wearer', float(d['pw'][i]), a.t_w
            elif p in slots: t, sc, thr = 'face_det', float(d['pf'][i][slots[p]]), a.t_f
            elif p in vis_ann: t, sc, thr = 'face_undet', float(d['poff'][i]), a.t_off
            else: t, sc, thr = 'offscreen', float(d['poff'][i]), a.t_off
            n[t] += 1; score_of[t].append(sc)
            for g in grid: rep_at[t][g] += sc > g
            if sc <= thr: unrep[t] += 1
            elif t in ('face_undet', 'offscreen'):
                if 'U' in P: unnamed[t] += 1
                else: named[t] += 1
    tot = sum(n.values()); out = dict(args=vars(a), total_speaker_windows=tot, types={})
    print(f'{"type":11s} {"windows":>8s} {"share":>6s} {"not reported":>13s} {"miss contrib":>13s} {"reported, U":>12s} {"reported, named":>16s}')
    for t in TYPES:
        r = dict(windows=n[t], share=round(n[t] / tot, 4), not_reported=round(unrep[t] / max(n[t], 1), 4), miss_contrib=round(unrep[t] / tot, 4),
                 reported_unnamed=round(unnamed[t] / max(n[t], 1), 4), reported_named=round(named[t] / max(n[t], 1), 4),
                 reported_at={str(g): round(rep_at[t][g] / max(n[t], 1), 4) for g in grid},
                 score_median=round(float(np.median(score_of[t])), 3) if score_of[t] else None)
        out['types'][t] = r
        print(f'{t:11s} {n[t]:8d} {r["share"]:6.1%} {r["not_reported"]:13.1%} {r["miss_contrib"]:13.1%} {r["reported_unnamed"]:12.1%} {r["reported_named"]:16.1%}')
    print('reported share at threshold', json.dumps({t: out['types'][t]['reported_at'] for t in TYPES}))
    json.dump(out, open(a.out, 'w'), indent=1); print('MISS_BREAKDOWN', json.dumps({t: [out['types'][t]['share'], out['types'][t]['not_reported'], out['types'][t]['miss_contrib']] for t in TYPES}))


if __name__ == '__main__':
    main()
