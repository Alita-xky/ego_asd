"""12-26 the online "DiariZen + TalkNet" combination on Ego4D (faces from our own detector, as the Ego4D DER column of
Table 1). Same rules as ao_asd_combo.py --online 1 (wearer cluster from the C2L wearer head over its past rows, cluster ->
face by Hungarian on the co-occurrence counts so far with faces TalkNet gives p > 0.5), minus directions (Ego4D has none).
Labels per 0.2 s window: 'W', the mapped face id, or the DiariZen cluster; scored by avsl.ego4d_der --src ego4d_det
(official-style per-clip DER), exactly as our row and the ASD rows.
记什么: <out>/combo_on_diarizen_talknet_ego4d_det_pred.json (+ .der.json written by avsl.ego4d_der)
怎么用: . $R/zhao_env.sh; cd $R/code; python3 audio_only/combo_ego4d.py --tag diarizen_on --s1 $R/s1x/ASDC_talknet_ft_m3
        python3 -m avsl.ego4d_der --src ego4d_det --pred $R/ident/combo/combo_on_diarizen_talknet_ego4d_det_pred.json --idx $R/s1x/ASDC_talknet_ft_m3/idx
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ao_asd_combo import online_maps, rttm, A, R
from avsl.ident import load
from avsl.ident_gt import base_of, conv_cam
from avsl.temporal import K


def main():
    g = argparse.ArgumentParser(); g.add_argument('--tag', default='diarizen_on'); g.add_argument('--s1', required=True)
    g.add_argument('--name', default='combo_on_diarizen_talknet'); g.add_argument('--out', default=f'{R}/ident/combo')
    g.add_argument('--nomap', type=int, default=0, help='check only: DiariZen clusters on the same 0.2 s grid, no wearer / face map')
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True); src = 'ego4d_det'
    d = load(src, 'test', a.s1, f'{a.s1}/idx', '', '', '', 'arc', '_on')
    Vd = base_of(src, 'test').views; Va = base_of('ego4d', 'test').views
    rt_of = {conv_cam(V)[0]: v for v, V in enumerate(Va)}             # DiariZen RTTMs are indexed by the ego4d view order
    preds, nmiss = {}, 0
    for v in np.unique(d['vi']):
        v = int(v); conv = conv_cam(Vd[v])[0]; f = f'{A}/out/{a.tag}/ego4d/{rt_of[conv]}.rttm'
        if not os.path.exists(f): nmiss += 1; continue
        rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]; turns = rttm(f); act = []
        for i in rows:
            t0 = d['k'][i] / 25.0 - 0.1; t1 = t0 + 0.2; lab = {}
            for s, e, l in turns:
                ov = min(e, t1) - max(s, t0)
                if ov > 0: lab[l] = lab.get(l, 0) + ov
            act.append(sorted(l for l, o in lab.items() if o >= 0.1))
        WL, MP, _ = online_maps(d, rows, act) if not a.nomap else ([None] * len(rows), [{}] * len(rows), None); L = []
        for i, ls, wl, mp in zip(rows, act, WL, MP):
            labs = []
            for l in ls:
                if l == wl: labs.append('W')
                elif mp.get(l) is not None: labs.append(f'p{mp[l]}')
                else: labs.append(f'c{l}')
            L.append([int(d['k'][i]), sorted(set(labs))])
        preds[str(v)] = L
    o = f'{a.out}/{a.name}{"_nomap" if a.nomap else ""}_{src}_pred.json'; json.dump(preds, open(o, 'w'))
    print('COMBO_EGO4D views', len(preds), 'missing rttm', nmiss, '->', o, flush=True)


if __name__ == '__main__':
    main()
