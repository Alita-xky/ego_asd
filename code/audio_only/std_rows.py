"""12-26 main-table baselines with STANDARD connectors only (user 12-25: no parts of our method in a baseline row).

--mode dz     online DiariZen alone (diarizen_on2 rttm): every active cluster is an anonymous speaker; direction = the
              ear pair's GCC-PHAT peak (s1 'gref') through the inverse Woodworth model, front hemisphere (+-90 deg).
--mode dzasd  online DiariZen + ASD (the scores in --s1, e.g. TalkNet): cluster -> face person by Hungarian on the
              co-occurrence with ASD-speaking faces accumulated so far (= ao_asd_combo.py --online 1); a mapped person
              who is visible gets the head-box azimuth; anyone else (mapped but not visible now, or never mapped) the
              GCC-PHAT direction, mirrored behind when it falls inside the field of view (they are not visible).
              NO head-turn compensation and NO memory of last positions (those are ours).
Wearer (both modes): a simple signal rule, not our model: the LOUDEST cluster (mean level in dB over its active windows
so far, among clusters with >= MINW active windows) is the wearer -> label 'W', no direction (the wearer's mouth is
~10 cm from the mics). Face linking (online ArcFace, avsl.ident_link _on) and box -> azimuth calibration are the shared
tracking framework every row uses. Scored with the main-table scorers (avsl.ident.score_view; avsl.track_eval).
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9; cd $R/code   (as ao_asd_combo.py)
        python3 audio_only/std_rows.py --mode dz --s1 $R/s1x/C2Lc_s1 --name std_dz
        python3 audio_only/std_rows.py --mode dzasd --s1 $R/s1x/ASDO_talknet_ft_m3 --name std_dz_talknet_ft
"""
import argparse, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from avsl.ident import load, score_view
from avsl.ident_gt import base_of
from avsl.memory import box_az, audio_az, extra_inputs
from avsl.temporal import K
from avsl.zhao_data import itd2deg

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; A = f'{R}/audio_only'; G = f'{R}/ec/trackgt'
CFG = {'easycom9': (f'{G}/box2az.json', f'{G}/easycom9_test_gt.json'), 'egocom': (f'{G}/egocom_box2az_v2.json', f'{G}/egocom_test_gt_v3.json')}
MINW = 10


def rttm(f): return [(float(p[3]), float(p[3]) + float(p[4]), p[7]) for p in (l.split() for l in open(f)) if p and p[0] == 'SPEAKER']


def levels(vdir, ks):
    """level (dB) of the binaural audio in each 0.2 s window centred on frame k (25 fps)"""
    x = np.load(f'{vdir}/audio16k.npy', mmap_mode='r'); out = np.full(len(ks), -1e9)
    for j, k in enumerate(ks):
        s0 = max(int((k / 25.0 - 0.1) * 16000), 0); s1 = min(s0 + 3200, len(x))
        if s1 > s0: out[j] = 20 * np.log10(np.sqrt(np.mean(np.asarray(x[s0:s1], np.float64) ** 2)) + 1.0)
    return out


def online(d, rows, act, lev, use_asd):
    """per row: wearer cluster (loudest so far) and cluster -> person map (Hungarian on past co-occurrence)"""
    L, C, WL, MP = {}, {}, [], []; wl, mp, dirty = None, {}, False
    for j, (i, ls) in enumerate(zip(rows, act)):
        for l in ls: x = L.setdefault(l, [0.0, 0]); x[0] += lev[j]; x[1] += 1
        ok = [l for l in L if L[l][1] >= MINW]
        nwl = max(ok, key=lambda l: L[l][0] / L[l][1]) if ok else None
        dirty |= nwl != wl; wl = nwl
        if use_asd:
            for s in range(K):
                q = int(d['cid'][i, s])
                if q < 0 or d['pf'][i, s] <= 0.5: continue
                for l in ls: C[(l, q)] = C.get((l, q), 0) + 1; dirty = True
            if dirty:
                cl = sorted({l for l, _ in C} - {wl}); ps = sorted({q for _, q in C}); mp = {}
                if cl and ps:
                    M = np.zeros((len(cl), len(ps)))
                    for (l, q), n in C.items():
                        if l != wl: M[cl.index(l), ps.index(q)] = n
                    r, c = linear_sum_assignment(-M); mp = {cl[x]: ps[y] for x, y in zip(r, c) if M[x, y] > 0}
                dirty = False
        WL.append(wl); MP.append(mp)
    return WL, MP


def main():
    g = argparse.ArgumentParser(); g.add_argument('--mode', required=True, choices=['dz', 'dzasd'])
    g.add_argument('--tag', default='diarizen_on2'); g.add_argument('--s1', required=True); g.add_argument('--name', required=True)
    g.add_argument('--out', default=f'{R}/ident/std'); g.add_argument('--link_suffix', default='_on')
    g.add_argument('--srcs', default='easycom9,egocom'); g.add_argument('--save_pred', type=int, default=0, help='12-27: <name>_<src>_pred.json = per view [[k, labels]] (W = wearer)')
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    for src in a.srcs.split(','):
        cal = json.load(open(CFG[src][0])); idx = f'{a.s1}/idx'
        d = load(src, 'test', a.s1, idx, '', '', '', 'arc', a.link_suffix); d = extra_inputs(d, src, 'test', a.s1, '')
        V = base_of(src, 'test').views; names = [os.path.basename(os.path.dirname(v.dir)) for v in V]
        if len(names) != len(set(names)): names = [os.path.basename(os.path.dirname(v.dir)) + '/' + os.path.basename(v.dir) for v in V]
        tot, tracks, nw, preds = {}, {}, 0, {}
        for v in np.unique(d['vi']):
            v = int(v); rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            turns = rttm(f'{A}/out/{a.tag}/{src}/{v}.rttm'); act = []
            for i in rows:
                t0 = d['k'][i] / 25.0 - 0.1; t1 = t0 + 0.2; lab = {}
                for s, e, l in turns:
                    ov = min(e, t1) - max(s, t0)
                    if ov > 0: lab[l] = lab.get(l, 0) + ov
                act.append(sorted(l for l, o in lab.items() if o >= 0.1))
            lev = levels(V[v].dir, [int(d['k'][i]) for i in rows])
            WL, MP = online(d, rows, act, lev, a.mode == 'dzasd'); nw += WL[-1] is not None if len(rows) else 0
            order = {}; P, Gt, Lt = [], [], []
            for i, ls, wl, mp in zip(rows, act, WL, MP):
                k = int(d['k'][i]); vis = {int(d['cid'][i, s]): s for s in range(K) if d['cid'][i, s] >= 0}
                gr = float(d['gref'][i]) if d['gref'] is not None and np.isfinite(d['gref'][i]) else None
                pred, dets = set(), []
                for l in ls:
                    if l == wl: pred.add('W'); continue
                    q = mp.get(l)
                    if q is not None:
                        pred.add(q)
                        if q in vis: dets.append([str(q), round(float(box_az(cal, d['box'][i, vis[q]])), 2), 'face']); continue
                        lab = str(q)
                    else:
                        o = order.setdefault(l, len(order)); pred.add(10 ** 6 + o); lab = f'c{o}'
                    if gr is None: continue
                    if a.mode == 'dz': dets.append([lab, round(float(itd2deg(np.array([gr]))[0]), 2), 'off'])
                    else: dets.append([lab, round(audio_az(cal, gr), 2), 'off'])
                P.append(pred); Gt.append({int(q) for q in d['talk'][i] if q >= 0}); Lt.append([k, dets])
            s = score_view(P, Gt, [None] * len(rows), d, rows)
            for k2, x in s.items(): tot[k2] = tot.get(k2, 0) + x
            tracks[names[v]] = Lt; preds[v] = [[int(d['k'][i]), sorted(str(x) for x in p)] for i, p in zip(rows, P)]
        gt = max(tot['gt'], 1)
        m = dict(src=src, mode=a.mode, tag=a.tag, s1=a.s1, DER=round((tot['miss'] + tot['fa'] + tot['conf']) / gt, 4), miss=round(tot['miss'] / gt, 4),
                 fa=round(tot['fa'] / gt, 4), conf=round(tot['conf'] / gt, 4), off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4), wearer_views=nw)
        json.dump(m, open(f'{a.out}/{a.name}_{src}.json', 'w'), indent=1); json.dump(tracks, open(f'{a.out}/{a.name}_{src}_tracks.json', 'w'))
        if a.save_pred: json.dump(preds, open(f'{a.out}/{a.name}_{src}_pred.json', 'w'))
        print('STD', src, json.dumps(m), flush=True)


if __name__ == '__main__':
    main()
