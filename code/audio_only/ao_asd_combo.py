"""12-21 combination baseline "diarization + ASD" (advisor 12-16): DiariZen says WHEN and HOW MANY (its speaker clusters),
a fine-tuned ASD model (TalkNet) says WHICH VISIBLE FACE each cluster is. EasyCom9 / EgoCom only (HOTA needs directions;
on Ego4D a one-to-one cluster renaming leaves DiariZen's DER unchanged, so the DiariZen row already is the combination).

who   = DiariZen cluster, active in a 0.2 s window if its turns cover >= 0.1 s of it (= score_audio_only.py)
wearer= the cluster whose mean wearer probability (C2L's wearer head, the same help the ASD rows get) is > 0.5 -> 'W'
face  = Hungarian on C[cluster, person] = windows where the cluster is active, the person (face linking of
        avsl.ident_link, the same as ours) is visible and the ASD probability of that face > 0.5; mapped if C > 0
where = mapped person visible now: head-box azimuth; mapped but not visible: last seen azimuth - head turn since
        (video yaw), as in avsl.memory op E; never mapped: the ear pair's GCC-PHAT peak mirrored behind ('gref')
Scored with exactly the scorers of the main table (avsl.ident.score_view; avsl.track_eval on the saved tracks).
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9; cd $R/code
        python3 audio_only/ao_asd_combo.py --tag diarizen_v2 --s1 $R/s1x/ASDC_talknet_ft_m3 --name combo_diarizen_talknet
"""
import argparse, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from avsl.ident import load, score_view
from avsl.ident_gt import base_of
from avsl.memory import box_az, audio_az, wrap, extra_inputs
from avsl.temporal import K

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; A = os.environ.get('AO', f'{R}/audio_only'); G = f'{R}/ec/trackgt'
CFG = {'easycom9': (f'{G}/box2az.json', f'{G}/easycom9_test_gt.json'), 'egocom': (f'{G}/egocom_box2az_v2.json', f'{G}/egocom_test_gt_v3.json')}


def rttm(f): return [(float(p[3]), float(p[3]) + float(p[4]), p[7]) for p in (l.split() for l in open(f)) if p and p[0] == 'SPEAKER']


def online_maps(d, rows, act):
    """12-22 online: at each row, wearer cluster = the cluster with the highest mean wearer probability over ITS past
    active rows (if > 0.5), and the cluster->person map = Hungarian on the co-occurrence counts accumulated so far
    (the wearer cluster of that moment left out). Same rules as the offline version, past rows only."""
    pw, C, order, WL, MP = {}, {}, {}, [], []; wl, mp, dirty = None, {}, False
    for i, ls in zip(rows, act):
        for l in ls:
            order.setdefault(l, len(order)); x = pw.setdefault(l, [0.0, 0]); x[0] += float(d['pw'][i]); x[1] += 1
        best = max(pw, key=lambda l: pw[l][0] / pw[l][1]) if pw else None
        nwl = best if best is not None and pw[best][0] / pw[best][1] > 0.5 else None
        dirty |= nwl != wl; wl = nwl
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
    return WL, MP, sorted(order, key=order.get)


def main():
    g = argparse.ArgumentParser(); g.add_argument('--tag', default='diarizen_v2'); g.add_argument('--s1', required=True)
    g.add_argument('--name', default='combo'); g.add_argument('--out', default=f'{R}/ident/combo')
    g.add_argument('--video_yaw', default=f'{R}/ec/meta9/video_yaw_v2.json'); g.add_argument('--link_suffix', default='_on', help='12-21: online face linking')
    g.add_argument('--online', type=int, default=0, help='12-22: wearer cluster and cluster->person map from the past rows only')
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    vyaw = json.load(open(a.video_yaw))
    for src in ['easycom9', 'egocom']:
        cal = json.load(open(CFG[src][0])); idx = f'{a.s1}/idx'
        d = load(src, 'test', a.s1, idx, '', '', '', 'arc', a.link_suffix); d = extra_inputs(d, src, 'test', a.s1, '')
        V = base_of(src, 'test').views; names = [os.path.basename(os.path.dirname(v.dir)) for v in V]
        if len(names) != len(set(names)): names = [os.path.basename(os.path.dirname(v.dir)) + '/' + os.path.basename(v.dir) for v in V]
        tot, tracks, nmap, nw = {}, {}, [0, 0], 0
        for v in np.unique(d['vi']):
            v = int(v); rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            turns = rttm(f'{A}/out/{a.tag}/{src}/{v}.rttm'); yaw = {int(k): float(x) for k, x in vyaw[names[v]].items()}
            act = []
            for i in rows:
                t0 = d['k'][i] / 25.0 - 0.1; t1 = t0 + 0.2; lab = {}
                for s, e, l in turns:
                    ov = min(e, t1) - max(s, t0)
                    if ov > 0: lab[l] = lab.get(l, 0) + ov
                act.append(sorted(l for l, o in lab.items() if o >= 0.1))
            if a.online: WL, MP, cl = online_maps(d, rows, act)
            else:
                pw = {}
                for i, ls in zip(rows, act):
                    for l in ls: pw.setdefault(l, []).append(float(d['pw'][i]))
                wl = max(pw, key=lambda l: np.mean(pw[l])) if pw else None
                if wl is not None and np.mean(pw[wl]) <= 0.5: wl = None
                cl = sorted({l for ls in act for l in ls} - {wl}); ps = sorted({int(q) for i in rows for q in d['cid'][i] if q >= 0})
                C = np.zeros((len(cl), len(ps)))
                for i, ls in zip(rows, act):
                    for s in range(K):
                        q = int(d['cid'][i, s])
                        if q < 0 or d['pf'][i, s] <= 0.5: continue
                        for l in ls:
                            if l != wl: C[cl.index(l), ps.index(q)] += 1
                mp = {}
                if len(cl) and len(ps):
                    r, c = linear_sum_assignment(-C); mp = {cl[x]: ps[y] for x, y in zip(r, c) if C[x, y] > 0}
                WL, MP = [wl] * len(rows), [mp] * len(rows)
            nw += WL[-1] is not None if len(rows) else 0; nmap[0] += len(MP[-1]) if len(rows) else 0; nmap[1] += len(cl)
            P, Gt, L, last = [], [], [], {}
            for i, ls, wl, mp in zip(rows, act, WL, MP):
                k = int(d['k'][i]); yn = yaw.get(k); vis = {}
                for s in range(K):
                    q = int(d['cid'][i, s])
                    if q < 0: continue
                    vis[q] = s
                    if yn is not None: last[q] = (box_az(cal, d['box'][i, s]), yn)
                pred, dets = set(), []
                for l in ls:
                    if l == wl: pred.add('W'); continue
                    q = mp.get(l)
                    if q is not None:
                        pred.add(q)
                        if q in vis: dets.append([str(q), round(float(box_az(cal, d['box'][i, vis[q]])), 2), 'face']); continue
                        if q in last and yn is not None:
                            az0, y0 = last[q]; dets.append([str(q), round(float(wrap(az0 - wrap(yn - y0))), 2), 'off']); continue
                    else: pred.add(10**6 + cl.index(l))   # 12-21: int id like the linked persons (score_view sorts ints), never a real cid
                    if d['gref'] is not None and np.isfinite(d['gref'][i]):
                        dets.append([str(q if q is not None else l), round(audio_az(cal, float(d['gref'][i])), 2), 'off'])
                P.append(pred); Gt.append({int(q) for q in d['talk'][i] if q >= 0}); L.append([k, dets])
            s = score_view(P, Gt, [None] * len(rows), d, rows)
            for k2, x in s.items(): tot[k2] = tot.get(k2, 0) + x
            tracks[names[v]] = L
        gt = max(tot['gt'], 1)
        m = dict(src=src, tag=a.tag, s1=a.s1, DER=round((tot['miss'] + tot['fa'] + tot['conf']) / gt, 4), miss=round(tot['miss'] / gt, 4),
                 fa=round(tot['fa'] / gt, 4), conf=round(tot['conf'] / gt, 4), off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4),
                 clusters_mapped=nmap[0], clusters=nmap[1], wearer_cluster_views=nw)
        json.dump(m, open(f'{a.out}/{a.name}_{src}.json', 'w'), indent=1); json.dump(tracks, open(f'{a.out}/{a.name}_{src}_tracks.json', 'w'))
        print('COMBO', src, json.dumps(m), flush=True)


if __name__ == '__main__':
    main()
