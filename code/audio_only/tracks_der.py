"""12-26 window-level DER of a tracks json (avsl.track_eval format) with EXACTLY the main-table scorer.
Rows, wearer and ground truth come from avsl.ident.load(src, 'test', s1, idx, '', '', '', 'arc', '_on') (same rows as our
method, as in audio_only/ao_asd_combo.py); per 0.2 s window k the predicted set P = the ids the tracks json lists at k
(any kind: face / off), each id renamed to an int 10**6 + j per view (never a real person id; score_view sorts ints and
maps ids to GT persons by Hungarian itself). Gt = {q in d['talk'][i], q >= 0} (wearer included, so a method that never
outputs the wearer misses that speech). DER = (miss + fa + conf) / gt, summed over views (avsl.ident.score_view).
记什么: <out>.json {src, tracks, DER, miss, fa, conf, gt, windows, windows_without_track_entry, views}
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9; cd $R/code
        python3 audio_only/tracks_der.py --src easycom9 --tracks <x>_easycom9_tracks.json --s1 $R/s1x/C2Lc_s1 --out <dir>/<name>_easycom9_der
        --gt_tracks <gt.json>: score the HOTA ground truth json itself as predictions (alignment check: DER = wearer share)
"""
import argparse, json, os
import numpy as np
from avsl.ident import load, score_view
from avsl.ident_gt import base_of


def main():
    g = argparse.ArgumentParser(); g.add_argument('--src', required=True, choices=['easycom9', 'egocom'])
    g.add_argument('--tracks', required=True); g.add_argument('--s1', required=True); g.add_argument('--out', required=True)
    g.add_argument('--gt_tracks', type=int, default=0, help='1: --tracks is a track_eval GT json ([k, [[pid, az, .., vis], ..]])')
    a = g.parse_args()
    T = json.load(open(a.tracks)); idx = f'{a.s1}/idx'
    d = load(a.src, 'test', a.s1, idx, '', '', '', 'arc', '_on')
    V = base_of(a.src, 'test').views; names = [os.path.basename(os.path.dirname(v.dir)) for v in V]
    if len(names) != len(set(names)): names = [os.path.basename(os.path.dirname(v.dir)) + '/' + os.path.basename(v.dir) for v in V]
    tot, nomiss, per_view = {}, 0, {}
    for v in np.unique(d['vi']):
        v = int(v); rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
        if names[v] not in T: print('VIEW_NOT_IN_TRACKS', names[v], flush=True)
        L = {int(k): dets for k, dets in T.get(names[v], [])}; ren = {}
        P, Gt = [], []
        for i in rows:
            k = int(d['k'][i])
            if k not in L: nomiss += 1
            ids = {str(x[0]) for x in L.get(k, [])}
            P.append({ren.setdefault(x, 10**6 + len(ren)) for x in sorted(ids)})
            Gt.append({int(q) for q in d['talk'][i] if q >= 0})
        s = score_view(P, Gt, [None] * len(rows), d, rows)
        for k2, x in s.items(): tot[k2] = tot.get(k2, 0) + x
        gv = max(s['gt'], 1)
        per_view[names[v]] = dict(DER=round((s['miss'] + s['fa'] + s['conf']) / gv, 4), gt=s['gt'], ids=len(ren))
    gt = max(tot['gt'], 1)
    m = dict(src=a.src, tracks=a.tracks, s1=a.s1, DER=round((tot['miss'] + tot['fa'] + tot['conf']) / gt, 4), miss=round(tot['miss'] / gt, 4),
             fa=round(tot['fa'] / gt, 4), conf=round(tot['conf'] / gt, 4), gt=int(tot['gt']), windows=int(tot['windows']),
             windows_without_track_entry=nomiss, views=per_view)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(m, open(a.out + '.json', 'w'), indent=1)
    print('TRACKS_DER', json.dumps({k: m[k] for k in ('src', 'DER', 'miss', 'fa', 'conf', 'gt', 'windows', 'windows_without_track_entry')}), flush=True)


if __name__ == '__main__':
    main()
