"""AVTrack zero-shot face-level AP for ours and the off-the-shelf ASD models, on the same faces.

Faces = every face track row at a labelled frame with a label (speaking 1 / 0 from the sounding-person masks,
avtrack_prep.py). Ours scores at most AVSL_K=8 faces per frame (slots in track order): 'all' counts its unscored faces
as not speaking (lowest score), 'k8' = only the faces ours scored (the subset every method is also given there).
TalkNet / Light-ASD: logits from asd_infer (score_<name>.npy, row-aligned with the cache meta).
记什么: $V/ap_<tag>.json  怎么用: python -m avsl.avt_ap --runs W3_s1,G3,... --asd talknet_ava,lightasd_ava --tag step1
"""
import argparse, glob, json, os
import numpy as np
from .hard_boot import ap
from .avt_hota import ours_scores

V = os.environ['V']; CACHE = os.environ['AVSL_CACHE']; ASD = os.environ['ASD_CACHE']


def main():
    g = argparse.ArgumentParser(); g.add_argument('--runs', default=''); g.add_argument('--asd', default=''); g.add_argument('--tag', default='step1')
    a = g.parse_args()
    cat = {os.path.basename(f)[:-5]: json.load(open(f))['category'] for f in glob.glob(f"{os.environ['EGO_META']}/parts/*.json")}
    rows = {}                                                      # clip -> (rows, labels) of labelled faces
    for c in sorted(cat):
        m = np.load(f'{CACHE}/{c}/P1/meta.npz'); r = np.where(m['speaking'] >= 0)[0]; rows[c] = (r, m['speaking'][r].astype(int))
    S = {}
    for run in [x for x in a.runs.split(',') if x]:
        o = ours_scores(run); S[run] = {c: o[c][rows[c][0]] if c in o else np.full(len(rows[c][0]), np.nan) for c in rows}
    for nm in [x for x in a.asd.split(',') if x]:
        S[nm] = {c: np.load(f'{ASD}/{c}/P1/score_{nm}.npy')[rows[c][0]] for c in rows}
    y = np.concatenate([rows[c][1] for c in rows]); cc = np.concatenate([[cat[c]] * len(rows[c][1]) for c in rows])
    k8 = np.ones(len(y), bool)
    for run in [x for x in a.runs.split(',') if x]: k8 &= np.isfinite(np.concatenate([S[run][c] for c in rows]))
    res = {'faces': int(len(y)), 'pos': int(y.sum()), 'k8_faces': int(k8.sum()), 'k8_pos': int(y[k8].sum()), 'methods': {}}
    for nm, d in S.items():
        s = np.concatenate([d[c] for c in rows]).astype(float); miss = ~np.isfinite(s); s[miss] = -1e9
        r = {'unscored': int(miss.sum()), 'AP_all': round(ap(s, y), 4), 'AP_k8': round(ap(s[k8], y[k8]), 4), 'by_category_k8': {}}
        for k in sorted(set(cc)):
            sel = k8 & (cc == k)
            if y[sel].sum() and (y[sel] == 0).sum(): r['by_category_k8'][k] = [int(sel.sum()), round(ap(s[sel], y[sel]), 3)]
        res['methods'][nm] = r
        print(f"{nm:14s} AP_all {r['AP_all']:.3f}  AP_k8 {r['AP_k8']:.3f}  unscored {r['unscored']}", flush=True)
    print('faces', res['faces'], 'pos', res['pos'], f"(chance {res['pos'] / res['faces']:.3f})", 'k8', res['k8_faces'], 'pos', res['k8_pos'], f"(chance {res['k8_pos'] / max(res['k8_faces'], 1):.3f})")
    json.dump(res, open(f'{V}/ap_{a.tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
