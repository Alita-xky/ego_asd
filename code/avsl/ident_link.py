"""Automatic track -> person linking by face (12-01): the face half of the identity memory, scored against the labels.

Per view, tracks are taken in order of first frame (as the memory block sees them). Slots hold the mean ArcFace vector
of their tracks (avsl.arc_feats arc.npz). A new track joins the most similar slot whose tracks do not overlap it in time
(two faces at once are two people) when cos >= t_link, else it opens a slot; a track without a usable vector opens its
own slot. Scored on tracks with a known person (note 0, person >= 0; Ego4D person from 'ent'): pairs of tracks, same
person vs same slot -> pairwise precision / recall / F1, and slots vs persons. --grid prints the sweep (choose t_link on
val, EasyCom has no val -> EgoCom's), --t_link is what gets saved.
记什么: <idx>/<src>_<split>_link_arc.npz: cid [N, K] slot id per face slot of every sample (aligned with <src>_<split>_ident.npz
        pid; -1 empty), t_link; <idx>/<src>_<split>_link_arc.json (scores of the saved t and the grid)
怎么用: python -m avsl.ident_link --srcs egocom,easycom9,ego4d --splits val,test --t_link 0.3 --grid 0.2,0.25,0.3,0.35,0.4,0.5
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J
from .ident_gt import base_of
from .temporal import index_arrays, K

R = J.R


def persons_of(src, m):
    if src.startswith('ego4d'): return np.array([int(e.split(':')[0]) for e in m['ent']], np.int64)
    return np.where(m['note'] == 0, m['identity'], -1).astype(np.int64)


def link_view(emb, f0, ln, t_link):
    """-> slot id per track (online, in order of first frame, no-overlap constraint)"""
    T = len(emb); cid = np.full(T, -1, np.int64); slots = []                       # slot: [sum vec, n, [(a, b)]]
    for ti in np.argsort(f0, kind='stable'):
        a, b = int(f0[ti]), int(f0[ti] + ln[ti]); e = emb[ti]; best, bs = -1, t_link
        if np.linalg.norm(e) > 0.5:
            for si, (vs, n, iv) in enumerate(slots):
                if any(x < b and a < y for x, y in iv): continue
                c = float(e @ vs) / (np.linalg.norm(vs) + 1e-9)
                if c >= bs: best, bs = si, c
        if best < 0: slots.append([e.copy(), 1, [(a, b)]]); best = len(slots) - 1
        else: slots[best][0] += e; slots[best][1] += 1; slots[best][2].append((a, b))
        cid[ti] = best
    return cid


def pair_counts(cid, per):
    ok = per >= 0; c, p = cid[ok], per[ok]; iu = np.triu_indices(len(c), 1)
    sp, sc = p[iu[0]] == p[iu[1]], c[iu[0]] == c[iu[1]]
    return dict(tp=int((sp & sc).sum()), fp=int((~sp & sc).sum()), fn=int((sp & ~sc).sum()), tracks=int(ok.sum()),
                persons=len(set(p.tolist())), slots=len(set(c.tolist())))


def prf(c):
    p = c['tp'] / max(c['tp'] + c['fp'], 1); r = c['tp'] / max(c['tp'] + c['fn'], 1)
    return dict(P=round(p, 4), R=round(r, 4), F1=round(2 * p * r / max(p + r, 1e-9), 4), tracks=c['tracks'], persons=c['persons'], slots=c['slots'])


def run(src, split, idx, t_link, grid, suffix=''):
    base = base_of(src, split); vi, kk, tid = index_arrays(src, split, idx); N = len(vi)
    ts = sorted(set(grid) | {t_link}); tot = {t: dict(tp=0, fp=0, fn=0, tracks=0, persons=0, slots=0) for t in ts}
    novec = ntr = 0; links = {}
    for v, V in enumerate(base.views):
        m = V.m; z = np.load(os.path.join(V.dir, 'arc.npz')); assert list(z['tid']) == list(m['tid']), V.dir
        per = persons_of(src, m); emb = z['emb']; novec += int((np.linalg.norm(emb, axis=1) <= 0.5).sum()); ntr += len(emb)
        for t in ts:
            cid = link_view(emb, m['f0'], m['len'], t); c = pair_counts(cid, per)
            for k2 in tot[t]: tot[t][k2] += c[k2]
            if t == t_link: links[v] = cid
    cid = np.full((N, K), -1, np.int64)
    for i in range(N):
        for s in range(K):
            t = int(tid[i, s])
            if t >= 0: cid[i, s] = links[t // 1000000][t % 1000000]
    res = {str(t): prf(tot[t]) for t in ts}
    out = dict(src=src, split=split, t_link=t_link, saved=res[str(t_link)], grid=res, tracks_without_vector=novec, tracks=ntr)
    np.savez(f'{idx}/{src}_{split}_link_arc{suffix}.npz', cid=cid, t_link=t_link)
    json.dump(out, open(f'{idx}/{src}_{split}_link_arc{suffix}.json', 'w'), indent=1)
    print('LINK', src, split, 't_link', t_link, json.dumps(res[str(t_link)]), 'novec', novec, '/', ntr, flush=True)
    for t in ts: print('  grid', t, json.dumps(res[str(t)]), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--splits', default='val,test')
    a.add_argument('--idx', default=f'{R}/s1x/J4E9_W3_s1/idx'); a.add_argument('--t_link', type=float, default=0.3)
    a.add_argument('--grid', default='0.2,0.25,0.3,0.35,0.4,0.5'); a.add_argument('--suffix', default='', help='output name link_arc<suffix>')
    a = a.parse_args(); grid = [float(x) for x in a.grid.split(',') if x]
    for src in a.srcs.split(','):
        for sp in a.splits.split(','):
            run(src, sp, a.idx, a.t_link, grid, a.suffix)
