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
12-21 --online 1 (writes link_arc_on): the rule above uses each track's whole-track mean vector and whole span = future
frames. Online version: running vectors from avsl.arc_online (arc_on.npz: mean of the <= 8 best-scored frames so far,
one event per change). Every track opens its own slot at its first frame; at each event (frame t) it re-decides with its
current vector against slots holding other tracks (sum of their current vectors), a slot being closed to it if any
of its tracks was on screen at a frame in [first frame of this track, t] (only the past is used: tracks are contiguous,
so that is "ended after this track began"). Best cos >= t_link wins, else it keeps / opens a slot of its own. A row at
frame k uses the slot the track had after its last decision at a frame <= k. Pair scores use each track's final slot.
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


def link_view_online(f0, ln, ev, t_link):
    """ev: [(frame, track, running unit vector of the track)] sorted -> per track [(frame, slot)] decisions (first = own slot at f0)"""
    T = len(f0); end = np.asarray(f0) + np.asarray(ln); NS = T + len(ev) + 1
    SV = np.zeros((NS, 512), np.float32); NV = np.zeros(NS, np.int64); mem = [set() for _ in range(NS)]
    asg = np.arange(T); hist = [[(int(f0[t]), t)] for t in range(T)]; nxt = T
    e = np.zeros((T, 512), np.float32); has = np.zeros(T, bool)
    for t in range(T): mem[t].add(t)
    for fr, ti, v in ev:
        if np.linalg.norm(v) < 0.5: continue
        if has[ti]: SV[asg[ti]] -= e[ti]; NV[asg[ti]] -= 1
        e[ti] = v; has[ti] = True; cur = asg[ti]; SV[cur] += e[ti]; NV[cur] += 1
        cand = np.where(NV > 0)[0]; cand = cand[(cand != cur) | (NV[cand] > 1)]
        best, bs = -1, t_link
        if len(cand):
            V = SV[cand] - np.where((cand == cur)[:, None], e[ti][None], 0)
            c = V @ e[ti] / (np.linalg.norm(V, axis=1) + 1e-9)
            for j in np.argsort(-c):
                if c[j] < bs: break
                s = int(cand[j]); others = [u for u in mem[s] if u != ti]
                if others and max(min(int(end[u]), fr + 1) for u in others) > f0[ti]: continue   # one of them was on screen with this track (past only)
                best = s; break
        if best < 0:
            if len(mem[cur]) == 1: continue                                # already alone: stay
            best = nxt; nxt += 1
        if best == cur: continue
        SV[cur] -= e[ti]; NV[cur] -= 1; mem[cur].discard(ti); SV[best] += e[ti]; NV[best] += 1; mem[best].add(ti)
        asg[ti] = best; hist[ti].append((int(fr), best))
    return hist


def online_events(z, T):
    ev = [(int(k), int(t), v) for k, t, v in zip(z['eframe'], z['etrack'], z['evec'])]
    ev.sort(key=lambda x: (x[0], x[1])); return ev


def pair_counts(cid, per):
    ok = per >= 0; c, p = cid[ok], per[ok]; iu = np.triu_indices(len(c), 1)
    sp, sc = p[iu[0]] == p[iu[1]], c[iu[0]] == c[iu[1]]
    return dict(tp=int((sp & sc).sum()), fp=int((~sp & sc).sum()), fn=int((sp & ~sc).sum()), tracks=int(ok.sum()),
                persons=len(set(p.tolist())), slots=len(set(c.tolist())))


def prf(c):
    p = c['tp'] / max(c['tp'] + c['fp'], 1); r = c['tp'] / max(c['tp'] + c['fn'], 1)
    return dict(P=round(p, 4), R=round(r, 4), F1=round(2 * p * r / max(p + r, 1e-9), 4), tracks=c['tracks'], persons=c['persons'], slots=c['slots'])


def run_online(src, split, idx, t_link, suffix='_on'):
    import bisect
    base = base_of(src, split); vi, kk, tid = index_arrays(src, split, idx); N = len(vi)
    tot = dict(tp=0, fp=0, fn=0, tracks=0, persons=0, slots=0); hists = {}; novec = ntr = nsw = 0
    for v, V in enumerate(base.views):
        m = V.m; z = np.load(os.path.join(V.dir, 'arc_on.npz')); assert list(z['tid']) == list(m['tid']), V.dir
        T = len(m['tid']); h = link_view_online(m['f0'], m['len'], online_events(z, T), t_link); hists[v] = h
        novec += T - len(set(z['etrack'].tolist())); ntr += T; nsw += sum(len(x) > 2 for x in h)
        c = pair_counts(np.array([x[-1][1] for x in h], np.int64), persons_of(src, m))
        for k2 in tot: tot[k2] += c[k2]
    cid = np.full((N, K), -1, np.int64)
    for i in range(N):
        for s in range(K):
            t = int(tid[i, s])
            if t < 0: continue
            h = hists[t // 1000000][t % 1000000]; j = bisect.bisect_right([x[0] for x in h], int(kk[i])) - 1
            cid[i, s] = h[max(j, 0)][1]
    res = prf(tot); out = dict(src=src, split=split, t_link=t_link, online=True, saved=res, tracks_without_vector=novec, tracks=ntr, tracks_moved_twice=nsw)
    np.savez(f'{idx}/{src}_{split}_link_arc{suffix}.npz', cid=cid, t_link=t_link)
    json.dump(out, open(f'{idx}/{src}_{split}_link_arc{suffix}.json', 'w'), indent=1)
    print('LINK_ONLINE', src, split, 't_link', t_link, json.dumps(res), 'novec', novec, '/', ntr, 'moved>1', nsw, flush=True)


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
    a.add_argument('--online', type=int, default=0, help='1: causal linking from arc_on.npz (suffix defaults to _on)')
    a = a.parse_args(); grid = [float(x) for x in a.grid.split(',') if x]
    for src in a.srcs.split(','):
        for sp in a.splits.split(','):
            if a.online: run_online(src, sp, a.idx, a.t_link, a.suffix or '_on')
            else: run(src, sp, a.idx, a.t_link, grid, a.suffix)
