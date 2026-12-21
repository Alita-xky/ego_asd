"""12-21 causal ArcFace identity vectors per face track, for ONLINE face linking (avsl.ident_link --online 1).

The offline vector (avsl.arc_feats / labels.faces / ego4d_det) = mean ArcFace of the <= 8 best frames of the WHOLE track
-> uses frames from the track's future. Here, at every frame k, a track's vector = mean ArcFace of the <= 8 frames with
the highest face-detection score among its frames <= k (frames with SCRFD landmarks first; a frame without landmarks
only counts while the track has none, crop from the box). The vector changes only when a frame enters that top 8; each
change is one event (k, track, vector). At the end of a track the set is (close to) the offline top 8 (egocom: the same
score rule; easycom9 offline spread 8 frames evenly instead), so mainly the moments before the end differ.
  egocom / easycom9: per-frame detection score, landmarks and det flag stored by the face stage (labels_out work files)
  ego4d / ego4d_det: SCRFD run on every 2nd frame (25 fps clock) of the test clips once (cached per clip), each track box
                     matched to a detection by IoU >= 0.3 -> score + landmarks; unmatched = box crop, score -1
Only the test views (t_link stays 0.25 as chosen on val before; nothing is tuned here).
记什么: <view dir>/arc_on.npz: tid, eframe [E], etrack [E], evec [E,512] (running unit vector after each change),
        femb/ftrack/fframe/fdet = the embedded frames;  $R/ident/online/e4d_det/<clip>.npz = SCRFD of every 2nd frame
怎么用: . $R/zhao_env.sh; cd $R/code; EGO_DEV=cpu EGO_MODELS=$R/models python -m avsl.arc_online --src egocom --shard 0 --nshards 8
        (ego4d first: --src e4d_detect --shard i --nshards n, then --src ego4d / ego4d_det)
"""
import argparse, os, time
import numpy as np
from .arc_feats import WORK, SFPS, conv_p, grab_frames, session_runs, box_kps
from .ident_gt import base_of

TOP, STEP = 8, 2
R = '/home/ma-user/modelarts/user-job-dir/ego_asd'; DETC = f'{R}/ident/online/e4d_det'


def plan(cands):
    """cands: time-ordered [(k, score, det, payload)] of one track -> entries [(k, det, payload)], steps [(k, [entry ids])]"""
    cur, ent, steps = [], [], []
    for k, sc, det, pay in cands:
        key = (1 if det else 0, sc)
        if len(cur) >= TOP and key <= min(c[0] for c in cur): continue
        if len(cur) >= TOP: cur.remove(min(cur, key=lambda c: c[0]))
        cur.append((key, len(ent))); ent.append((k, det, pay)); steps.append((k, [c[1] for c in cur]))
    return ent, steps


def save(vdir, m, plans, crop_of):
    """plans: {ti: (entries, steps)}; crop_of: {(ti, entry id): 112x112 crop}"""
    from labels.faces import embed
    keys = sorted(crop_of); femb = embed([crop_of[x] for x in keys]).astype(np.float32) if keys else np.zeros((0, 512), np.float32)
    row = {x: i for i, x in enumerate(keys)}; ef, et, ev = [], [], []
    for ti, (ent, steps) in plans.items():
        for k, ids in steps:
            ids = [i for i in ids if (ti, i) in row]
            if not ids: continue
            dets = [i for i in ids if ent[i][1]]; use = dets or ids
            x = femb[[row[(ti, i)] for i in use]].mean(0); ef.append(k); et.append(ti); ev.append(x / (np.linalg.norm(x) + 1e-9))
    np.savez(os.path.join(vdir, 'arc_on.npz'), tid=m['tid'], eframe=np.array(ef, np.int64), etrack=np.array(et, np.int64),
             evec=np.array(ev, np.float32).reshape(-1, 512), femb=femb, ftrack=np.array([x[0] for x in keys], np.int64),
             fframe=np.array([plans[t][0][i][0] for t, i in keys], np.int64), fdet=np.array([plans[t][0][i][1] for t, i in keys], bool))
    return len(m['tid']), len(keys), len(ef)


def stored_plans(tracks):
    plans = {}
    for ti, t in tracks:
        fr = np.asarray(t['frames']); sc = np.asarray(t['score'], np.float32); det = np.asarray(t['det'], bool)
        plans[ti] = plan([(int(fr[j]), float(sc[j]), bool(det[j]), np.asarray(t['kps'][j], np.float32)) for j in range(len(fr))])
    return plans


def do_egocom(vdir, m):
    from labels.common import conv_info
    from labels.faces import frames25, arc_crop
    conv, p = conv_p(vdir + '/meta.npz'); tr = np.load(f'{WORK["egocom"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']
    plans = stored_plans([(ti, tr[int(str(tid).split('_T')[1])]) for ti, tid in enumerate(m['tid'])])
    want = {}
    for ti, (ent, _) in plans.items():
        for i, (k, det, kps) in enumerate(ent):
            if det: want.setdefault(k, []).append((ti, i, kps))                # as labels.faces: only frames with landmarks
    crop_of = {}
    if want:
        for k, img in frames25(conv_info(conv)['videos'][p]['mp4'], max(want) + 1):
            for ti, i, kps in want.get(k, []): crop_of[(ti, i)] = arc_crop(img, kps)
    return save(vdir, m, plans, crop_of)


def do_easycom(vdir, m):
    from labels.faces import arc_crop
    conv, p = conv_p(vdir + '/meta.npz'); s, r = int(conv[4:6]), int(conv.split('_R')[1])
    segs = session_runs(s)[r]; t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]
    z = np.load(f'{WORK["easycom9"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']
    assert len(z) == len(m['tid']), (vdir, len(z), len(m['tid']))
    plans = stored_plans(list(enumerate(z))); want = {}
    for ti, (ent, _) in plans.items():
        for i, (k, det, kps) in enumerate(ent): want.setdefault(int(round(0.8 * k)), []).append((ti, i, kps))
    crop_of = {}
    for (v, _, nf, _), o in zip(segs, fo):
        local = {i - o for i in want if o <= i < o + nf}
        for i, img in grab_frames(v, local, banner=True, offset=o):
            for ti, e, kps in want[i]: crop_of[(ti, e)] = arc_crop(img, kps)
    return save(vdir, m, plans, crop_of)


def clip_mp4(conv): return f'{R}/ego4d/v2/clips/{conv}.mp4'


def vmap(mp4, ks):
    import cv2
    cap = cv2.VideoCapture(mp4); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release(); vk = {}
    for k in ks: vk.setdefault(int(round(k / 25.0 * fps)), []).append(k)
    return vk


def e4d_detect(conv, n):
    """SCRFD on every STEP-th frame of a clip -> cache {k: (boxes, scores, kps)}"""
    from labels.faces import detect
    out = f'{DETC}/{conv}.npz'
    if os.path.exists(out): return
    vk = vmap(clip_mp4(conv), range(0, n, STEP)); K, B, S, L = [], [], [], []
    for i, img in grab_frames(clip_mp4(conv), set(vk)):
        b, s, kp = detect(img)
        for k in vk[i]:
            for j in range(len(b)): K.append(k); B.append(b[j][:4]); S.append(float(s[j])); L.append(kp[j])
    np.savez(out + '.tmp.npz', k=np.array(K, np.int64), box=np.array(B, np.float32).reshape(-1, 4), score=np.array(S, np.float32),
             kps=np.array(L, np.float32).reshape(-1, 5, 2), n=n)
    os.replace(out + '.tmp.npz', out)


def do_ego4d(vdir, m):
    from labels.faces import arc_crop, iou_mat
    conv, _ = conv_p(vdir + '/meta.npz'); D = np.load(f'{DETC}/{conv}.npz'); byk = {}
    for j, k in enumerate(D['k']): byk.setdefault(int(k), []).append(j)
    f0, ln, off, boxes = m['f0'], m['len'], m['off'], m['boxes']; plans = {}
    for ti in range(len(m['tid'])):
        c = []
        for j in range(int(ln[ti])):
            k = int(f0[ti] + j)
            if k % STEP: continue
            b = boxes[off[ti] + j]; js = byk.get(k, [])
            if js:
                iou = iou_mat(b[None], D['box'][js])[0]; a = int(iou.argmax())
                if iou[a] >= 0.3: c.append((k, float(D['score'][js[a]]), True, D['kps'][js[a]])); continue
            c.append((k, -1.0, False, box_kps(b)))
        plans[ti] = plan(c)
    want = {}
    for ti, (ent, _) in plans.items():
        for i, (k, det, kps) in enumerate(ent): want.setdefault(k, []).append((ti, i, kps))
    vk = vmap(clip_mp4(conv), want); crop_of = {}
    for i, img in grab_frames(clip_mp4(conv), set(vk)):
        for k in vk[i]:
            for ti, e, kps in want[k]: crop_of[(ti, e)] = arc_crop(img, np.asarray(kps, np.float32))
    return save(vdir, m, plans, crop_of)


def main():
    g = argparse.ArgumentParser(); g.add_argument('--src', required=True, choices=['egocom', 'easycom9', 'ego4d', 'ego4d_det', 'e4d_detect'])
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1); g.add_argument('--redo', type=int, default=0)
    a = g.parse_args(); t0 = time.time()
    if a.src == 'e4d_detect':
        os.makedirs(DETC, exist_ok=True); views = base_of('ego4d', 'test').views[a.shard::a.nshards]
        for V in views:
            t1 = time.time(); conv, _ = conv_p(V.dir + '/meta.npz'); e4d_detect(conv, int(V.m['n']))
            print(f'E4D_DETECT {conv} {time.time() - t1:.0f}s', flush=True)
        print(f'ARC_ON_DONE e4d_detect shard {a.shard}/{a.nshards} views {len(views)} {(time.time() - t0) / 60:.1f} min', flush=True); return
    views = base_of(a.src, 'test').views[a.shard::a.nshards]
    fn = {'egocom': do_egocom, 'easycom9': do_easycom, 'ego4d': do_ego4d, 'ego4d_det': do_ego4d}[a.src]
    for V in views:
        if os.path.exists(V.dir + '/arc_on.npz') and not a.redo: continue
        t1 = time.time(); T, F, E = fn(V.dir, V.m)
        print(f'ARC_ON {a.src} {V.dir} tracks {T} embedded {F} events {E} {time.time() - t1:.0f}s', flush=True)
    print(f'ARC_ON_DONE {a.src} shard {a.shard}/{a.nshards} views {len(views)} {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
