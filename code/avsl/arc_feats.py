"""ArcFace identity vector per face track (12-01): the face half of the identity memory (avsl.ident --link arc).

Per view directory of a source (<cache>/<conv>/P<p> with the meta.npz of avsl.prep / easycom_prep / ego4d_prep) writes
arc.npz:
  tid [T]         track ids as in meta.npz
  emb [T, 512]    unit ArcFace (w600k_r50) vector = mean of the per-frame vectors; zero vector when no usable frame
  nfr [T]         frames used; ndet [T] of them with SCRFD landmarks (the rest: landmark layout estimated from the box)
  femb [F, 512], ftrack [F], fframe [F], fdet [F]   the per-frame vectors (<= --maxf per track, spread over the track)
Sources: egocom = the vector labels.faces already stored per track (labels_out/<conv>/work/faces_P<p>.npz 'emb', no
per-frame vectors); easycom9 = landmarks stored by avsl.easycom_prep (ec/labels_out/<conv>/work/faces_P<p>.npz), frames
decoded from the session videos (20 fps, photo banner dropped, 25 fps frame k -> 20 fps frame round(0.8 k)); ego4d =
SCRFD run again on the chosen frames of the clip video (landmarks were not stored), detection matched to the
annotated box by IoU >= 0.3, else the default landmark layout inside the box.
怎么用: . $R/zhao_env.sh; EGO_DEV=cpu EGO_MODELS=$R/models python -m avsl.arc_feats --src ego4d --shard 0 --nshards 12
"""
import argparse, glob, os, time
import numpy as np, cv2

R = os.environ.get('EGO_R', '/home/ma-user/modelarts/user-job-dir/ego_asd')
CACHE = {'egocom': f'{R}/avsl_cache', 'easycom9': f'{R}/ec/avsl_cache', 'ego4d': f'{R}/ego4d/avsl_cache'}
WORK = {'egocom': f'{R}/labels_out', 'easycom9': f'{R}/ec/labels_out'}
EC = os.environ.get('EASYCOM', f'{R}/easycom/data')
FPS, SFPS = 25, 20
LAY0 = np.array([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]], np.float32) / 112


def pick(n, maxf):
    """positions spread evenly over 0..n-1"""
    return np.unique(np.round(np.linspace(0, n - 1, min(maxf, n))).astype(int))


def box_kps(b):
    return (b[None, :2] + LAY0 * (b[None, 2:] - b[None, :2])).astype(np.float32)


def conv_p(view):
    d = os.path.dirname(view)
    return os.path.basename(os.path.dirname(d)), int(os.path.basename(d)[1:])


def grab_frames(mp4, want, banner=False, offset=0):
    """yield (video frame index + offset, BGR frame) for the frame indices in `want` (set, video clock), sequential decode"""
    if not want: return
    cap = cv2.VideoCapture(mp4); last = max(want); i = 0
    while i <= last:
        if not cap.grab(): break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                if banner: fr = fr[:, fr.shape[1] - 1920:]
                yield i + offset, fr
        i += 1
    cap.release()


def finish(view, m, crops, meta):
    """crops: list of 112x112 BGR; meta: list of (track index, frame k, det flag) -> arc.npz"""
    from labels.faces import embed
    T = len(m['tid']); femb = embed(crops).astype(np.float32) if crops else np.zeros((0, 512), np.float32)
    ftrack = np.array([x[0] for x in meta], np.int64); fframe = np.array([x[1] for x in meta], np.int64); fdet = np.array([x[2] for x in meta], bool)
    emb = np.zeros((T, 512), np.float32); nfr = np.zeros(T, np.int64); ndet = np.zeros(T, np.int64)
    for ti in range(T):
        rows = np.where(ftrack == ti)[0]
        if not len(rows): continue
        use = rows[fdet[rows]] if fdet[rows].any() else rows          # detected landmarks beat box-layout crops
        e = femb[use].mean(0); emb[ti] = e / (np.linalg.norm(e) + 1e-9); nfr[ti] = len(use); ndet[ti] = int(fdet[rows].sum())
    np.savez(os.path.join(os.path.dirname(view), 'arc.npz'), tid=m['tid'], emb=emb, nfr=nfr, ndet=ndet,
             femb=femb, ftrack=ftrack, fframe=fframe, fdet=fdet)
    return T, int((nfr > 0).sum()), int((ndet > 0).sum())


def do_egocom(view, m, a):
    conv, p = conv_p(view); z = np.load(f'{WORK["egocom"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']
    T = len(m['tid']); emb = np.zeros((T, 512), np.float32); nfr = np.zeros(T, np.int64); ndet = np.zeros(T, np.int64)
    for ti, tid in enumerate(m['tid']):
        t = z[int(tid.split('_T')[1])]; e = np.asarray(t['emb'], np.float32)
        if np.isfinite(e).all() and np.linalg.norm(e) > 0.5:
            emb[ti] = e / np.linalg.norm(e); nfr[ti] = min(8, int(t['det'].sum())); ndet[ti] = nfr[ti]
    np.savez(os.path.join(os.path.dirname(view), 'arc.npz'), tid=m['tid'], emb=emb, nfr=nfr, ndet=ndet,
             femb=np.zeros((0, 512), np.float32), ftrack=np.zeros(0, np.int64), fframe=np.zeros(0, np.int64), fdet=np.zeros(0, bool))
    return T, int((nfr > 0).sum()), int((ndet > 0).sum())


def session_runs(s):
    """as avsl.easycom_prep.session_runs: the mp4 segments of each run of a session, [(path, start s, frames, banner px)]"""
    tcode = lambda path: (lambda mm, ss, ms: int(mm) * 60 + int(ss) + int(ms) / 1000)(*os.path.basename(path)[:9].split('-'))
    vids = sorted(glob.glob(f'{EC}/Main/Video_Compressed/Session_{s}/*.mp4'), key=tcode); runs = []
    for v in vids:
        c = cv2.VideoCapture(v); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); bw = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)) - 1920; c.release()
        if runs and abs(tcode(v) - (runs[-1][-1][1] + runs[-1][-1][2] / SFPS)) < 0.5: runs[-1].append((v, tcode(v), n, bw))
        else: runs.append([(v, tcode(v), n, bw)])
    return runs


def do_easycom(view, m, a):
    from labels.faces import arc_crop
    conv, p = conv_p(view); s, r = int(conv[4:6]), int(conv.split('_R')[1])
    segs = session_runs(s)[r]; t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]
    z = np.load(f'{WORK["easycom9"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']
    assert len(z) == len(m['tid']), (view, len(z), len(m['tid']))
    want = {}                                                        # 20 fps frame -> [(track, k, kps, det)]
    for ti, t in enumerate(z):
        fr = np.asarray(t['frames']); det = np.asarray(t['det'], bool); cand = np.where(det)[0] if det.any() else np.arange(len(fr))
        for j in cand[pick(len(cand), a.maxf)]:
            want.setdefault(int(round(0.8 * fr[j])), []).append((ti, int(fr[j]), np.asarray(t['kps'][j], np.float32), bool(det[j])))
    crops, meta = [], []
    for (v, _, nf, _), o in zip(segs, fo):
        local = {i - o for i in want if o <= i < o + nf}
        for i, img in grab_frames(v, local, banner=True, offset=o):
            for ti, k, kps, d in want[i]:
                crops.append(arc_crop(img, kps)); meta.append((ti, k, d))
    return finish(view, m, crops, meta)


def do_ego4d(view, m, a):
    from labels.faces import detect, arc_crop, iou_mat
    conv, _ = conv_p(view); mp4 = f'{R}/ego4d/v2/clips/{conv}.mp4'
    f0, ln, off, boxes = m['f0'], m['len'], m['off'], m['boxes']
    want = {}                                                        # 25 fps frame k -> [(track, box)]
    for ti in range(len(m['tid'])):
        for j in pick(int(ln[ti]), a.maxf):
            want.setdefault(int(f0[ti] + j), []).append((ti, boxes[off[ti] + j]))
    cap = cv2.VideoCapture(mp4); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
    vk = {}                                                          # video frame -> [k]
    for k in want: vk.setdefault(int(round(k / FPS * fps)), []).append(k)
    crops, meta = [], []; nd = nb = 0
    for i, img in grab_frames(mp4, set(vk)):
        B, S, K = detect(img)
        for k in vk[i]:
            tb = np.stack([b for _, b in want[k]]); iou = iou_mat(tb, B) if len(B) else np.zeros((len(tb), 0))
            for a_, (ti, b) in enumerate(want[k]):
                j = int(iou[a_].argmax()) if iou.shape[1] else -1
                if j >= 0 and iou[a_, j] >= 0.3: crops.append(arc_crop(img, K[j])); meta.append((ti, k, True)); nd += 1
                else: crops.append(arc_crop(img, box_kps(b))); meta.append((ti, k, False)); nb += 1
    return finish(view, m, crops, meta)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--src', required=True, choices=list(CACHE)); a.add_argument('--shard', type=int, default=0); a.add_argument('--nshards', type=int, default=1)
    a.add_argument('--maxf', type=int, default=8); a.add_argument('--limit', type=int, default=0); a.add_argument('--redo', type=int, default=0)
    a = a.parse_args()
    views = sorted(glob.glob(f'{CACHE[a.src]}/*/P*/meta.npz'))[a.shard::a.nshards]
    if a.limit: views = views[:a.limit]
    fn = {'egocom': do_egocom, 'easycom9': do_easycom, 'ego4d': do_ego4d}[a.src]; t0 = time.time()
    for n, view in enumerate(views):
        out = os.path.join(os.path.dirname(view), 'arc.npz')
        if os.path.exists(out) and not a.redo: continue
        t1 = time.time(); m = np.load(view, allow_pickle=True)
        T, ok, det = fn(view, m, a)
        print(f'ARC {a.src} {os.path.dirname(view)} tracks {T} embedded {ok} with_landmarks {det} {time.time() - t1:.0f}s', flush=True)
    print(f'ARC_DONE {a.src} shard {a.shard}/{a.nshards} views {len(views)} {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
