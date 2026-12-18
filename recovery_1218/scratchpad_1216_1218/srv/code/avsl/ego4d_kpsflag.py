"""Which Ego4D av_val head tracks ever got face keypoints (= a real mouth crop for DOLPHIN in avsl.ego4d_prep)?
ego4d_prep did not store this per track (only the per-clip count 'kps_fallback_tracks'), so the detection is redone here
with the same detector and matching rule (SCRFD, IoU >= 0.3 with the labelled box) on every 4th labelled frame
(prep: every 2nd; a track matched only on the frames in between is a small undercount).
记什么: $E4D/kpsflag/<clip>.json  {'<pid>:<track_id>': [frames checked, frames matched]}
怎么用: python -m avsl.ego4d_kpsflag --shard 0 --nshards 8     (env as $E/env.sh; test clips only)
"""
import argparse, json, os, time
import numpy as np, cv2
from .ego4d_prep import E4D, FPS, DUR, clips, read_rows, build_tracks


def main():
    g = argparse.ArgumentParser(); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--every', type=int, default=4); a = g.parse_args()
    from labels.faces import detect, frames25, iou_mat
    od = f'{E4D}/kpsflag'; os.makedirs(od, exist_ok=True)
    C = [c for c in clips() if c[1] == 'test'][a.shard::a.nshards]
    for cid, _, c in C:
        if os.path.exists(f'{od}/{cid}.json'): continue
        t0 = time.time(); mp4 = f'{E4D}/v2/clips/{cid}.mp4'
        cap = cv2.VideoCapture(mp4); W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        n = int(DUR * FPS); rows, _, _ = read_rows(c); T, _ = build_tracks(rows, n, W, H)
        by_k = {}
        for ti, t in enumerate(T):
            for j in np.where(t['labelled'])[0]: by_k.setdefault(t['f0'] + int(j), []).append(ti)
        det_k = {k for k in by_k if k % a.every == 0}; kmax = max(det_k) if det_k else -1
        nchk = np.zeros(len(T), int); nmat = np.zeros(len(T), int)
        for k, fr in frames25(mp4, n):
            if k > kmax: break
            if k not in det_k: continue
            tis = by_k[k]; nchk[tis] += 1
            B, S, K = detect(fr)
            if not len(B): continue
            gb = np.stack([T[ti]['boxes'][k - T[ti]['f0']] for ti in tis]); iou = iou_mat(gb, B)
            for i in np.argsort(-iou.max(1)):
                b = int(iou[i].argmax())
                if iou[i, b] < 0.3: continue
                nmat[tis[i]] += 1; iou[:, b] = 0
        res = {}                                                  # per entity (a track split at gaps = several segments): summed
        for i, t in enumerate(T):
            r = res.setdefault(t['ent'], [0, 0]); r[0] += int(nchk[i]); r[1] += int(nmat[i])
        json.dump(res, open(f'{od}/{cid}.json.tmp', 'w')); os.replace(f'{od}/{cid}.json.tmp', f'{od}/{cid}.json')
        print(cid, 'segments', len(T), 'entities', len(res), 'matched', sum(v[1] > 0 for v in res.values()),
              'unmatched', sum(v[1] == 0 for v in res.values()), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
