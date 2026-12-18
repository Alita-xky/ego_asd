"""EasyCom ground truth for the sounding-person TRACKING task (12-04): per 0.2 s sample window, every non-wearer
participant who speaks (Speech_Transcriptions segments), with their azimuth / elevation in the wearer's head frame
(OptiTrack poses, 360 deg, +az = left) and whether their head box is in the frame. Ids = participant ids (one id per
person for the whole run, so an id survives leaving and re-entering the frame). The wearer is left out (own task head).
Off-screen speakers whose pose is missing even after +-0.5 s get an ignore marker ([pid, null, null, 0]): the evaluator
neither scores them nor counts unmatched off-screen predictions in those windows as false positives.
Also fits the head-box -> azimuth calibration on the TRAIN/VAL sessions (4-12), so the test sessions never touch it:
az = a * atan((x_px - cx) / f) + b, with the camera's azimuth range at x = 0 / 1920 (front/back rule in avsl.ident).
记什么: $R/ec/trackgt/easycom9_<split>_gt.json  {view: [[k, [[pid, az_deg, el_deg, visible], ...]], ...]}  (k = 25 fps frame)
        $R/ec/trackgt/box2az.json  {a, b, f, cx, fov_left, fov_right, resid_median, resid_p90, n}
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
        python -m avsl.ec_track_gt --split test [--idx $R/s1x/P1_s1/idx]
"""
import argparse, json, os
import numpy as np
from collections import defaultdict
from scipy.spatial.transform import Rotation
from . import joint_zhao as J
from .ident_gt import base_of
from .temporal import index_arrays

R = J.R; FPS, SFPS = 25, 20
SPLIT = {'test': (1, 2, 3), 'val': (4, 12), 'train': (5, 6, 7, 8, 9, 10, 11)}


def load_run(s, r):
    """annotations of run r of session s on the run's 20 fps clock: heads[pid][i] = (x1,y1,x2,y2) video px, spk[pid] = set
    of 20 fps frames with speech, pose[(pid, i)] = (pos, quat), wearer id, n20"""
    from .easycom_prep import session_runs, ann, plist, people
    wearer, _ = people(s); segs = session_runs(s)[r]
    t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]; n20 = fo[-1] + segs[-1][2]
    heads = defaultdict(dict); spk = defaultdict(set); pose = {}
    for (v, _, nf, bw), o in zip(segs, fo):
        for fr in ann('Head_Bounding_Boxes', s, v):
            i = o + int(fr['Frame_Number'])
            if not 0 <= i - o < nf: continue
            for q in plist(fr):
                if q['x2'] - q['x1'] >= 4: heads[int(q['Participant_ID'])][i] = (q['x1'] - bw, q['y1'], q['x2'] - bw, q['y2'])
        for u in ann('Speech_Transcriptions', s, v):
            spk[int(u['Participant_ID'])].update(range(o + int(u['Start_Frame']), o + int(u['End_Frame']) + 1))
        for fr in ann('Tracked_Poses', s, v):
            i = o + int(fr['Frame_Number']) - 1
            for q in plist(fr):
                if not q.get('isUpSideDown'):
                    pose[(int(q['Participant_ID']), i)] = (np.array([q['Position_X'], q['Position_Y'], q['Position_Z']]),
                                                           [q['Quaternion_X'], q['Quaternion_Y'], q['Quaternion_Z'], q['Quaternion_W']])
    return dict(wearer=wearer, heads=heads, spk=spk, pose=pose, n20=n20)


def angles(run, p, i, tol=10):
    """azimuth / elevation (deg) of participant p at 20 fps frame i in the wearer's head frame, or None. Mocap dropouts:
    the nearest frame within +-tol (0.5 s) that has both poses is used instead."""
    a, b = run['pose'].get((run['wearer'], i)), run['pose'].get((p, i))
    if a is None or b is None:
        for dd in range(1, tol + 1):
            for j in (i - dd, i + dd):
                a, b = run['pose'].get((run['wearer'], j)), run['pose'].get((p, j))
                if a is not None and b is not None: break
            if a is not None and b is not None: break
    if a is None or b is None: return None
    h = Rotation.from_quat(a[1]).inv().apply(b[0] - a[0])
    return float(np.degrees(np.arctan2(h[0], h[2]))), float(np.degrees(np.arctan2(h[1], np.hypot(h[0], h[2]))))


def fit_calib(sessions):
    rows = []
    from .easycom_prep import session_runs
    for s in sessions:
        for r in range(len(session_runs(s))):
            run = load_run(s, r)
            for p, hb in run['heads'].items():
                if p == run['wearer']: continue
                for i, (x1, y1, x2, y2) in hb.items():
                    if i % 4: continue
                    ae = angles(run, p, i)
                    if ae is not None: rows.append(((x1 + x2) / 2, ae[0]))
    x, az = np.array(rows).T; best = None
    for f in np.arange(600, 2600, 25):
        for cx in np.arange(800, 1120, 8):
            t = np.degrees(np.arctan((x - cx) / f)); A = np.stack([t, np.ones_like(t)], 1); c, *_ = np.linalg.lstsq(A, az, rcond=None)
            res = az - A @ c; m = float(np.median(np.abs(res)))
            if best is None or m < best[0]: best = (m, float(f), float(cx), c, res)
    m, f, cx, c, res = best
    az_of = lambda px: float(c[0] * np.degrees(np.arctan((px - cx) / f)) + c[1])
    return dict(a=float(c[0]), b=float(c[1]), f=f, cx=cx, fov_left=az_of(0.0), fov_right=az_of(1920.0), resid_median=round(m, 3),
                resid_p90=round(float(np.percentile(np.abs(res), 90)), 3), n=len(rows), sessions=list(sessions), width=1920)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--split', default='test'); a.add_argument('--idx', default=f'{R}/s1x/P1_s1/idx')
    a.add_argument('--out', default=f'{R}/ec/trackgt'); a.add_argument('--calib_sessions', default='4,5,6,7,8,9,10,11,12')
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    cal_f = f'{a.out}/box2az.json'
    if not os.path.exists(cal_f):
        cal = fit_calib([int(s) for s in a.calib_sessions.split(',')]); json.dump(cal, open(cal_f, 'w'), indent=1); print('CALIB', json.dumps(cal), flush=True)
    cal = json.load(open(cal_f))
    base = base_of('easycom9', a.split); vi, kk, _ = index_arrays('easycom9', a.split, a.idx)
    names = [os.path.basename(os.path.dirname(V.dir)) for V in base.views]
    gt = {}; cnt = defaultdict(int); runs = {}
    for v in np.unique(vi):
        name = names[int(v)]; s, r = int(name[4:6]), int(name.split('_R')[1]); run = runs.setdefault((s, r), load_run(s, r))
        rows = np.where(vi == v)[0]; rows = rows[np.argsort(kk[rows])]; L = []
        for i in rows:
            k = int(kk[i]); i20 = int(round(0.8 * k)); dets = []
            for p in run['spk']:
                if p == run['wearer'] or i20 not in run['spk'][p]: continue
                ae = angles(run, p, i20); vis = int(i20 in run['heads'].get(p, {}))
                if ae is None:                                   # mocap dropout: a visible head still gets its azimuth from the box
                    if not vis: cnt['no_pose_offscreen'] += 1; dets.append([int(p), None, None, 0]); continue   # ignore marker: no angle, not scored
                    x1, _, x2, _ = run['heads'][p][i20]; ae = (cal['a'] * np.degrees(np.arctan(((x1 + x2) / 2 - cal['cx']) / cal['f'])) + cal['b'], 0.0); cnt['no_pose_visible_from_box'] += 1
                dets.append([int(p), round(ae[0], 2), round(ae[1], 2), vis]); cnt['dets'] += 1; cnt['visible' if vis else 'offscreen'] += 1
            if len([d for d in dets if d[1] is not None]) >= 2: cnt['multi'] += 1
            if any(d[3] for d in dets) and any(not d[3] and d[1] is not None for d in dets): cnt['on_and_off'] += 1
            L.append([k, dets]); cnt['windows'] += 1
        gt[name] = L
    json.dump(gt, open(f'{a.out}/easycom9_{a.split}_gt.json', 'w'))
    print('TRACKGT', a.split, json.dumps(dict(cnt)), 'views', len(gt), flush=True)


if __name__ == '__main__':
    main()
