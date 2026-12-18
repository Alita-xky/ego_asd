"""Precompute wearer head yaw from video (ORB pure-rotation model) for the spatial tracker (12-04).
Per test view: cumulative yaw change at every sample window k, estimated from consecutive 5 fps frames
via ORB feature matching and the camera calibration. No external sensors needed.
记什么: $R/ec/meta9/video_yaw.json  {view: {"k": cum_yaw_deg, ...}}
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
        python -m avsl.video_yaw --sessions 1,2,3 --out $R/ec/meta9/video_yaw.json
"""
import argparse, glob, json, os
import numpy as np, cv2
from .easycom_prep import session_runs

W = 480


def make_orb_matcher():
    return cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def dyaw_orb(orb, bf, cal, a, b):
    fx = cal['f'] * W / 1920; cx = cal['cx'] * W / 1920; a_deg = cal['a']
    az = lambda x: a_deg * np.degrees(np.arctan((x - cx) / fx))
    ka, da = orb.detectAndCompute(a, None); kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 15 or len(kb) < 15: return 0.0
    m = bf.match(da, db)
    if len(m) < 15: return 0.0
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    d = az(pb[:, 0]) - az(pa[:, 0]); med = np.median(d); inl = np.abs(d - med) < 2.0
    return float(-np.median(d[inl])) if inl.sum() >= 8 else float(-med)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--sessions', default='1,2,3')
    a.add_argument('--frames', default=os.path.join(os.environ.get('R', '/home/ma-user/modelarts/user-job-dir/ego_asd'), 'ec/frames5'))
    a.add_argument('--cal', default=os.path.join(os.environ.get('R', '/home/ma-user/modelarts/user-job-dir/ego_asd'), 'ec/trackgt/box2az.json'))
    a.add_argument('--out', required=True)
    a = a.parse_args()
    cal = json.load(open(a.cal)); orb, bf = make_orb_matcher()
    out = {}
    for s in [int(x) for x in a.sessions.split(',')]:
        for r in range(len(session_runs(s))):
            name = f'EC_S{s:02d}_R{r}'; od = os.path.join(a.frames, name)
            files = sorted(glob.glob(os.path.join(od, '*.jpg')))
            idx = {int(os.path.basename(f)[:6]): f for f in files}
            js = sorted(idx.keys()); cum = {js[0]: 0.0}; prev_img = None; total = 0.0
            for j in js:
                img = cv2.imread(idx[j], cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                if W != 1920:
                    h, w = img.shape[:2]; img = cv2.resize(img, (W, int(h * W / w)))
                if prev_img is not None:
                    dy = dyaw_orb(orb, bf, cal, prev_img, img)
                    total += dy
                cum[j] = total; prev_img = img
            view_yaw = {}
            for k in range(0, max(js) * 5 + 5, 5):
                j5 = round(k / 5)
                if j5 in cum:
                    view_yaw[str(k)] = round(cum[j5], 4)
                else:
                    below = [jj for jj in cum if jj <= j5]
                    if below: view_yaw[str(k)] = round(cum[max(below)], 4)
            out[name] = view_yaw
            print(name, len(files), 'frames', len(view_yaw), 'windows', f'total_yaw={total:.1f}deg', flush=True)
    json.dump(out, open(a.out, 'w'))
    print('VIDEO_YAW_DONE', a.out, len(out), 'views', flush=True)


if __name__ == '__main__':
    main()
