"""Generate video_yaw for EgoCom test views from cached frames.npy (224x224).
Uses same ORB approach as avsl/video_yaw.py but reads from avsl_cache instead of frames5/.
EgoCom calibration: f=640, cx=640, width=1280, a=1.0 (90° HFOV Gogloo glasses).
Scaled to 224px: fx=112, cx=112.
"""
import json, os, sys
import numpy as np, cv2

R = os.environ.get('R', '/home/ma-user/modelarts/user-job-dir/ego_asd')
CACHE = os.path.join(R, 'avsl_cache')
GT = os.path.join(R, 'ec/trackgt/egocom_test_gt.json')
CAL = json.load(open(os.path.join(R, 'ec/trackgt/egocom_box2az.json')))
OUT = os.path.join(R, 'ec/meta9/video_yaw_egocom.json')

# frames.npy is 224x224, original is 1280x720
W_IMG = 224
W_ORIG = 1280
FX = CAL['f'] * W_IMG / W_ORIG   # 640 * 224/1280 = 112
CX = CAL['cx'] * W_IMG / W_ORIG  # 112
A_DEG = CAL['a']  # 1.0


def make_orb():
    return cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def dyaw_orb(orb, bf, a, b):
    az = lambda x: A_DEG * np.degrees(np.arctan((x - CX) / FX))
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0.0
    m = bf.match(da, db)
    if len(m) < 10:
        return 0.0
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    d = az(pb[:, 0]) - az(pa[:, 0])
    med = np.median(d)
    inl = np.abs(d - med) < 2.0
    return float(-np.median(d[inl])) if inl.sum() >= 5 else float(-med)


def main():
    gt = json.load(open(GT))
    orb, bf = make_orb()
    out = {}

    for view in sorted(gt.keys()):
        conv, pstr = view.rsplit('/', 1)
        d = os.path.join(CACHE, conv, pstr)
        frames = np.load(os.path.join(d, 'frames.npy'), mmap_mode='r')
        meta = dict(np.load(os.path.join(d, 'meta.npz'), allow_pickle=True))
        n = int(meta['n']); step = int(meta['step'])
        n_cached = frames.shape[0]

        cum = 0.0
        view_yaw = {'0': 0.0}
        prev_gray = None

        for j in range(n_cached):
            img = frames[j]
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            if prev_gray is not None:
                dy = dyaw_orb(orb, bf, prev_gray, gray)
                cum += dy
            k = j * step
            view_yaw[str(k)] = round(cum, 4)
            prev_gray = gray

        out[view] = view_yaw
        print(f'{view}: {n_cached} frames, total_yaw={cum:.1f}deg', flush=True)

    json.dump(out, open(OUT, 'w'))
    print(f'VIDEO_YAW_EGOCOM_DONE {OUT} {len(out)} views', flush=True)


if __name__ == '__main__':
    main()
