"""AVTracker output (official code, our EasyCom-in-AVTrack-layout run) -> tracks json for avsl.track_eval (12-04).
AVTracker writes, per view and per person id, one mask png per 1 fps frame in which that person sounds
($OUT/<view>/<person_id>/frame_XXXX.png, L mode, 255 = mask). A sounding person's direction = the head-box calibration
(avsl.ec_track_gt box2az.json) applied to the x centre of the TOP part of the mask (the head; the mask is the whole
body). AVTracker sees 1 fps, our windows are 0.2 s: each 1 fps prediction (frame j = second j) is held on the five
windows k in {25 j - 10, ..., 25 j + 10} (+-0.5 s). Ids = AVTracker's person ids (per view). Never off-screen.
记什么: <out>.json  {view: [[k, [[id, az_deg, 'face'], ...]], ...]}
怎么用: python -m avsl.avtracker_to_tracks --run $R/avtracker/out_ec --gt $R/ec/trackgt/easycom9_test_gt.json --cal $R/ec/trackgt/box2az.json --out $R/ident/tracks/AVTracker_easycom9_tracks
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image


def head_x(mask, top=0.25):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0: return None
    y0, y1 = ys.min(), ys.max(); cut = y0 + top * (y1 - y0)
    sel = ys <= cut
    return float(xs[sel].mean()) if sel.any() else float(xs.mean())


def main():
    a = argparse.ArgumentParser(); a.add_argument('--run', required=True); a.add_argument('--gt', required=True); a.add_argument('--cal', required=True); a.add_argument('--out', required=True)
    a.add_argument('--hold', type=int, default=2, help='windows on each side of 25 j that take the prediction of second j')
    a = a.parse_args(); cal = json.load(open(a.cal)); GT = json.load(open(a.gt)); out = {}; n_png = 0; n_views = 0
    az_of = lambda px: cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']
    for view, L in GT.items():
        ks = {k for k, _ in L}; pred = {k: [] for k in ks}; vd = os.path.join(a.run, view.replace("/", "__"))   # 12-06: EgoCom views conv/Pn stored as conv__Pn
        if not os.path.isdir(vd): out[view] = [[k, []] for k, _ in L]; print('MISSING', view, flush=True); continue
        n_views += 1
        for pd in sorted(glob.glob(os.path.join(vd, '*'))):
            pid = os.path.basename(pd)
            for f in sorted(glob.glob(os.path.join(pd, 'frame_*.png'))):
                j = int(os.path.basename(f)[6:-4]); m = np.array(Image.open(f).convert('L')) > 127; n_png += 1
                hx = head_x(m)
                if hx is None: continue
                az = az_of(hx * cal['width'] / m.shape[1])
                for k in range(25 * j - 5 * a.hold, 25 * j + 5 * a.hold + 1, 5):
                    if k in pred and all(d[0] != pid for d in pred[k]): pred[k].append([pid, round(float(az), 2), 'face'])
        out[view] = [[k, pred[k]] for k, _ in L]
    json.dump(out, open(a.out + '.json', 'w'))
    print('AVTRACKER_TRACKS', a.out + '.json', 'views', n_views, 'mask pngs', n_png, 'dets', sum(len(d) for L in out.values() for _, d in L), flush=True)


if __name__ == '__main__':
    main()
