"""EgoCom ground truth for Angle-HOTA (12-05), from the SAME labels as the ASD AP (ident npz talk/pid = flabel):
per window, every non-wearer person who speaks and has a head in the frame -> [pid, az from head box, 0, 1];
every non-wearer person who speaks without a head in the frame -> ignore marker [pid, null, null, 0] (no mocap, no angle).
Replaces the 12-04 egocom_test_gt.json, which disagreed with the labels in 22.7 % of windows (45679 dets vs 26877).
记什么: $R/ec/trackgt/egocom_<split>_gt_v2.json  {view: [[k, [[pid, az, el, visible], ...]], ...]}
怎么用: . $R/zhao_env.sh; python -m avsl.egocom_track_gt --split test
"""
import argparse, json
import numpy as np
from .temporal import index_arrays, K

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'


def main():
    a = argparse.ArgumentParser(); a.add_argument("--split", default="test"); a.add_argument("--s1", default=f"{R}/s1x/P7_s1")
    a.add_argument("--cal", default=f"{R}/ec/trackgt/egocom_box2az.json"); a.add_argument("--tag", default="v2")
    a = a.parse_args(); S = a.s1
    g = np.load(f'{S}/idx/egocom_{a.split}_ident.npz'); pid, wpid, talk = g['pid'], g['wpid'], g['talk']
    box = np.load(f'{S}/egocom_{a.split}_box.npy', mmap_mode='r')
    cal = json.load(open(a.cal))
    names = json.load(open(f'{R}/ec/trackgt/egocom_{a.split}_view_names.json'))
    vi, kk, _ = index_arrays('egocom', a.split, f'{S}/idx')
    gt = {}; n = dict(vis=0, ign=0, windows=0)
    for v in np.unique(vi):
        rows = np.where(vi == v)[0]; rows = rows[np.argsort(kk[rows])]; L = []
        for i in rows:
            T = {int(q) for q in talk[i] if q >= 0} - {int(wpid[i])}; dets = []
            for q in sorted(T):
                s = [s for s in range(K) if pid[i, s] == q]
                if s:
                    px = float(box[i, s[0], 0] + box[i, s[0], 2]) / 2 * cal['width']
                    az = cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']
                    dets.append([q, round(float(az), 2), 0.0, 1]); n['vis'] += 1
                else:
                    dets.append([q, None, None, 0]); n['ign'] += 1
            L.append([int(kk[i]), dets]); n['windows'] += 1
        gt[names[int(v)]] = L
    out = f"{R}/ec/trackgt/egocom_{a.split}_gt_{a.tag}.json"; json.dump(gt, open(out, 'w'))
    print('EGOCOM_GT_V2', out, n, flush=True)


if __name__ == '__main__':
    main()
