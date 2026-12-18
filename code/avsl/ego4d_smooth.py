"""Does longer temporal context help on Ego4D? Cheapest probe: moving average of our per-window scores along each head
track (window w frames at 25 fps; w = 1 is the plain result), then the official mAP as in avsl.ego4d_eval.
The model itself sees 1.25 s per sample; the published Ego4D methods see 4 s to whole tracks.
记什么: $E4D/eval_smooth/<name>_w<w>/{gt.csv, pred.csv, result.json}; table printed + $E4D/eval_smooth/table.json
怎么用: python -m avsl.ego4d_smooth --run $E4D/runs/J4E9_W3_s2 --name J4E9_W3_s2 --windows 1,5,13,25,51,101
"""
import argparse, csv, json, os
import numpy as np
from scipy.ndimage import uniform_filter1d
from .ava_eval import run_scores, HDR
from .ego4d_subset_eval import official, E4D

CACHE = os.environ['AVSL_CACHE']


def main():
    g = argparse.ArgumentParser(); g.add_argument('--run', required=True); g.add_argument('--name', required=True)
    g.add_argument('--windows', default='1,5,13,25,51,101'); a = g.parse_args()
    from .train_zhao import split
    S = run_scores(a.run); table = {}
    for w in [int(x) for x in a.windows.split(',')]:
        od = f'{E4D}/eval_smooth/{a.name}_w{w}'; os.makedirs(od, exist_ok=True); n = pos = 0
        with open(f'{od}/gt.csv', 'w', newline='') as fg, open(f'{od}/pred.csv', 'w', newline='') as fp:
            wg, wp = csv.writer(fg), csv.writer(fp); wg.writerow(HDR); wp.writerow(HDR + ['score'])
            for cid in split('test'):
                m = np.load(f'{CACHE}/{cid}/P1/meta.npz'); s = np.array(S[cid], np.float64); sm = s.copy()
                if w > 1:
                    for off, ln in zip(m['off'], m['len']):
                        seg = s[off:off + ln]; ok = np.isfinite(seg)
                        if ok.sum() == 0: continue
                        seg = np.where(ok, seg, np.interp(np.arange(ln), np.flatnonzero(ok), seg[ok]))
                        sm[off:off + ln] = uniform_filter1d(seg, min(w, ln), mode='nearest')
                G = np.load(f'{CACHE}/{cid}/P1/gt_rows.npz')
                for fr, b, y, e, tr in zip(G['frame'], G['box'], G['label'], G['ent'], G['row']):
                    v = float(sm[tr]) if tr >= 0 else np.nan
                    if not np.isfinite(v): v = -1e9
                    ts = f'{fr / 30.0:.4f}'; bx = [f'{q:.4f}' for q in b]; ent = f'{cid}:{e}'
                    wg.writerow([cid, ts, *bx, 'SPEAKING_AUDIBLE' if y == 1 else 'NOT_SPEAKING', ent])
                    wp.writerow([cid, ts, *bx, 'SPEAKING_AUDIBLE', ent, f'{v:.6g}']); n += 1; pos += int(y)
        res = {'name': a.name, 'window_frames': w, 'window_s': round(w / 25, 2), 'rows': n, 'positives': pos, 'mAP': official(f'{od}/gt.csv', f'{od}/pred.csv')}
        json.dump(res, open(f'{od}/result.json', 'w'), indent=1); table[f'w{w}'] = res
        print(f"{a.name} w={w:3d} ({w / 25:.2f} s) mAP {res['mAP']}", flush=True)
    json.dump(table, open(f'{E4D}/eval_smooth/table_{a.name}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
