"""Ego4D ASD mAP on the benchmark's val (50 clips = our 'test') for one analyzed run, with the official AVA script
(get_ava_active_speaker_performance.py, same file and numpy shim as avsl.ava_eval).

Every labelled head box of av_val (30 fps, official labels, see avsl.ego4d_prep) is one row; its score = our per-face
score of that box's track at the 25 fps frame it was put on (<run>/per_sample_test.npz from avsl.analyze, slot order
rebuilt and checked by ava_eval.run_scores). Rows without a score (none expected: at most 6 faces per frame, K = 8)
get the lowest score and are counted. 'oracle' = labels as scores: must give 100 (checks rows + CSV format).
Also: plain AP over the same rows (train_zhao.ap) as a cross-check.
记什么: $E4D/eval/<name>/{gt.csv, pred.csv, result.json}
怎么用: python -m avsl.ego4d_eval --run <dir with per_sample_test.npz> --name <name> ;  python -m avsl.ego4d_eval --oracle --name oracle
        python -m avsl.ego4d_eval --asd lightasd_ava --name lightasd_ava   (AVA-trained TalkNet / Light-ASD, asd_crops + asd_infer)
"""
import argparse, csv, json, os, re, subprocess, sys
import numpy as np
from .ava_eval import run_scores, OFFICIAL, HDR

E4D = os.environ.get('E4D', '/home/ma-user/modelarts/user-job-dir/ego_asd/ego4d')
CACHE = os.environ['AVSL_CACHE']


def main():
    g = argparse.ArgumentParser(); g.add_argument('--run', default=''); g.add_argument('--name', required=True)
    g.add_argument('--oracle', action='store_true')
    g.add_argument('--asd', default='', help='off-the-shelf baseline: score_<asd>.npy per track row from avsl.asd_infer ($ASD_CACHE)')
    a = g.parse_args()
    from .train_zhao import split, ap
    od = f'{E4D}/eval/{a.name}'; os.makedirs(od, exist_ok=True)
    if a.asd:
        from .asd_crops import ASD_CACHE
        S = {c: np.load(f'{ASD_CACHE}/{c}/P1/score_{a.asd}.npy') for c in split('test') if os.path.exists(f'{ASD_CACHE}/{c}/P1/score_{a.asd}.npy')}
    else:
        S = None if a.oracle else run_scores(a.run)
    n = unscored = 0; ys, ss = [], []
    with open(f'{od}/gt.csv', 'w', newline='') as fg, open(f'{od}/pred.csv', 'w', newline='') as fp:
        wg, wp = csv.writer(fg), csv.writer(fp); wg.writerow(HDR); wp.writerow(HDR + ['score'])
        for cid in split('test'):
            G = np.load(f'{CACHE}/{cid}/P1/gt_rows.npz')
            for fr, b, y, e, tr in zip(G['frame'], G['box'], G['label'], G['ent'], G['row']):
                if a.oracle: s = float(y)
                else:
                    s = float(S[cid][tr]) if tr >= 0 and cid in S else np.nan
                    if not np.isfinite(s): s = -1e9; unscored += 1
                ts = f'{fr / 30.0:.4f}'; bx = [f'{v:.4f}' for v in b]; ent = f'{cid}:{e}'
                wg.writerow([cid, ts, *bx, 'SPEAKING_AUDIBLE' if y == 1 else 'NOT_SPEAKING', ent])
                wp.writerow([cid, ts, *bx, 'SPEAKING_AUDIBLE', ent, f'{s:.6g}']); n += 1; ys.append(int(y)); ss.append(s)
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=os.environ.get('AVA_EVAL_PYLIB', '/home/ma-user/modelarts/user-job-dir/ego_asd/pylib/trackeval'))
    shim = ('import sys, runpy, numpy as np; np.float = float; '
            f'sys.argv = [{OFFICIAL!r}, "-g", {od + "/gt.csv"!r}, "-p", {od + "/pred.csv"!r}]; runpy.run_path({OFFICIAL!r}, run_name="__main__")')
    out = subprocess.run([sys.executable, '-c', shim], capture_output=True, text=True, env=env)
    mt = re.search(r'average precision: ([\d.]+)%', out.stdout + out.stderr)
    res = {'name': a.name, 'run': a.run, 'rows': n, 'positives': int(sum(ys)), 'unscored_rows': unscored,
           'mAP': float(mt.group(1)) if mt else None, 'plain_AP': round(100 * ap(ss, ys), 2)}
    if not mt: res['error'] = (out.stdout + out.stderr)[-2000:]
    json.dump(res, open(f'{od}/result.json', 'w'), indent=1); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
