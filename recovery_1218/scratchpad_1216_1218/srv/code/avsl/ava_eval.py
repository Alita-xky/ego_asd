"""Official AVA-ActiveSpeaker mAP (val, 33 movies) for a trained run, with the official script (ActivityNet
get_ava_active_speaker_performance.py, the copy shipped with Light-ASD; same file TalkNet / LoCoNet use).

Every row of the val CSVs gets a score: the row's face-frame (ava_prep: entity track, 25 fps frame k) -> our per-face
score at that sample (<run>/per_sample_test.npz from avsl.analyze, slot order rebuilt exactly as in zhao_data and checked
against the labels). Rows whose face is not scored (more than K faces in the frame) get the lowest score and are counted.
'oracle' = the labels themselves as scores: must give 100 (checks this mapping + the CSV format).
记什么: $AVA/eval/<name>/{gt.csv, pred.csv, result.json (mAP, unscored rows)}
怎么用: python -m avsl.ava_eval --run $A/runs/G3_ava --name G3_ava ;  python -m avsl.ava_eval --oracle --name oracle
"""
import argparse, csv, glob, json, os, re, subprocess, sys
import numpy as np

AVA = os.environ.get('AVA', '/home/ma-user/modelarts/user-job-dir/ego_asd/ava')
CACHE = os.environ['AVSL_CACHE']
OFFICIAL = os.environ.get('AVA_EVAL_SCRIPT', '/home/ma-user/modelarts/user-job-dir/ego_asd/models/Light-ASD-main/utils/get_ava_active_speaker_performance.py')
HDR = ['video_id', 'frame_timestamp', 'entity_box_x1', 'entity_box_y1', 'entity_box_x2', 'entity_box_y2', 'label', 'entity_id']


def run_scores(run):
    """{movie: score per track row (nan = not scored)} from <run>/per_sample_test.npz"""
    from .zhao_data import EgoComZhao
    from .train_zhao import split
    z = np.load(f'{run}/per_sample_test.npz'); fs, fy, fi = z['face_score'], z['face_label'], z['face_sample']
    d = EgoComZhao(split('test'), train=False); out = {}; pos = bad = 0
    for i, (vi, k) in enumerate(d.index):
        Vw = d.views[vi]; m = Vw.m; c = os.path.basename(os.path.dirname(Vw.dir))
        sc = out.setdefault(c, np.full(len(m['speaking']), np.nan, np.float32))
        for ti in sorted(Vw.at.get(k, []), key=lambda t: (m['note'][t] == 2, t))[:d.K]:
            r = m['off'][ti] + k - m['f0'][ti]
            if m['speaking'][r] < 0: continue
            bad += int(fi[pos] != i or fy[pos] != m['speaking'][r]); sc[r] = fs[pos]; pos += 1
    assert pos == len(fs) and bad == 0, (run, pos, len(fs), bad)
    return out


def main():
    g = argparse.ArgumentParser(); g.add_argument('--run', default=''); g.add_argument('--name', required=True)
    g.add_argument('--oracle', action='store_true'); a = g.parse_args()
    od = f'{AVA}/eval/{a.name}'; os.makedirs(od, exist_ok=True)
    S = None if a.oracle else run_scores(a.run)
    files = sorted(glob.glob(f'{AVA}/annotations/ava_activespeaker_test_v1.0/*-activespeaker.csv'))
    n = unscored = 0
    with open(f'{od}/gt.csv', 'w', newline='') as fg, open(f'{od}/pred.csv', 'w', newline='') as fp:
        wg, wp = csv.writer(fg), csv.writer(fp); wg.writerow(HDR); wp.writerow(HDR + ['score'])
        for f in files:
            vid = os.path.basename(f)[:-len('-activespeaker.csv')]
            G = np.load(f'{CACHE}/{vid}/P1/gt_rows.npz'); rows = list(csv.reader(open(f)))
            assert len(rows) == len(G['row']), (vid, len(rows), len(G['row']))
            for j, r in enumerate(rows):
                if a.oracle: s = float(r[6] == 'SPEAKING_AUDIBLE')
                else:
                    tr = int(G['row'][j]); s = float(S[vid][tr]) if tr >= 0 and vid in S else np.nan
                    if not np.isfinite(s): s = -1e9; unscored += 1
                wg.writerow(r[:8]); wp.writerow(r[:6] + ['SPEAKING_AUDIBLE', r[7], f'{s:.6g}']); n += 1
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=os.environ.get('AVA_EVAL_PYLIB', '/home/ma-user/modelarts/user-job-dir/ego_asd/pylib/trackeval'))
    shim = ('import sys, runpy, numpy as np; np.float = float; '          # the official file predates numpy 1.24 (np.float); file unchanged
            f'sys.argv = [{OFFICIAL!r}, "-g", {od + "/gt.csv"!r}, "-p", {od + "/pred.csv"!r}]; runpy.run_path({OFFICIAL!r}, run_name="__main__")')
    out = subprocess.run([sys.executable, '-c', shim], capture_output=True, text=True, env=env)
    mt = re.search(r'average precision: ([\d.]+)%', out.stdout + out.stderr)
    res = {'name': a.name, 'run': a.run, 'rows': n, 'unscored_rows': unscored, 'mAP': float(mt.group(1)) if mt else None}
    if not mt: res['error'] = (out.stdout + out.stderr)[-2000:]
    json.dump(res, open(f'{od}/result.json', 'w'), indent=1); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
