"""EasyCom azimuth labels for the direction GRID (12-04): for every sample window (view, 25 fps frame k on the 0.2 s grid)
of every session, the azimuth (deg, 360, +left) of every NON-WEARER participant who speaks at that moment, from the
OptiTrack poses; silence windows are kept with an empty list (negatives). A window is 'complete' when the wearer's pose
and the pose of every speaking participant are known (otherwise the grid target would be wrong -> masked out).
Differences to avsl.easycom_prep.dir_rows (the old single-talker labels): all frames, all speakers, 360 deg, no folding.
记什么: $R/ec/meta9/az_labels.npz  view [M] str, k [M] int, pid [M] int, az [M] float (deg), el [M] float, visible [M] int8,
        complete [M] int8 (per (view, k) flag, repeated per row), plus silence rows with pid -1 (so every complete window has >= 1 row)
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
        python -m avsl.ec_az_labels [--sessions 1,2,...,12] [--out $R/ec/meta9/az_labels.npz]
"""
import argparse, os
import numpy as np
from .ec_track_gt import load_run, angles, FPS, SFPS
from .easycom_prep import session_runs

STEP = 5                                                     # 25 fps frames between samples (0.2 s) = 4 frames at 20 fps


def main():
    a = argparse.ArgumentParser(); a.add_argument('--sessions', default=','.join(str(s) for s in range(1, 13)))
    a.add_argument('--out', default=os.path.join(os.environ.get('EGO_META', '/home/ma-user/modelarts/user-job-dir/ego_asd/ec/meta9'), 'az_labels.npz'))
    a = a.parse_args(); rows = []; cnt = dict(windows=0, complete=0, speaker_rows=0, silence=0, incomplete=0)
    for s in [int(x) for x in a.sessions.split(',')]:
        for r in range(len(session_runs(s))):
            run = load_run(s, r); name = f'EC_S{s:02d}_R{r}'; n25 = int(run['n20'] / SFPS * FPS)
            for k in range(0, n25, STEP):
                i20 = int(round(0.8 * k)); cnt['windows'] += 1
                sp = [p for p in run['spk'] if p != run['wearer'] and i20 in run['spk'][p]]
                dets = []; complete = run['pose'].get((run['wearer'], i20)) is not None or any(run['pose'].get((run['wearer'], j)) is not None for j in range(i20 - 10, i20 + 11))
                for p in sp:
                    ae = angles(run, p, i20)
                    if ae is None: complete = False; continue
                    dets.append((p, ae[0], ae[1], int(i20 in run['heads'].get(p, {}))))
                if not complete: cnt['incomplete'] += 1; continue
                cnt['complete'] += 1
                if dets:
                    for p, az, el, vis in dets: rows.append((name, k, p, az, el, vis, 1)); cnt['speaker_rows'] += 1
                else: rows.append((name, k, -1, np.nan, np.nan, 0, 1)); cnt['silence'] += 1
            print(name, 'windows', n25 // STEP, flush=True)
    np.savez(a.out, view=np.array([r[0] for r in rows]), k=np.array([r[1] for r in rows], np.int32), pid=np.array([r[2] for r in rows], np.int32),
             az=np.array([r[3] for r in rows], np.float32), el=np.array([r[4] for r in rows], np.float32), visible=np.array([r[5] for r in rows], np.int8),
             complete=np.array([r[6] for r in rows], np.int8))
    print('AZ_LABELS', a.out, cnt, flush=True)


if __name__ == '__main__':
    main()
