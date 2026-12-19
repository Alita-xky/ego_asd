"""EasyCom test frames at 5 fps for avsl.video_yaw (REBUILD_COMMANDS 17c).

Copied from the first block of the 12-04 yaw_check.py (transcript extract 1192); that script was never put in code/.
记什么: $R/ec/frames5/EC_S<ss>_R<r>/<j:06d>.jpg, j = 20 fps frame index / 4, the right-most 1920 px of the frame, 480 px wide.
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
        python ec_frames5.py            (sessions 1-3; a run folder that already has jpgs is skipped)
"""
import glob, os, subprocess, sys
R = os.environ['R']
sys.path.insert(0, R + '/code')
from avsl.easycom_prep import session_runs, SFPS

F = f'{R}/ec/frames5'; W = 480
for s in (1, 2, 3):
    for r, segs in enumerate(session_runs(s)):
        name = f'EC_S{s:02d}_R{r}'; od = f'{F}/{name}'; os.makedirs(od, exist_ok=True)
        if not glob.glob(f'{od}/*.jpg'):
            t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]
            for (v, _, nf, bw), o in zip(segs, fo):           # 5 fps = every 4th 20 fps frame; file index = 20 fps frame / 4
                first = (-o) % 4
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', v, '-vf', f'select=not(mod(n-{first}\\,4)),crop=1920:ih:iw-1920:0,scale={W}:-2',
                                '-fps_mode', 'passthrough', '-q:v', '3', f'{od}/tmp_%06d.jpg'], check=True)
                for i, fp in enumerate(sorted(glob.glob(f'{od}/tmp_*.jpg'))):
                    os.replace(fp, f'{od}/{(o + first + 4 * i) // 4:06d}.jpg')
        print(name, len(glob.glob(f'{od}/*.jpg')), 'frames', flush=True)
print('FRAMES5_DONE', flush=True)
