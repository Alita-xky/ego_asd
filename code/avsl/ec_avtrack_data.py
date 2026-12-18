"""EasyCom test views in AVTrack's input layout, so the official AVTracker code runs on them unchanged (12-04).
Per view (run of consecutive minutes, name EC_S<ss>_R<r>): frames at 1 fps (20 fps frame t*20 via ffmpeg select, participant-photo
banner cropped, full 1920 x 1080 jpg) -> Images/<view>/frame_<t:05d>.jpg; audio = the binaural in-ear pair mixed to mono 16 kHz
-> Audios/<view>.wav; avtrack_meta.json with one dummy annotation per video (the loader skips videos without one; the
masks are never read at inference).
记什么: $R/avtracker/ec_data/{Images,Audios,avtrack_meta.json}
怎么用: . $R/zhao_env.sh; export AVSL_CACHE=$R/ec/avsl_cache EGO_ROOT=$R/ec/root EGO_META=$R/ec/meta9 EGO_OUT=$R/labels_out
        python -m avsl.ec_avtrack_data --sessions 1,2,3 --out $R/avtracker/ec_data
"""
import argparse, glob, json, os, subprocess
import numpy as np, cv2, soundfile as sf
from scipy import signal
from .easycom_prep import session_runs, SFPS

ROOT = os.environ.get('EGO_ROOT', '/home/ma-user/modelarts/user-job-dir/ego_asd/ec/root')


def main():
    a = argparse.ArgumentParser(); a.add_argument('--sessions', default='1,2,3'); a.add_argument('--out', required=True); a.add_argument('--fps', type=float, default=1.0)
    a = a.parse_args(); os.makedirs(f'{a.out}/Images', exist_ok=True); os.makedirs(f'{a.out}/Audios', exist_ok=True)
    videos, annots = [], []
    for s in [int(x) for x in a.sessions.split(',')]:
        for r, segs in enumerate(session_runs(s)):
            name = f'EC_S{s:02d}_R{r}'; od = f'{a.out}/Images/{name}'; os.makedirs(od, exist_ok=True)
            t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]; n20 = fo[-1] + segs[-1][2]
            assert a.fps == 1.0, 'ffmpeg select below assumes 1 fps = every 20th 20 fps frame'
            files = []; H = W = 0; tmp = f'{od}/tmp'; os.makedirs(tmp, exist_ok=True)
            for (v, _, nf, bw), o in zip(segs, fo):                # 1 fps frames = 20 fps indices 20 j; in this segment n = 20 j - o
                first = (-o) % SFPS
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', v, '-vf', f'select=not(mod(n-{first}\\,{SFPS})),crop=1920:ih:iw-1920:0',
                                '-fps_mode', 'passthrough', '-q:v', '2', f'{tmp}/f_%05d.jpg'], check=True)
                outs = sorted(glob.glob(f'{tmp}/f_*.jpg'))
                for i, fp in enumerate(outs):
                    j = (o + first + SFPS * i) // SFPS; fn = f'{name}/frame_{j:05d}.jpg'; os.replace(fp, f'{a.out}/Images/{fn}'); files.append(fn)
                if H == 0 and files: H, W = cv2.imread(f'{a.out}/Images/{files[0]}').shape[:2]
            os.rmdir(tmp); files.sort()
            x, sr = sf.read(f'{ROOT}/egocom_audio_only/{name}.wav', dtype='float32', always_2d=True); x = x.mean(1)
            g = np.gcd(sr, 16000); y = signal.resample_poly(x, 16000 // g, sr // g); sf.write(f'{a.out}/Audios/{name}.wav', y, 16000)
            vid = len(videos) + 1
            videos.append(dict(id=vid, width=W, height=H, length=len(files), file_names=files))
            annots.append(dict(video_id=vid, id=vid, category_id=1, width=W, height=H, length=len(files), mask_dir=''))
            print('VIEW', name, 'frames', len(files), 'audio_s', round(len(y) / 16000, 1), flush=True)
    json.dump(dict(info=dict(description='EasyCom test in AVTrack layout'), videos=videos, annotations=annots), open(f'{a.out}/avtrack_meta.json', 'w'))
    print('EC_AVTRACK_DATA_DONE', len(videos), flush=True)


if __name__ == '__main__':
    main()
