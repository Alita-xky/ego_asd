"""EgoCom / Ego4D test views in AVTrack's input layout (12-06), same recipe as avsl.ec_avtrack_data: frames at 1 fps
(frame j = second j of the view's video, full resolution jpg) -> Images/<name>/frame_<j:05d>.jpg; audio = the view's
audio16k.npy of OUR cache (already aligned to the labels, EgoCom audio swaps applied), mixed to mono -> Audios/<name>.wav;
avtrack_meta.json with one dummy annotation per video. <name> = view with '/' -> '__' (EgoCom) or the clip id (Ego4D).
记什么: <out>/{Images,Audios,avtrack_meta.json,views.json}   views.json = [[view, name, duration_s], ...]
怎么用: . $R/zhao_env.sh; python -m avsl.avtrack_ego_data --src egocom --out $R/avtracker/egocom_data
"""
import argparse, csv, glob, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, soundfile as sf

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'


def views(src):
    if src == 'egocom':
        from labels.common import conv_info
        out = []
        for v in json.load(open(f'{R}/ec/trackgt/egocom_test_view_names.json')):
            conv, p = v.split('/'); out.append((v, v.replace('/', '__'), conv_info(conv)['videos'][int(p[1:])]['mp4'], f'{R}/avsl_cache/{v}/audio16k.npy'))
        return out
    ids = sorted(r['conversation_id'] for r in csv.DictReader(open(f'{R}/ego4d/meta/video_info.csv')) if r['test'] == 'True')
    return [(f'{c}/P1', c, f'{R}/ego4d/v2/clips/{c}.mp4', f'{R}/ego4d/avsl_cache/{c}/P1/audio16k.npy') for c in ids]


def prep(out, view, name, mp4, aud):
    od = f'{out}/Images/{name}'; os.makedirs(od, exist_ok=True)
    if not glob.glob(f'{od}/frame_*.jpg'):
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', mp4, '-vf', 'fps=1', '-start_number', '0', '-q:v', '2', f'{od}/frame_%05d.jpg'], check=True)
    files = sorted(f'{name}/{os.path.basename(f)}' for f in glob.glob(f'{od}/frame_*.jpg'))
    x = np.load(aud).astype(np.float32)
    if x.ndim == 2: x = x.mean(1)
    if np.abs(x).max() > 2: x = x / 32768.0
    sf.write(f'{out}/Audios/{name}.wav', x, 16000)
    H, W = cv2.imread(f'{out}/Images/{files[0]}').shape[:2]
    return view, name, files, W, H, round(len(x) / 16000, 1)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--src', required=True, choices=['egocom', 'ego4d']); a.add_argument('--out', required=True)
    a.add_argument('--jobs', type=int, default=6); a = a.parse_args()
    os.makedirs(f'{a.out}/Images', exist_ok=True); os.makedirs(f'{a.out}/Audios', exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex: res = list(ex.map(lambda t: prep(a.out, *t), views(a.src)))
    videos, annots, vl = [], [], []
    for i, (view, name, files, W, H, dur) in enumerate(res):
        videos.append(dict(id=i + 1, width=W, height=H, length=len(files), file_names=files))
        annots.append(dict(video_id=i + 1, id=i + 1, category_id=1, width=W, height=H, length=len(files), mask_dir=''))
        vl.append([view, name, dur]); print('VIEW', name, 'frames', len(files), 'audio_s', dur, f'{W}x{H}', flush=True)
    json.dump(dict(info=dict(description=f'{a.src} test in AVTrack layout'), videos=videos, annotations=annots), open(f'{a.out}/avtrack_meta.json', 'w'))
    json.dump(vl, open(f'{a.out}/views.json', 'w'))
    print('AVTRACK_EGO_DATA_DONE', a.src, len(videos), flush=True)


if __name__ == '__main__':
    main()
