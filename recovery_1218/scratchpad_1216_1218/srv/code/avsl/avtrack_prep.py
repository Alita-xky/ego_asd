"""AVTrack (Ding et al., ICML 2026) as a zero-shot face-level ASD test set in the avsl cache format.

AVTrack labels, per clip, the pixel masks of the people who make sound, at 1 fps (frame_xxxxx.png; masks are empty
while a person is silent). The full-rate MP4s came later (Videos_high_fps.zip, 30 fps) with a table that gives the MP4
time of every labelled image (high_fps/frame_alignment.csv). Here, per clip:
  faces   SCRFD + IoU tracking (labels/faces.py) on the 25 fps clock (every 2nd frame + every labelled frame)
  samples the labelled frames only: 25 fps frame k = round(mp4 time * 25)
  label   a face at a labelled frame is speaking when its box centre lies on a sounding-person mask of that frame
          (instance id kept in meta 'inst'); faces elsewhere are unlabelled (-1)
  missed  sounding instances with no detected face at a labelled frame are counted per clip (anime etc.)
Audio = the MP4's own stereo track (film mix, not binaural).
记什么: $AVSL_CACHE/<clip>/P1/{audio16k.npy, frames.npy (one per sample), mouth.npy, meta.npz (+ samples, inst)},
        $EGO_ROOT/egocom_audio_only/<clip>.wav, $EGO_META/parts/<clip>.json; --meta writes video_info.csv (all test)
怎么用: EGO_DEV=npu:5 python -m avsl.avtrack_prep --shard 0 --nshards 6 ;  python -m avsl.avtrack_prep --meta
"""
import argparse, csv, glob, json, os, subprocess, time
import numpy as np, cv2, soundfile as sf
from PIL import Image
from scipy import signal

AVT = os.environ.get('AVTRACK', '/home/ma-user/modelarts/user-job-dir/ego_asd/avtrack')
CACHE = os.environ['AVSL_CACHE']; ROOT = os.environ['EGO_ROOT']; META = os.environ['EGO_META']
FPS, SR16, MS, P = 25, 16000, 96, 1


def clips():
    meta = json.load(open(f'{AVT}/high_fps/Annotations/avtrack_meta.json'))['videos']
    al = {}
    for r in csv.DictReader(open(f'{AVT}/high_fps/frame_alignment.csv')):
        al.setdefault(r['clip_id'], []).append((r['reference_filename'], float(r['mp4_timestamp_seconds']), r['merged_mask']))
    return [(v, sorted(al.get(v['clip_id'], []))) for v in sorted(meta, key=lambda v: v['clip_id'])]


def run_clip(v, lab):
    from labels.faces import detect, track, frames25
    from .prep import fill_kps, mouth_crop
    name = v['clip_id']; mp4 = f"{AVT}/{v['mp4_path']}"; t0 = time.time()
    od = os.path.join(CACHE, name, f'P{P}'); os.makedirs(od, exist_ok=True)
    cap = cv2.VideoCapture(mp4); fps = cap.get(cv2.CAP_PROP_FPS); nsrc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    n = int(nsrc / fps * FPS)
    samples = sorted({min(max(int(round(t * FPS)), 0), n - 1) for _, t, _ in lab})
    ks_of = {}                                                       # sample k -> (image name, mask path)
    for fn, t, mk in lab: ks_of[min(max(int(round(t * FPS)), 0), n - 1)] = (fn, mk)
    # audio: the MP4's own track (fallback: the released wav)
    wav = f'{ROOT}/egocom_audio_only/{name}.wav'; os.makedirs(os.path.dirname(wav), exist_ok=True)
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_f32le', wav])
    if r.returncode or not os.path.exists(wav):
        x, sr = sf.read(f'{AVT}/Audios/{name}.wav', dtype='float32', always_2d=True); sf.write(wav, x, sr, subtype='FLOAT')
    x, sr = sf.read(wav, dtype='float32', always_2d=True)
    if x.shape[1] == 1: x = np.repeat(x, 2, 1)
    g = np.gcd(sr, SR16); y = signal.resample_poly(x[:, :2], SR16 // g, sr // g, axis=0)
    np.save(od + '/audio16k.npy', np.clip(y * 32767, -32768, 32767).astype(np.int16))
    # pass 1: detection on every 2nd frame and on every labelled frame, then tracking
    sset = set(samples); dets = {}; H = W = 0
    for k, fr in frames25(mp4, n):
        H, W = fr.shape[:2]
        if k % 2 == 0 or k in sset: dets[k] = detect(fr)
    t_det = time.time() - t0
    tracks = track(dets, max_gap=10, min_len=6)
    T, off = [], 0
    for t in tracks:
        k = t['kps']
        kps = fill_kps(k) if not np.isnan(k[:, 0, 0]).all() else np.zeros_like(k)
        T.append(dict(f0=int(t['frames'][0]), len=len(t['frames']), off=off, boxes=t['boxes'], kps=kps, det=t['det'], score=t['score']))
        off += len(t['frames'])
    M = off
    boxes = np.zeros((max(M, 1), 4), np.float32); spk = np.full(max(M, 1), -1, np.int8); inst = np.full(max(M, 1), -1, np.int16)
    by_k = {}
    for ti, t in enumerate(T):
        boxes[t['off']:t['off'] + t['len']] = t['boxes']
        for j in range(t['len']): by_k.setdefault(t['f0'] + j, []).append(ti)
    # labels at the labelled frames from the merged masks (pixel value = instance id, 0 = nobody)
    missed = sounding = 0; offscreen = np.zeros(n, np.int8)
    for k in samples:
        fn, mk = ks_of[k]
        m = np.array(Image.open(f'{AVT}/{mk.replace("Annotations/", "")}'))
        if m.ndim == 3: m = m[..., 0]
        sy, sx = H / m.shape[0], W / m.shape[1]
        hit = set()
        for ti in by_k.get(k, []):
            t = T[ti]; r = t['off'] + k - t['f0']; b = boxes[r]
            cx, cy = int((b[0] + b[2]) / 2 / sx), int((b[1] + b[3]) / 2 / sy)
            idv = int(m[min(max(cy, 0), m.shape[0] - 1), min(max(cx, 0), m.shape[1] - 1)])
            spk[r] = int(idv > 0); inst[r] = idv; hit.add(idv)
        ids = {int(u) for u in np.unique(m) if u}
        sounding += len(ids); missed += len(ids - hit); offscreen[k] = int(bool(ids - hit))
    # pass 2: mouth crops on all track frames, one RGB frame per sample
    mouth = np.lib.format.open_memmap(od + '/mouth.npy', 'w+', np.uint8, (max(M, 1), MS, MS))
    frames = np.lib.format.open_memmap(od + '/frames.npy', 'w+', np.uint8, (max(len(samples), 1), 224, 224, 3))
    si = {k: i for i, k in enumerate(samples)}
    for k, fr in frames25(mp4, n):
        if k in si: frames[si[k]] = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        if k in by_k:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            for ti in by_k[k]:
                t = T[ti]; mouth[t['off'] + k - t['f0']] = mouth_crop(gray, t['kps'][k - t['f0']])
    mouth.flush(); frames.flush()
    z = np.zeros(n, np.int8)
    np.savez(od + '/meta.npz', n=n, step=1, W=W, H=H, tid=np.array([f'P{P}_T{i:03d}' for i in range(len(T))]),
             f0=np.array([t['f0'] for t in T], np.int64), len=np.array([t['len'] for t in T], np.int64),
             off=np.array([t['off'] for t in T], np.int64), identity=np.full(len(T), -1, np.int64), note=np.zeros(len(T), np.int64),
             boxes=boxes[:M], speaking=spk[:M], sound=spk[:M], inst=inst[:M], wearer=z, offscreen=offscreen, wsound=z,
             samples=np.array(samples, np.int64))
    os.makedirs(f'{META}/parts', exist_ok=True)
    nf = [len(by_k.get(k, [])) for k in samples]
    json.dump({'conv': name, 'category': v['mp4_path'].split('/')[1], 'duration': n / FPS, 'samples': len(samples),
               'faces_at_samples': int(sum(nf)), 'max_faces': int(max(nf) if nf else 0), 'sounding': sounding, 'missed': missed,
               'labelled_pos': int((spk[:M] == 1).sum()), 'labelled_neg': int((spk[:M] == 0).sum()), 'seconds': round(time.time() - t0)},
              open(f'{META}/parts/{name}.json', 'w'))
    print(f'{name}: n {n} samples {len(samples)} tracks {len(T)} faces@samples {sum(nf)} sounding {sounding} missed {missed} '
          f'det {t_det:.0f}s total {time.time() - t0:.0f}s', flush=True)


def write_meta():
    Pp = [json.load(open(f)) for f in sorted(glob.glob(f'{META}/parts/*.json'))]
    cols = ['video_id', 'conversation_id', 'video_speaker_id', 'duration_seconds', 'video_name', 'train', 'val', 'test']
    with open(f'{META}/video_info.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, q in enumerate(Pp):
            w.writerow({'video_id': i, 'conversation_id': q['conv'], 'video_speaker_id': P, 'duration_seconds': int(np.ceil(q['duration'])),
                        'video_name': q['conv'], 'train': 'False', 'val': 'False', 'test': 'True'})
    json.dump({q['conv']: {'duration': q['duration'], 'camera_speaker_ids': [P], 'segments': {}} for q in Pp}, open(f'{META}/timelines.json', 'w'))
    s = lambda k: sum(q[k] for q in Pp)
    print(f"clips {len(Pp)} samples {s('samples')} faces {s('faces_at_samples')} pos {s('labelled_pos')} neg {s('labelled_neg')} "
          f"sounding {s('sounding')} missed {s('missed')} ({s('missed') / max(s('sounding'), 1):.1%}) max faces {max(q['max_faces'] for q in Pp)}")


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--meta', action='store_true'); g.add_argument('--limit', type=int, default=0)
    a = g.parse_args()
    if a.meta: write_meta()
    else:
        C = [c for i, c in enumerate(clips()) if i % a.nshards == a.shard][:a.limit or None]
        for v, lab in C:
            if os.path.exists(f"{META}/parts/{v['clip_id']}.json"): continue
            run_clip(v, lab)
        print('SHARD_DONE', a.shard, len(C), flush=True)
