"""Training cache for the audio-visual speaker-localization framework (Zhao et al. 2023) on EgoCom.

记什么 (CACHE/<conv>/P<p>/, one folder per camera view, all on the view's own clock):
  audio16k.npy  int16 [T, 2]        the view's binaural wav at 16 kHz (wav == MP4 audio, lag 0, checked in labelling)
  frames.npy    uint8 [S,224,224,3] full RGB frame every STEP-th 25 fps frame (sample s <-> frame s*STEP); Zhao
                                    feeds the whole frame squeezed to 224x224 to a ViT
  mouth.npy     uint8 [M, 96, 96]   gray mouth crop of every face-frame, AV-HuBERT / DOLPHIN style: the 5 SCRFD points
                                    (eyes, nose, mouth corners) are warped onto DOLPHIN's 20words mean face (256 px) and
                                    a 96x96 patch around the mean mouth centre is cut (DOLPHIN then crops 88x88)
  meta.npz      per track: tid, f0 (first frame), len, off (row in mouth.npy), identity, note (0 person,
                1 reflection, 2 unknown); per face-frame: boxes [M,4] (px), speaking / sound (1, 0, -1);
                per frame: wearer, offscreen, wsound; n, step, W, H
  mouth_check.jpg  8 tracks x 8 frames of mouth crops, to eyeball the alignment
怎么用: python -m avsl.prep <conversation_id> [--step 5]     (needs labels_out + WORK faces npz of that conversation)
"""
import argparse, csv, json, os
import numpy as np, cv2, soundfile as sf
from scipy import signal
from labels.common import FPS, conv_info, workdir, outdir
from labels.faces import frames25

CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
SR = 16000
# DOLPHIN assets/20words_mean_face.npy (68 points, 256x256): eye centres (36-41, 42-47), nose tip 30, mouth corners 48, 54
MEAN5 = np.array([[102.07, 94.27], [156.36, 93.58], [128.27, 127.70], [107.17, 157.20], [152.19, 156.99]], np.float32)
MOUTH_C = (129.31, 157.82)       # mean of mouth points 48-67
MS = 96
NOTE = {'person': 0, 'reflection': 1, 'unknown': 2}


def fill_kps(kps):
    """NaN rows (interpolated track frames) -> linear interpolation, then a 5-frame moving average."""
    k = kps.reshape(len(kps), -1).astype(np.float64); idx = np.arange(len(k)); ok = ~np.isnan(k[:, 0])
    for j in range(k.shape[1]):
        k[:, j] = np.interp(idx, idx[ok], k[ok, j])
    pad = np.pad(k, ((2, 2), (0, 0)), mode='edge')
    k = np.stack([np.convolve(pad[:, j], np.ones(5) / 5, 'valid') for j in range(k.shape[1])], 1)
    return k.reshape(-1, 5, 2).astype(np.float32)


def mouth_crop(gray, kps):
    M, _ = cv2.estimateAffinePartial2D(kps, MEAN5, method=cv2.LMEDS)
    if M is None:
        return np.zeros((MS, MS), np.uint8)
    M[0, 2] += MS / 2 - MOUTH_C[0]; M[1, 2] += MS / 2 - MOUTH_C[1]
    return cv2.warpAffine(gray, M, (MS, MS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def run_view(conv, ci, p, step):
    od = os.path.join(CACHE, conv, f'P{p}'); os.makedirs(od, exist_ok=True)
    n = int(ci['duration'] * FPS)
    x, sr = sf.read(ci['videos'][p]['wav'], dtype='float32', always_2d=True)
    g = np.gcd(sr, SR); y = signal.resample_poly(x, SR // g, sr // g, axis=0)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, 1)
    np.save(od + '/audio16k.npy', np.clip(y[:, :2] * 32767, -32768, 32767).astype(np.int16))

    z = np.load(workdir(conv) + f'/faces_P{p}.npz', allow_pickle=True)
    ident = json.load(open(outdir(conv) + '/identity.json'))['tracks']
    lab = {}
    with open(outdir(conv) + f'/labels_P{p}.csv') as f:
        for r in csv.DictReader(f):
            lab[(r['track'], int(r['frame']))] = (int(r['speaking']), int(r['sound']))
    T, off = [], 0
    for i, t in enumerate(z['tracks']):
        keep = t['frames'] < n
        if not keep.any():
            continue
        tid = f'P{p}_T{i:03d}'; fr = t['frames'][keep]
        T.append(dict(tid=tid, f0=int(fr[0]), len=len(fr), off=off, boxes=t['boxes'][keep], kps=fill_kps(t['kps'][keep]),
                      identity=int(ident[tid]['identity']), note=NOTE[ident[tid]['note']]))
        off += len(fr)
    M = off
    mouth = np.lib.format.open_memmap(od + '/mouth.npy', 'w+', np.uint8, (max(M, 1), MS, MS))
    boxes = np.zeros((max(M, 1), 4), np.float32); spk = np.full(max(M, 1), -1, np.int8); snd = spk.copy()
    by_frame = {}
    for ti, t in enumerate(T):
        boxes[t['off']:t['off'] + t['len']] = t['boxes']
        for j in range(t['len']):
            k = t['f0'] + j
            spk[t['off'] + j], snd[t['off'] + j] = lab.get((t['tid'], k), (-1, -1))
            by_frame.setdefault(k, []).append(ti)
    S = (n + step - 1) // step
    frames = np.lib.format.open_memmap(od + '/frames.npy', 'w+', np.uint8, (S, 224, 224, 3))
    H = W = 0
    for k, img in frames25(ci['videos'][p]['mp4'], n):
        H, W = img.shape[:2]
        if k % step == 0:
            frames[k // step] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        if k in by_frame:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for ti in by_frame[k]:
                t = T[ti]; j = k - t['f0']
                mouth[t['off'] + j] = mouth_crop(gray, t['kps'][j])
    mouth.flush(); frames.flush()
    fr = list(csv.DictReader(open(outdir(conv) + f'/frames_P{p}.csv')))
    col = lambda c: np.array([int(r[c]) for r in fr], np.int8)[:n]
    np.savez(od + '/meta.npz', n=n, step=step, W=W, H=H, tid=np.array([t['tid'] for t in T]),
             f0=np.array([t['f0'] for t in T], np.int64), len=np.array([t['len'] for t in T], np.int64),
             off=np.array([t['off'] for t in T], np.int64), identity=np.array([t['identity'] for t in T], np.int64),
             note=np.array([t['note'] for t in T], np.int64), boxes=boxes[:M], speaking=spk[:M], sound=snd[:M],
             wearer=col('wearer_speaking'), offscreen=col('offscreen_speaking'), wsound=col('wearer_sound'))
    # eyeball sheet: 8 longest person tracks x 8 evenly spaced frames
    big = sorted([t for t in T if t['note'] == 0], key=lambda t: -t['len'])[:8]
    if big:
        rows = [np.hstack([mouth[t['off'] + j] for j in np.linspace(0, t['len'] - 1, 8).astype(int)]) for t in big]
        cv2.imwrite(od + '/mouth_check.jpg', np.vstack(rows))
    print(f'{conv} P{p}: frames {n} samples {S} tracks {len(T)} face-frames {M}', flush=True)


def run(conv, step=5):
    ci = conv_info(conv)
    for p in ci['cams']:
        if ci['videos'][p]['mp4']:
            run_view(conv, ci, p, step)
    open(os.path.join(CACHE, conv, 'DONE'), 'w').close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('conv'); ap.add_argument('--step', type=int, default=5)
    a = ap.parse_args(); run(a.conv, a.step)
