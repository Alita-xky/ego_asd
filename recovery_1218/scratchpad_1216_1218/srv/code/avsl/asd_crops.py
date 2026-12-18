"""Face crops + MFCC in the TalkNet / Light-ASD input format, for every face-frame of the avsl cache (ASD baselines).

记什么 ($ASD_CACHE/<conv>/P<p>/):
  face112.npy  uint8 [M, 112, 112]  gray face crop of every face-frame, ROW-ALIGNED with avsl_cache mouth.npy / meta.npz
                                    (row = off[track] + frame - f0[track]); crop as in the TalkNet/Light-ASD demo and in
                                    labels/faces.py: square around the median-smoothed box centre, scale 1 + 2*0.4,
                                    gray 224 -> centre 112
  face112ava.npy  (--style ava) the same rows cropped the way the AVA-trained weights saw faces in training
                 (TalkNet / Light-ASD AVA loaders: the box itself, resized to 224 x 224, gray, centre 112)
  face112box.npy  (--style box) the box itself resized to 112 x 112 (LoCoNet's loader: AVA box crop -> 112)
  mfcc.npy     float32 [4n, 13]     13 MFCC at 100 Hz of the view's mono mix at 16 kHz (python_speech_features defaults,
                                    winlen 25 ms, step 10 ms), 4 rows per 25 fps frame
  DONE (DONE_ava / DONE_box for --style ava / box)
怎么用: python -m avsl.asd_crops --procs 48 [--splits test,val,train] [--style demo|ava|box]
"""
import argparse, os, csv, time
from multiprocessing import Pool
import numpy as np, cv2
from scipy import signal
from labels.common import FPS, SR, conv_info
from labels.faces import frames25, asd_crop
from labels.audio import load16k

CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
ASD_CACHE = os.environ.get('ASD_CACHE', os.path.join(os.path.dirname(CACHE.rstrip('/')), 'asd_cache'))
META = os.environ.get('EGO_META', '/scratch/ego_label/meta')


def split(name):
    rows = list(csv.DictReader(open(os.path.join(META, 'video_info.csv'))))
    return sorted({r['conversation_id'] for r in rows if r[name] == 'True'})


def smooth_xys(boxes):
    """per-frame (cx, cy, half size), median-filtered like labels/faces.py run_view."""
    s = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2
    cx = (boxes[:, 0] + boxes[:, 2]) / 2; cy = (boxes[:, 1] + boxes[:, 3]) / 2
    ks = min(13, len(s) // 2 * 2 - 1) if len(s) > 2 else 1
    return np.stack([signal.medfilt(cx, ks), signal.medfilt(cy, ks), signal.medfilt(s, ks)], 1)


def ava_crop(fr, box, centre=True):
    H, W = fr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.full((112, 112), 110, np.uint8)
    if not centre:
        return cv2.resize(cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (112, 112))
    g = cv2.resize(cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (224, 224))
    return g[56:168, 56:168]


STYLE = 'demo'


def frames_easycom(conv, n):
    """EasyCom run (12-01): 25 fps frame k <-> 20 fps frame round(0.8 k) of the session's video segments, photo banner
    dropped, exactly as avsl.easycom_prep read them (meta boxes are in these 1920-wide pixels)"""
    from .arc_feats import session_runs, SFPS
    s, r = int(conv[4:6]), int(conv.split('_R')[1]); segs = session_runs(s)[r]; t0 = segs[0][1]
    fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]; by_i = {}
    for k in range(n): by_i.setdefault(int(round(0.8 * k)), []).append(k)
    for (v, _, nf, _), o in zip(segs, fo):
        cap = cv2.VideoCapture(v); j = 0
        while j < nf:
            ok, img = cap.read()
            if not ok: break
            for k in by_i.get(o + j, []): yield k, img[:, img.shape[1] - 1920:]
            j += 1
        cap.release()


def run_view(job):
    import python_speech_features as psf
    conv, p = job
    src = os.path.join(CACHE, conv, f'P{p}'); od = os.path.join(ASD_CACHE, conv, f'P{p}')
    done, fname = {'demo': ('DONE', 'face112.npy'), 'ava': ('DONE_ava', 'face112ava.npy'), 'box': ('DONE_box', 'face112box.npy')}[STYLE]
    if os.path.exists(od + '/' + done):
        return conv, p, 'skip', 0
    os.makedirs(od, exist_ok=True); t0 = time.time()
    m = np.load(src + '/meta.npz'); n = int(m['n'])
    M = int(m['off'][-1] + m['len'][-1]) if len(m['off']) else 0
    face = np.lib.format.open_memmap(od + '/' + fname, 'w+', np.uint8, (max(M, 1), 112, 112))
    need = {}
    for ti in range(len(m['tid'])):
        o, f0, ln = int(m['off'][ti]), int(m['f0'][ti]), int(m['len'][ti])
        bx = m['boxes'][o:o + ln].astype(np.float64)
        xys = smooth_xys(bx) if STYLE == 'demo' else bx
        for j in range(ln):
            need.setdefault(f0 + j, []).append((o + j, xys[j]))
    ci = conv_info(conv)
    mp4 = ci['videos'][p]['mp4']
    for k, fr in (frames25(mp4, n) if mp4 else frames_easycom(conv, n)):       # EasyCom: no EgoCom-style mp4
        for row, xys in need.get(k, []):
            face[row] = asd_crop(fr, xys) if STYLE == 'demo' else ava_crop(fr, xys, centre=STYLE == 'ava')
    face.flush()
    if not os.path.exists(od + '/mfcc.npy'):
        audio = load16k(ci['videos'][p]['wav'])            # conv_info applies META/audio_swap.json
        mf = psf.mfcc(audio, SR, numcep=13, winlen=0.025, winstep=0.010).astype(np.float32)
        np.save(od + '/mfcc.npy', mf)
    open(od + '/' + done, 'w').close()
    return conv, p, 'ok', time.time() - t0


def main():
    a = argparse.ArgumentParser(); a.add_argument('--procs', type=int, default=48)
    a.add_argument('--splits', default='test,val,train'); a.add_argument('--style', default='demo', choices=['demo', 'ava', 'box'])
    a = a.parse_args(); global STYLE; STYLE = a.style
    jobs = []
    for sp in a.splits.split(','):
        for c in split(sp):
            for p in conv_info(c)['cams']:
                if os.path.exists(os.path.join(CACHE, c, f'P{p}', 'meta.npz')):
                    jobs.append((c, p))
    print('views', len(jobs), flush=True)
    with Pool(a.procs) as pool:
        for i, (c, p, st, dt) in enumerate(pool.imap_unordered(run_view, jobs)):
            print(f'{i + 1}/{len(jobs)} {c} P{p} {st} {dt:.0f}s', flush=True)
    print('ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
