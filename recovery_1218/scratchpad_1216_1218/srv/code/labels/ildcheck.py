"""Does each view's binaural audio come from the head that wears that camera?

记什么 (printed + <KEEP>/_qa/ildcheck.json): for one view, frames where exactly one visible person (not a reflection)
speaks and the wearer does not: correlation between the face's horizontal position in the image (-1 left .. +1 right)
and the left-right level difference of the audio around that frame (dB, 100-4000 Hz, 0.24 s). Audio recorded on the
camera wearer's own head gives a clear, consistent correlation; audio from another person's head gives ~0.
Computed with the view's own audio and with every other device's audio of the same conversation (devices share a clock).
怎么用: python -m labels.ildcheck <conv> ...   (reads the training cache)
"""
import json, os, sys
import numpy as np
from scipy import signal

CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')
SR, FPS, W = 16000, 25, 3840


def ild_series(a, ks):
    b, aa = signal.butter(4, [100, 4000], btype='band', fs=SR)
    out = []
    for k in ks:
        c = int(k / FPS * SR); x = a[max(c - W // 2, 0):c + W // 2].astype(np.float32)
        if len(x) < W // 2: out.append(np.nan); continue
        y = signal.lfilter(b, aa, x, axis=0)
        e = (y ** 2).mean(0) + 1e-6
        out.append(10 * np.log10(e[0] / e[1]))
    return np.array(out)


def view_frames(d, step=5):
    m = np.load(d + '/meta.npz'); n = int(m['n'])
    vis = {}
    for ti in range(len(m['tid'])):
        if m['note'][ti] != 0: continue
        f0, ln, off = m['f0'][ti], m['len'][ti], m['off'][ti]
        for j in range(0, ln):
            k = f0 + j
            if k % step: continue
            vis.setdefault(k, []).append((int(m['speaking'][off + j]), m['boxes'][off + j], int(m['W'])))
    ks, xs = [], []
    for k, fs in vis.items():
        sp = [f for f in fs if f[0] == 1]
        if len(sp) == 1 and k < n and m['wearer'][k] == 0:
            bx, Wd = sp[0][1], sp[0][2]
            ks.append(k); xs.append(((bx[0] + bx[2]) / 2) / Wd * 2 - 1)
    return np.array(ks), np.array(xs)


def main():
    res = {}
    for conv in sys.argv[1:]:
        views = sorted(v for v in os.listdir(os.path.join(CACHE, conv)) if v.startswith('P'))
        aud = {v: np.load(os.path.join(CACHE, conv, v, 'audio16k.npy'), mmap_mode='r') for v in views}
        for v in views:
            ks, xs = view_frames(os.path.join(CACHE, conv, v))
            row = {'frames': int(len(ks))}
            if len(ks) >= 50:
                for u in views:
                    il = ild_series(aud[u], ks); ok = ~np.isnan(il)
                    row['audio_' + u] = round(float(np.corrcoef(xs[ok], il[ok])[0, 1]), 3)
            res[f'{conv}/{v}'] = row
            print(conv, v, row, flush=True)
    d = os.path.join(KEEP, '_qa'); os.makedirs(d, exist_ok=True)
    old = json.load(open(os.path.join(d, 'ildcheck.json'))) if os.path.exists(os.path.join(d, 'ildcheck.json')) else {}
    old.update(res); json.dump(old, open(os.path.join(d, 'ildcheck.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
