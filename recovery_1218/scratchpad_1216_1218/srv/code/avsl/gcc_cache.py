"""Precomputed GCC-PHAT inputs per view (EasyCom, 15 pairs of the 6 glasses mics, AVSL_ARRAY).

Why: computing 15 pairs on the fly costs ~200 ms per sample on the server CPU (numpy/torch complex ops are slow on this
aarch64 box), 8x the binaural input, which would make loading the bottleneck. The samples carry no augmentation, so the
input of every (view, frame) is fixed: computed once here with zhao_data's own audio() (bit-identical), then read back.
记什么: <out>/<view>_gcc.npy [n, NPAIR, 188, 48] float32, <out>/<view>_k.npy [n] (25 fps frames, sorted)
        Run once per cache; a later run overwrites a view's files (dense test cache after the 5 Hz cache: superset of frames)
怎么用: AVSL_ARRAY=<6-mic wav dir> AVSL_CACHE=.. EGO_META=.. python -m avsl.gcc_cache --out <dir> --procs 120
        training / analysis with AVSL_GCC=<dir> (and AVSL_ARRAY) then read the rows instead of computing them
"""
import argparse, csv, os, time
import numpy as np
from multiprocessing import Pool
from . import zhao_data as Z


def work(t):
    c, wav, sr, ln, ks, lo, hi, out = t
    V = type('V', (), {})(); V.wav, V.sr, V.len = wav, sr, ln
    a = np.load(f'{out}/{c}_gcc.npy', mmap_mode='r+')
    for j in range(lo, hi):
        a[j] = Z.EgoComZhao.audio(None, V, ks[j])
    a.flush(); return hi - lo


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--procs', type=int, default=120)
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True); assert Z.ARRAY and not Z.GCC, 'set AVSL_ARRAY, unset AVSL_GCC'
    convs = sorted({r['conversation_id'] for r in csv.DictReader(open(os.environ['EGO_META'] + '/video_info.csv'))})
    d = Z.EgoComZhao(convs, train=False); by = {}
    for vi, k in d.index: by.setdefault(vi, set()).add(int(k))
    T, shape = [], Z.EgoComZhao.audio(None, d.views[0], 1000).shape
    for vi, ks in by.items():
        V = d.views[vi]; c = os.path.basename(os.path.dirname(os.path.dirname(V.frames.filename))); ks = sorted(ks)
        np.save(f'{a.out}/{c}_k.npy', np.array(ks, np.int64))
        np.lib.format.open_memmap(f'{a.out}/{c}_gcc.npy', 'w+', np.float32, (len(ks),) + shape).flush()
        T += [(c, V.wav, V.sr, V.len, ks, lo, min(lo + 400, len(ks)), a.out) for lo in range(0, len(ks), 400)]
    print('views', len(by), 'samples', len(d), 'shape', shape, 'tasks', len(T), flush=True)
    t0, n = time.time(), 0
    with Pool(a.procs) as p:
        for i, m in enumerate(p.imap_unordered(work, T)):
            n += m
            if i % 50 == 0: print(f'{n}/{len(d)} {time.time() - t0:.0f}s', flush=True)
    print('GCC_DONE', n, round(time.time() - t0), flush=True)
