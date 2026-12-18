"""EasyCom dense test set: every annotated 20 fps frame of the test sessions (the ASL papers score every frame; the
regular cache scores every 4th). 25 fps frame k = round(1.25 i) for 20 fps frame i (one-to-one); boxes / labels are the
cache's 25 fps values at k (box interpolated between the two nearest 20 fps boxes, label at time k / 25, i.e. within
12.5 ms of frame i). Only meta.npz changes (samples + frame_rows); the big arrays are symlinked.
记什么: <dense>/<view>/P<p>/ (symlinks + meta.npz), <dense_meta>/{video_info.csv (test views), timelines.json, dircheck.npz}
怎么用: AVSL_CACHE=$E/avsl_cache EGO_META=$E/meta python -m avsl.easycom_dense --out $E/avsl_cache_dense --meta_out $E/meta_dense
"""
import argparse, csv, json, os, shutil
import numpy as np

g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--meta_out', required=True); a = g.parse_args()
CACHE, META = os.environ['AVSL_CACHE'], os.environ['EGO_META']
os.makedirs(a.meta_out, exist_ok=True)
rows = [r for r in csv.DictReader(open(f'{META}/video_info.csv')) if r['test'] == 'True']
with open(f'{a.meta_out}/video_info.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for x in ('timelines.json', 'dircheck.npz'): shutil.copy(f'{META}/{x}', f'{a.meta_out}/{x}')
tot = 0
for r in rows:
    v, p = r['conversation_id'], r['video_speaker_id']; src, dst = f'{CACHE}/{v}/P{p}', f'{a.out}/{v}/P{p}'
    os.makedirs(dst, exist_ok=True)
    for x in ('audio16k.npy', 'mouth.npy', 'frames.npy'):
        if not os.path.exists(f'{dst}/{x}'): os.symlink(f'{src}/{x}', f'{dst}/{x}')
    m = dict(np.load(f'{src}/meta.npz')); n, step = int(m['n']), int(m['step'])
    n20 = int(round(json.load(open(f'{META}/parts/{v}.json'))['duration'] * 20))
    ks = sorted({int(round(1.25 * i)) for i in range(n20)} & set(range(n)))
    S = np.load(f'{src}/frames.npy', mmap_mode='r').shape[0]
    m['samples'] = np.array(ks, np.int64); m['frame_rows'] = np.minimum(np.array(ks) // step, S - 1)
    np.savez(f'{dst}/meta.npz', **m); tot += len(ks)
    print(v, 'frames20', n20, 'samples', len(ks), flush=True)
print('views', len(rows), 'samples', tot)
