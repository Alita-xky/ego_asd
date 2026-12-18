"""Identity sheet: one row per identity with a face crop of each of its tracks (longest first), to check by eye
that every face in a row is the same person.

记什么 (KEEP/<conv>/review/ids.jpg): rows P1 / P2 / P3 / reflection / unknown, up to 24 tracks each (more rows when
needed); each crop is the middle frame of the track, labelled "v<view> <seconds>s".
怎么用: EGO_KEEP=<labels_out> python -m labels.idsheet <conv> ...
"""
import json, os, sys
import numpy as np, cv2

KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')
N = 24


def sheet(conv):
    d = os.path.join(KEEP, conv); ident = json.load(open(d + '/identity.json'))['tracks']
    rows = {}
    for f in sorted(os.listdir(d + '/work')):
        if not (f.startswith('faces_P') and f.endswith('.npz')): continue
        p = int(f[7:-4]); z = np.load(f'{d}/work/{f}', allow_pickle=True)
        for i, g in enumerate(z['gray_sample']):
            v = ident.get(f'P{p}_T{i:03d}')
            if v is None: continue
            key = v['note'] if v['note'] != 'person' else f"P{v['identity']}"
            im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            cv2.putText(im, f'v{p} {v["seconds"]:.0f}s', (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            rows.setdefault(key, []).append((v['seconds'], im))
    out = []
    for k in sorted(rows, key=lambda k: (not k.startswith('P'), k)):
        L = [im for _, im in sorted(rows[k], key=lambda x: -x[0])][:N * 2]
        for j in range(0, len(L), N):
            seg = L[j:j + N]; seg += [np.zeros((112, 112, 3), np.uint8)] * (N - len(seg))
            lab = np.zeros((112, 100, 3), np.uint8)
            cv2.putText(lab, k[:10], (2, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(lab, f'{sum(s for s, _ in rows[k]):.0f}s', (2, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            out.append(np.hstack([lab] + seg))
    os.makedirs(d + '/review', exist_ok=True)
    cv2.imwrite(d + '/review/ids.jpg', np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 75])
    print(conv, {k: len(v) for k, v in rows.items()}, flush=True)


if __name__ == '__main__':
    for c in sys.argv[1:]:
        sheet(c)
