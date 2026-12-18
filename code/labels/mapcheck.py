"""Check "which glasses does which transcript speaker wear" from sound alone, for every conversation.

记什么 (<KEEP>/_qa/mapcheck.json + printed table): for camera device p and transcript speaker q, AUC of device p's
100-4000 Hz energy on frames where only q talks vs frames where only others talk (best lag within +-0.5 s). The right
pairing has a clearly high AUC (own voice is loudest on own glasses, 0.8-0.97 in normal conversations). best_perm = the
assignment of devices to speakers with the highest total AUC; a conversation is flagged when it differs from the
dataset's naming (device p = speaker p) or when the named pairing is below 0.6.
怎么用: python -m labels.mapcheck [conv ...]
"""
import itertools, json, os, sys
import numpy as np
from .common import FPS, conv_info, speech_mask, video_rows
from .audio import load16k, band_energy_db, shift, auc

KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')


def check(conv):
    ci = conv_info(conv); cams, persons = ci['cams'], ci['persons']
    n = int(ci['duration'] * FPS)
    talk = {q: speech_mask(ci['segments'][q], n) for q in persons}
    E = {}
    for p in cams:
        e = band_energy_db(load16k(ci['videos'][p]['wav']))[:n]
        E[p] = np.pad(e, (0, max(0, n - len(e))), constant_values=e.min())
    M = {}
    for p in cams:
        for q in persons:
            others = np.zeros(n, bool)
            for r in persons:
                if r != q: others |= talk[r]
            own, oth = talk[q] & ~others, ~talk[q] & others
            if own.sum() < 10 * FPS or oth.sum() < 10 * FPS:
                M[(p, q)] = None; continue
            M[(p, q)] = max(auc(shift(E[p], -g, E[p].min())[own], shift(E[p], -g, E[p].min())[oth]) for g in range(-FPS // 2, FPS // 2 + 1, 2))
    best, best_s = None, -1
    for perm in itertools.permutations(persons, len(cams)):
        s = sum(M[(p, q)] or 0 for p, q in zip(cams, perm))
        if s > best_s: best, best_s = dict(zip(cams, perm)), s
    named = {p: M.get((p, p)) for p in cams}
    flag = any(best[p] != p for p in cams) or any(v is not None and v < 0.6 for v in named.values())
    return {'conv': conv, 'cams': cams, 'persons': persons, 'named_auc': named, 'best_perm': best,
            'matrix': {f'dev{p}_spk{q}': (round(v, 3) if v is not None else None) for (p, q), v in M.items()}, 'flag': flag}


def main():
    convs = sys.argv[1:] or sorted({v['conversation_id'] for v in video_rows()})
    res = []
    for c in convs:
        r = check(c); res.append(r)
        print(('FLAG ' if r['flag'] else 'ok   ') + c, 'named', {p: (round(v, 2) if v is not None else None) for p, v in r['named_auc'].items()},
              'best', r['best_perm'], flush=True)
    d = os.path.join(KEEP, '_qa'); os.makedirs(d, exist_ok=True)
    json.dump(res, open(os.path.join(d, 'mapcheck.json'), 'w'), indent=1)
    print('flagged', sum(r['flag'] for r in res), 'of', len(res))


if __name__ == '__main__':
    main()
