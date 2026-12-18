"""Conversation-level bootstrap of the difference between two models on the hard_eval face set.

Resamples test conversations with replacement (faces of one conversation are not independent), recomputes AP and
fa@r90 per subset for both models on the same resample, and reports the mean difference, its 95 % interval and how
often model A beats model B.
记什么: printed table (+ <runs>/hard_boot_<A>_vs_<B>.json)
怎么用: python -m avsl.hard_boot --runs $R/avsl_runs --a G3_face_dir_gated --b gatefusion [--n 1000]
"""
import argparse, json, os
import numpy as np

TAGS = ['all', 'offscreen', 'wearer', 'overlap', 'motion', 'multiface', 'small', 'side', 'occluded', 'faceover', 'truncated']


def ap(score, y):
    if len(y) == 0 or y.sum() == 0: return np.nan
    o = np.argsort(-score, kind='stable'); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def metrics(s, y, tag, idx):
    s, y = s[idx], y[idx]; pos = np.sort(s[y == 1]); thr = pos[int(0.10 * len(pos))]
    out = {}
    for t in TAGS:
        sel = tag[t][idx]; neg = sel & (y == 0)
        out[t] = (ap(s[sel], y[sel]), float((s[neg] >= thr).mean()) if neg.any() else np.nan)
    return out


def main():
    g = argparse.ArgumentParser(); g.add_argument('--runs', required=True)
    g.add_argument('--a', required=True); g.add_argument('--b', required=True)
    g.add_argument('--n', type=int, default=1000); g.add_argument('--seed', type=int, default=0); a = g.parse_args()
    z = np.load(os.path.join(a.runs, 'hard_eval_scores.npz'))
    y, conv = z['label'].astype(int), z['conv']; tag = {t: z['tag_' + t] for t in TAGS}
    sa, sb = z['s_' + a.a], z['s_' + a.b]
    convs = np.unique(conv); rows = {c: np.where(conv == c)[0] for c in convs}; rng = np.random.default_rng(a.seed)
    full_a, full_b = metrics(sa, y, tag, np.arange(len(y))), metrics(sb, y, tag, np.arange(len(y)))
    D = {t: [] for t in TAGS}
    for _ in range(a.n):
        idx = np.concatenate([rows[c] for c in rng.choice(convs, len(convs))])
        ma, mb = metrics(sa, y, tag, idx), metrics(sb, y, tag, idx)
        for t in TAGS: D[t].append((ma[t][0] - mb[t][0], ma[t][1] - mb[t][1]))
    res = {}
    print(f'{a.a} vs {a.b}: {len(convs)} conversations, {a.n} resamples. AP: A-B (95% CI) P(A>B) | fa@r90: A-B (95% CI) P(A<B)')
    for t in TAGS:
        d = np.array(D[t], float); r = {}
        for j, (nm, better) in enumerate((('AP', 1), ('fa_r90', -1))):
            v = d[:, j][np.isfinite(d[:, j])]
            if len(v) == 0: continue
            r[nm] = {'A': full_a[t][j], 'B': full_b[t][j], 'diff': full_a[t][j] - full_b[t][j],
                     'lo': float(np.percentile(v, 2.5)), 'hi': float(np.percentile(v, 97.5)), 'p_A_better': float((better * v > 0).mean())}
        res[t] = r
        f = lambda k: f"{r[k]['diff']:+.3f} ({r[k]['lo']:+.3f},{r[k]['hi']:+.3f}) {r[k]['p_A_better']:.2f}" if k in r else '-'
        print(f'{t:<10} AP {f("AP"):<34} fa {f("fa_r90")}')
    json.dump(res, open(os.path.join(a.runs, f'hard_boot_{a.a}_vs_{a.b}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
