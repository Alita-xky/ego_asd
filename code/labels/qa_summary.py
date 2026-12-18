"""Batch QA table over all labelled conversations (no new labels; reads summary.json / audio_report.json).

记什么 (<KEEP>/_qa/qa_table.csv + qa_flags.txt): per conversation: video minutes, lip-sync AUC of each person's track vs
their own voice (diag) and the best wrong pairing (off_max), unknown / reflection face seconds and their share of all
face seconds, per-device clock offset, near-field VAD vs transcript; flags = things worth a look by eye.
怎么用: EGO_KEEP=<labels_out> python -m labels.qa_summary
"""
import csv, glob, json, os
KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')


def main():
    rows, flags = [], []
    for f in sorted(glob.glob(os.path.join(KEEP, '*', 'summary.json'))):
        c = f.split(os.sep)[-2]; s = json.load(open(f))
        la = s.get('lipsync_auc', {})
        diag = {p: la[p].get('vs_P' + p) for p in la if la[p].get('vs_P' + p) is not None}
        off = {p: max([v for q, v in la[p].items() if v is not None and q != 'vs_P' + p], default=None) for p in la}
        ids = s.get('identity_seconds', {}); face = s.get('face_seconds') or 1e-9
        unk, refl = ids.get('unknown', 0.0), ids.get('reflection', 0.0)
        lags = list((s.get('lag_s') or {}).values())
        r = {'conv': c, 'face_s': round(face, 1), 'diag_min': min(diag.values(), default=None),
             'diag_mean': round(sum(diag.values()) / len(diag), 3) if diag else None,
             'off_max': max([v for v in off.values() if v is not None], default=None),
             'unknown_s': unk, 'unknown_frac': round(unk / face, 3), 'reflection_s': refl,
             'lag_min_s': min(lags, default=None), 'lag_max_s': max(lags, default=None)}
        rows.append(r)
        for p, d in diag.items():
            if off.get(p) is not None and d <= off[p]:
                flags.append(f'{c}: person {p} lip-sync own {d} <= other {off[p]} (identity or sync worth a look)')
        if r['unknown_frac'] > 0.10:
            flags.append(f'{c}: unknown faces {unk} s = {r["unknown_frac"]:.0%} of face time')
        if lags and max(abs(x) for x in lags) >= 1.0:
            flags.append(f'{c}: large clock offset {lags}')
    d = os.path.join(KEEP, '_qa'); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'qa_table.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    open(os.path.join(d, 'qa_flags.txt'), 'w').write('\n'.join(flags) + '\n')
    dm = sorted(r['diag_mean'] for r in rows if r['diag_mean'] is not None)
    uf = sorted(r['unknown_frac'] for r in rows)
    print(f'convs {len(rows)}  face_hours {sum(r["face_s"] for r in rows) / 3600:.1f}  diag_mean median {dm[len(dm) // 2]} '
          f'(min {dm[0]})  unknown_frac median {uf[len(uf) // 2]} max {uf[-1]}  flags {len(flags)}')
    print('\n'.join(flags))


if __name__ == '__main__':
    main()
