"""Where does off-screen speaker naming lose? (11-30 diagnostic for avsl.ident)
Per source / test split, over the ground-truth off-screen person-windows (ident_gt):
  detect   share with p_off > t  (the state head finds the off-screen speech at all)
  inmem    share whose person already has a voice prototype (built from predicted on-screen speaking, as avsl.ident)
  name     naming accuracy of the voice argmax among the non-visible persons in memory, split by number of candidates
  ceiling  naming accuracy with ORACLE prototypes (built from gt windows where that person speaks alone), per window and
           with the embedding pooled over the whole contiguous off-screen stretch of that person (segment level)
  overlap  share of those windows where someone else speaks at the same time
怎么用: python -m avsl.ident_diag --srcs egocom,easycom9,ego4d --s2 $R/temporal/T_ctx_regA
"""
import argparse, json
import numpy as np
from . import joint_zhao as J
from .ident import load, K

R = J.R


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--s1', default=f'{R}/s1x/J4E9_W3_s1')
    a.add_argument('--s2', default=''); a.add_argument('--t_off', type=float, default=0.5); a.add_argument('--t_f', type=float, default=0.5)
    a.add_argument('--proj', default=''); a.add_argument('--win', default='')
    a = a.parse_args(); idx = f'{a.s1}/idx'
    for src in a.srcs.split(','):
        d = load(src, 'test', a.s1, idx, a.s2, a.proj, a.win); DS = d['spk'].shape[1]
        c = dict(off=0, detect=0, inmem=0, overlap=0, name_n={}, name_ok={}, orc_n={}, orc_ok={}, seg_n=0, seg_ok=0, seg_len=[])
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            w = int(d['wpid'][rows[0]])
            # oracle prototypes: windows where exactly one person speaks and that person is visible (so a face says who)
            gsum, gmass = {}, {}
            for i in rows:
                gt = {int(q) for q in d['talk'][i] if q >= 0}; vis = {int(q) for q in d['pid'][i] if q >= 0}
                if len(gt) == 1 and (gt & vis):
                    q = next(iter(gt)); gsum[q] = gsum.get(q, np.zeros(DS)) + d['spk'][i]; gmass[q] = gmass.get(q, 0) + 1
            gproto = {q: gsum[q] / gmass[q] for q in gsum if gmass[q] >= 5}
            proto, mass = {}, {}; seg = []                                   # seg: (person, [rows]) contiguous off-screen stretches
            for i in rows:
                e = d['spk'][i]; vis = {int(q) for q in d['pid'][i] if q >= 0}; gt = {int(q) for q in d['talk'][i] if q >= 0}
                pf = d['pf'][i]
                for s in range(K):
                    q = int(d['pid'][i, s])
                    if q >= 0 and pf[s] > a.t_f: proto[q] = proto.get(q, np.zeros(DS)) + pf[s] * e; mass[q] = mass.get(q, 0) + pf[s]
                off = gt - vis - {w}
                for q in off:
                    c['off'] += 1; det = d['poff'][i] > a.t_off; c['detect'] += det; c['overlap'] += len(gt) > 1
                    if seg and seg[-1][0] == q and seg[-1][1][-1] == i - 1: seg[-1][1].append(i)
                    else: seg.append((q, [i]))
                    if q in mass and mass[q] >= 1: c['inmem'] += 1
                    else: continue
                    cand = [p for p in mass if p not in vis and mass[p] >= 1]
                    sims = {p: float(e @ (proto[p] / mass[p])) / (np.linalg.norm(proto[p] / mass[p]) + 1e-6) for p in cand}
                    nb = min(len(cand), 3); c['name_n'][nb] = c['name_n'].get(nb, 0) + 1; c['name_ok'][nb] = c['name_ok'].get(nb, 0) + (max(sims, key=sims.get) == q)
                    if q in gproto:
                        oc = [p for p in gproto if p not in vis]
                        os_ = {p: float(e @ gproto[p]) / (np.linalg.norm(gproto[p]) + 1e-6) for p in oc}
                        nb = min(len(oc), 3); c['orc_n'][nb] = c['orc_n'].get(nb, 0) + 1; c['orc_ok'][nb] = c['orc_ok'].get(nb, 0) + (max(os_, key=os_.get) == q)
            for q, rs in seg:                                                  # segment-level oracle naming
                if q not in gproto: continue
                e = d['spk'][rs].mean(0); vis = set()
                for i in rs: vis |= {int(x) for x in d['pid'][i] if x >= 0}
                oc = [p for p in gproto if p not in vis]
                if not oc: continue
                os_ = {p: float(e @ gproto[p]) / (np.linalg.norm(gproto[p]) + 1e-6) for p in oc}
                c['seg_n'] += 1; c['seg_ok'] += max(os_, key=os_.get) == q; c['seg_len'].append(len(rs))
        n = max(c['off'], 1)
        out = dict(src=src, off_windows=c['off'], detect=round(c['detect'] / n, 3), inmem=round(c['inmem'] / n, 3), overlap=round(c['overlap'] / n, 3),
                   name_by_ncand={k2: (c['name_n'][k2], round(c['name_ok'][k2] / c['name_n'][k2], 3)) for k2 in sorted(c['name_n'])},
                   name_all=round(sum(c['name_ok'].values()) / max(sum(c['name_n'].values()), 1), 3),
                   oracle_by_ncand={k2: (c['orc_n'][k2], round(c['orc_ok'][k2] / c['orc_n'][k2], 3)) for k2 in sorted(c['orc_n'])},
                   oracle_segment=(c['seg_n'], round(c['seg_ok'] / max(c['seg_n'], 1), 3), round(float(np.mean(c['seg_len'])), 1) if c['seg_len'] else 0))
        print('DIAG', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
