"""12-09 audio-only diarization baselines, step 3 (main env): score RTTMs with EXACTLY the scorers of the main table.
EasyCom9 / EgoCom: window DER of avsl.ident (0.2 s grid, same gt sets, same Hungarian mapping; no 'W' label here, so the
wearer is just one more cluster mapped by overlap). A label is active in a window if its turns cover >= half of it.
Ego4D: official-style per-clip DER (pyannote metric, whole clip, no collar, overlaps counted) as avsl.ego4d_der.
怎么用: . $R/zhao_env.sh; cd $R/code; python3 audio_only/score_audio_only.py --tag diarizen_v2"""
import argparse, glob, json, os
import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
from avsl.ident import load, score_view
from avsl.ident_gt import base_of, ego4d_voice, conv_cam
A = os.environ.get('AO', '/home/ma-user/modelarts/user-job-dir/ego_asd/audio_only'); R = '/home/ma-user/modelarts/user-job-dir/ego_asd'
S1 = os.environ.get('AO_S1', f'{R}/s1x/C2L_s1'); CTX = ''; I = f'{S1}/idx'   # 12-21 m3: test index of the C2L export (same windows; no stage 2)


def rttm(f):
    out = []
    for l in open(f):
        p = l.split()
        if p and p[0] == 'SPEAKER': out.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return out


def main():
    g = argparse.ArgumentParser(); g.add_argument('--tag', required=True)
    g.add_argument('--split', default='test'); g.add_argument('--srcs', default='easycom9,egocom,ego4d')   # 12-22: val (EgoCom) to set online DiariZen's delta
    g.add_argument('--root', default='', help='RTTM root (default <A>/out/<tag>)'); a = g.parse_args(); res = {}
    root = a.root or f'{A}/out/{a.tag}'
    for src in [x for x in ['easycom9', 'egocom'] if x in a.srcs.split(',')]:
        d = load(src, a.split, S1, I, CTX, '', CTX, 'oracle'); tot = {}; nv = 0
        for v in np.unique(d['vi']):
            f = f'{root}/{src}/{int(v)}.rttm'
            if not os.path.exists(f): print('MISSING', f); continue
            turns = rttm(f); nv += 1
            lm = {l: 10**6 + j for j, l in enumerate(sorted({t[2] for t in turns}))}   # 12-21: int ids (score_view adds the int wearer id), never equal to a gt pid
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            P = []
            for i in rows:
                t0 = d['k'][i] / 25.0 - 0.1; t1 = t0 + 0.2; lab = {}
                for s, e, l in turns:
                    ov = min(e, t1) - max(s, t0)
                    if ov > 0: lab[lm[l]] = lab.get(lm[l], 0) + ov
                P.append({l for l, ov in lab.items() if ov >= 0.1})
            G = [{int(q) for q in d['talk'][i] if q >= 0} for i in rows]
            s = score_view(P, G, [None] * len(rows), d, rows)
            for k, x in s.items(): tot[k] = tot.get(k, 0) + x
        gt = max(tot['gt'], 1)
        res[src] = dict(views=nv, DER=round((tot['miss'] + tot['fa'] + tot['conf']) / gt, 4), miss=round(tot['miss'] / gt, 4),
                        fa=round(tot['fa'] / gt, 4), conf=round(tot['conf'] / gt, 4), off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4))
        print('AUDIO_ONLY', a.tag, src, json.dumps(res[src]), flush=True)
    if 'ego4d' not in a.srcs.split(',') or a.split != 'test':
        json.dump(res, open(f'{A}/score_{a.tag}_{a.split}.json', 'w'), indent=1); return
    base = base_of('ego4d', 'test'); voice = ego4d_voice('test', I); metric = DiarizationErrorRate(); per = {}
    pooled = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
    for v, V in enumerate(base.views):
        f = f'{root}/ego4d/{v}.rttm'
        if not os.path.exists(f): print('MISSING', f); continue
        conv, _ = conv_cam(V); dv = voice[conv]; dur = V.n / 25.0
        ref = Annotation()
        for pid, segs in dv['seg'].items():
            for s, e in segs:
                if e > s: ref[Segment(s, min(e, dur))] = pid
        hyp = Annotation()
        for j, (s, e, l) in enumerate(rttm(f)):
            if min(e, dur) > s: hyp[Segment(s, min(e, dur)), j] = l
        det = metric(ref, hyp, uem=Segment(0, dur), detailed=True); per[conv] = det['diarization error rate']
        for key, name in (('total', 'total'), ('missed detection', 'miss'), ('false alarm', 'fa'), ('confusion', 'conf')): pooled[name] += det[key]
    t = max(pooled['total'], 1e-9)
    res['ego4d'] = dict(clips=len(per), DER_mean=round(float(np.mean(list(per.values()))), 4), DER_pooled=round((pooled['miss'] + pooled['fa'] + pooled['conf']) / t, 4),
                        miss=round(pooled['miss'] / t, 4), fa=round(pooled['fa'] / t, 4), conf=round(pooled['conf'] / t, 4))
    print('AUDIO_ONLY', a.tag, 'ego4d', json.dumps(res['ego4d']), flush=True)
    json.dump(res, open(f'{A}/score_{a.tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
