"""Ego4D DER the official way (12-01): pyannote DiarizationErrorRate per clip, averaged over clips, as in the Ego4D
audio-visual baseline (diarization/audio-visual/DER/der_with_vad.py of github.com/EGO4D/audio-visual: reference = the
annotated voice segments of every person incl. the wearer, hypothesis = predicted speaker segments, uem = the whole clip,
no collar, overlaps counted, optimal label mapping; the official script works on a 30 fps frame clock, here seconds).
Differences from avsl.ident's window DER: real reference boundaries instead of the 0.2 s grid, per-clip mean instead of
pooled windows. Caveat for the paper: our heads are the ANNOTATED face tracks (as in the Ego4D ASD benchmark), the
published AV-diarization numbers (Ego4D baseline, Intel 2022, STHG) come with their own tracker.
Hypothesis per window = the predicted label set saved by avsl.ident --save_pred 1 ('W' = wearer, cluster ids); a window is
centred on its frame k and as long as the view's grid step (median spacing of k, 0.2 s on the usual grid), so windows tile
the time without overlap. 'U' (speech detected but given to nobody) is left out of the hypothesis = counted as missed
speech here (the window DER counts it as a wrong label; the official baseline has no such class).
记什么: printed DER (mean over clips, pooled) + <pred>.der.json
怎么用: python -m avsl.ego4d_der --pred $R/ident/runs_P1/M_voice_arc_ego4d_pred.json [--idx $R/s1x/P1_s1/idx]
"""
import argparse, json, os
import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
from . import joint_zhao as J
from .ident_gt import base_of, ego4d_voice, conv_cam

R = J.R; FPS, WIN = 25.0, 0.2                      # k = frame index on the 0.2 s grid, window centred on it


def main():
    a = argparse.ArgumentParser(); a.add_argument('--pred', required=True); a.add_argument('--idx', default=f'{R}/s1x/P1_s1/idx')
    a.add_argument('--split', default='test'); a.add_argument('--src', default='ego4d', help='ego4d_det: faces from our own detector (avsl.ego4d_det)'); a = a.parse_args()
    preds = json.load(open(a.pred)); base = base_of(a.src, a.split); voice = ego4d_voice(a.split, a.idx)
    metric = DiarizationErrorRate(); per = {}; pooled = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
    for v, V in enumerate(base.views):
        if str(v) not in preds: continue
        conv, _ = conv_cam(V); d = voice[conv]; dur = V.n / 25.0
        ref = Annotation()
        for pid, segs in d['seg'].items():
            for s, e in segs:
                if e > s: ref[Segment(s, min(e, dur))] = pid
        hyp = Annotation(); ks = np.array(sorted(k for k, _ in preds[str(v)])); dk = np.diff(ks)
        step = float(np.median(dk[dk > 0])) if (dk > 0).any() else FPS * WIN; half = step / FPS / 2
        for k, labs in preds[str(v)]:
            for x in labs:
                if x == 'U': continue
                hyp[Segment(max(k / FPS - half, 0), min(k / FPS + half, dur)), x] = x        # track = label: overlapping labels kept
        det = metric(ref, hyp, uem=Segment(0, dur), detailed=True)
        per[conv] = round(det['diarization error rate'], 4)
        for key, name in (('total', 'total'), ('missed detection', 'miss'), ('false alarm', 'fa'), ('confusion', 'conf')): pooled[name] += det[key]
    tot = max(pooled['total'], 1e-9)
    out = dict(pred=a.pred, clips=len(per), DER_mean=round(float(np.mean(list(per.values()))), 4),
               DER_pooled=round((pooled['miss'] + pooled['fa'] + pooled['conf']) / tot, 4),
               miss=round(pooled['miss'] / tot, 4), fa=round(pooled['fa'] / tot, 4), conf=round(pooled['conf'] / tot, 4), per_clip=per)
    json.dump(out, open(a.pred.replace('.json', '') + '.der.json', 'w'), indent=1)
    print('EGO4D_DER', json.dumps({k: out[k] for k in ('clips', 'DER_mean', 'DER_pooled', 'miss', 'fa', 'conf')}), flush=True)


if __name__ == '__main__':
    main()
