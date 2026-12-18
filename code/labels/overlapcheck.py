"""How much overlapping speech does EgoCom have? Share of speech frames (25 fps, transcript clock) where >= 2 people
talk, from the transcript and from the near-field mics (only people who wear a camera have one).
怎么用: python -m labels.overlapcheck
"""
import json
import numpy as np
from .common import FPS, conv_info, speech_mask, workdir, video_rows

tot = {'tr_speech': 0, 'tr_overlap': 0, 'nf_speech': 0, 'nf_overlap': 0, 'tr_speech_cam': 0, 'tr_overlap_cam': 0}
for conv in sorted({v['conversation_id'] for v in video_rows()}):
    ci = conv_info(conv); n = int(ci['duration'] * FPS); cams = ci['cams']
    T = np.stack([speech_mask(ci['segments'][q], n) for q in ci['persons']]).sum(0)
    Tc = np.stack([speech_mask(ci['segments'][q], n) for q in cams]).sum(0)
    az = np.load(workdir(conv) + '/audio.npz'); V = np.stack([az[f'd{p}'][1][:n] > 0.5 for p in cams]).sum(0)
    tot['tr_speech'] += int((T >= 1).sum()); tot['tr_overlap'] += int((T >= 2).sum())
    tot['tr_speech_cam'] += int((Tc >= 1).sum()); tot['tr_overlap_cam'] += int((Tc >= 2).sum())
    tot['nf_speech'] += int((V >= 1).sum()); tot['nf_overlap'] += int((V >= 2).sum())
print(json.dumps({**tot, 'transcript_overlap_share': round(tot['tr_overlap'] / tot['tr_speech'], 4),
                  'transcript_overlap_share_cam_wearers': round(tot['tr_overlap_cam'] / tot['tr_speech_cam'], 4),
                  'nearfield_overlap_share': round(tot['nf_overlap'] / tot['nf_speech'], 4)}))
