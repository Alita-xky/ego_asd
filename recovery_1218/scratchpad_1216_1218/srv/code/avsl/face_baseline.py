"""No-audio reference for the face-level AP: chance level (share of speaking faces) and "bigger face = more likely
speaking" (score = box area), on the same labelled faces as avsl.train_zhao.evaluate.
怎么用: python -m avsl.face_baseline <split>
"""
import sys
import numpy as np
from torch.utils.data import DataLoader
from .baselines import NoAudio
from .train_zhao import split, ap

ys, area, xc = [], [], []
for b in DataLoader(NoAudio(split(sys.argv[1]), train=False), 256, num_workers=16):
    m = (b['flabel'] >= 0) & b['fvalid']; bx = b['box']
    ys += b['flabel'][m].tolist(); area += ((bx[..., 2] - bx[..., 0]) * (bx[..., 3] - bx[..., 1]))[m].tolist()
    xc += (-(((bx[..., 0] + bx[..., 2]) / 2 - 0.5).abs()))[m].tolist()
print('faces', len(ys), 'speaking_share(chance AP)', round(float(np.mean(ys)), 3), 'AP_by_face_size', round(ap(area, ys), 3),
      'AP_by_closeness_to_centre', round(ap(xc, ys), 3), flush=True)
