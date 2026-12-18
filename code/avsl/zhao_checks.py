"""Checks for the faithful Zhao reproduction: (1) our GCC-PHAT == Zhao's LogMelGccExtractor.gcc_phat (librosa),
(2) overlay sheet of a few training samples (image + target disc + speaker cell) to look at by eye.
怎么用: python -m avsl.zhao_checks <out.jpg>
"""
import os, sys, importlib.util
import numpy as np, cv2
from .zhao_data import EgoComZhao, gcc_phat, NFFT, GH, GW
from .zhao_ref import ZHAO

out = sys.argv[1]
try:
    spec = importlib.util.spec_from_file_location('zg', os.path.join(ZHAO, 'data', 'gccphat.py')); zg = importlib.util.module_from_spec(spec); spec.loader.exec_module(zg)
    ex = zg.LogMelGccExtractor(44100, 512, 294, 48, 'hann', 50)
    x = np.random.default_rng(0).normal(size=(2, 55125)).astype(np.float32)
    ref = ex.gcc_phat(sig=x[1], refsig=x[0])[0]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
    ours = gcc_phat(x[1], x[0], 294, win)
    print('GCC shapes', ref.shape, ours.shape, 'max abs diff', float(np.abs(ref - ours).max()), 'max', float(np.abs(ref).max()), flush=True)
except Exception as e:
    print('GCC_CHECK_SKIPPED', repr(e)[:200], flush=True)
ds = EgoComZhao(['day_2__con_5'], train=False)
rows, picked = [], 0
for i in range(0, len(ds), 97):
    s = ds[i]
    if s['spk'].sum() == 0: continue
    img = ((s['image'].numpy().transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8)
    img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (GW * 3, GH * 3))
    g = cv2.resize(s['gt'].numpy().astype(np.uint8) * 255, (GW * 3, GH * 3), interpolation=cv2.INTER_NEAREST)
    img[g > 0] = (0.5 * img[g > 0] + [0, 110, 0]).astype(np.uint8)
    for r, c in np.argwhere(s['spk'].numpy() == 1):
        cv2.circle(img, (int(c * 3 + 1), int(r * 3 + 1)), 4, (0, 0, 255), -1)
    cv2.putText(img, f'gcc std {float(s["gcc"].std()):.3f} wearer {int(s["wearer"])} off {int(s["off"])}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    rows.append(img); picked += 1
    if picked == 6: break
cv2.imwrite(out, np.vstack([np.hstack(rows[j:j + 3]) for j in range(0, 6, 3)]))
print('SHEET', out, 'samples', len(ds), flush=True)
