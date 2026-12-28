"""Appendix figure: the causal perception model in detail (12-28). Zooms into the 'Causal perception model' block of
Fig. 2 (make_system.py, same palette and fonts).
Checked against code 12-28 (avsl/stream.py = C2L recipe, avsl/perception.py, avsl/zhao_model.py, avsl/dolphin_feats.py,
avsl/whisper_feats.py --causal 6 --half 1):
  faces   DOLPHIN (frozen) on 32 mouth crops 88x88 + the ear-mix 16 kHz audio of the 1.28 s segment -> per face
          [AV fusion 128 ch x 8 bins | lip 64 ch x 8 bins] = 1536; h_d = LN, Linear 1536->192, GELU, Linear 192->192;
          box 4 -> Linear -> 192; evidence [3 GCC values at delta-1, delta, delta+1 | validity flag] = 4 -> Linear -> 192; sum.
  audio   GCC-PHAT of the ear pair, 188 frames x 66 lags; Zhao's audio ViT (random init, trained): Conv 8x6 patches ->
          23 x 11 = 253 tokens + CLS, 6 layers, 3 heads, d 192; the CLS output = audio token.
  speech  Whisper-large-v3 encoder (frozen) on the 6.64 s ending at t + tau; the 64 output frames of the segment -> 8 bins
          x 2560 (block 16 | final); per bin LN, Linear 2560->64, GELU; concat 512 -> Linear 512->192, GELU, Linear.
  window  one attention layer (4 heads) over [audio, speech, up to 8 faces].
  time    2 pre-LN blocks, 4 heads, FFN 768; a token of window t attends to every token of windows t-30 .. t; learned bias
          per layer, head and window distance 0..30; type embedding (3) + track ('lane') embedding for face tokens.
  heads   p_face = MLP([f_i, a, s]) 576->192->1; [p_wear, p_off] = Linear([a, mean f]) 384->2; p_sp = Linear 384->1.
The GCC-PHAT curve in (b) is a drawing, not data.
怎么用: ~/ego_asd/.venv/bin/python paper/figs/make_perception.py -> paper/figs/perception.pdf / perception.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

H = os.path.dirname(os.path.abspath(__file__))
INK, MUTE, LINE, EDGE = '#262A30', '#7A818B', '#5F6670', '#C9CED6'
FEA, PER = '#F3F4F6', '#EDF3FA'
ACC = '#C2571A'
PC = {'A': '#E4743A', 'B': '#3A78D4'}
TOK = {'audio': '#8C9BB0', 'speech': '#5AA9A3', 'face': '#E9A66A'}
TRN = '#9DB4D3'                                    # edge of trained modules
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 6.5, 'text.color': INK, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Helvetica', 'mathtext.it': 'Helvetica:italic', 'mathtext.bf': 'Helvetica:bold'})
FW, FH = 5.5, 4.05
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')
FS, FSS, FST = 6.2, 5.5, 6.8                       # body, small, panel titles


def rbox(x, y, w, h, fc, ec='none', lw=0.6, r=0.04, z=1, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls))


def arr(p, q, rad=0.0, col=LINE, lw=0.6, z=3):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>,head_length=2.2,head_width=1.4',
                                 color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def snow(x, y, r, col='#4F86B8', lw=0.5):
    for k in range(3):
        a = np.radians(90 + 60 * k); dx, dy = r * np.cos(a), r * np.sin(a)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=col, lw=lw, zorder=6, solid_capstyle='round')
        for sgn in (1, -1):
            ex, ey = x + sgn * dx * 0.62, y + sgn * dy * 0.62
            for b in (35, -35):
                bb = a + np.radians(b) + (0 if sgn > 0 else np.pi)
                ax.plot([ex, ex + 0.38 * r * np.cos(bb)], [ey, ey + 0.38 * r * np.sin(bb)], color=col, lw=lw * 0.85, zorder=6, solid_capstyle='round')


def tok(x, y, kind, s=0.12, ec='none', z=4):
    rbox(x - s / 2, y - s / 2, s, s, TOK[kind], ec=ec, r=0.018, z=z)


def label(x, y, t, **k):
    k.setdefault('fontsize', FSS); k.setdefault('color', MUTE); k.setdefault('va', 'center')
    ax.text(x, y, t, **k)


# =============== (a) fusion within a window ===============
AT, AB = 4.0, 2.2
rbox(0.02, AB, FW - 0.04, AT - AB, PER, r=0.06, z=0)
ax.text(0.1, AT - 0.1, '(a) Fusion within a window', fontsize=FST, fontweight='bold', va='center')
snow(3.62, AT - 0.1, 0.035); label(3.69, AT - 0.1, 'frozen')
rbox(4.12, AT - 0.155, 0.14, 0.11, 'white', ec=TRN, lw=0.7, r=0.02, z=2); label(4.31, AT - 0.1, 'trained')
label(4.77, AT - 0.1, 'tokens: $d$ = 192')

XI = 0.1                                            # input labels
XE, WE, HE = 1.2, 0.82, 0.25                       # front-ends
XP, WP, HP = 2.5, 1.18, 0.25                        # projections
XS = 4.0                                            # sum / token column
XA, WA = 4.5, 0.26                                 # per-window attention
XO = 5.03                                            # output tokens
YD, YB, YG = 3.58, 3.29, 3.0                        # face rows: DOLPHIN, box, evidence
YAU, YSP = 2.68, 2.39                               # audio, speech rows


def front(y, t, frozen=True, sub=None):
    rbox(XE, y - HE / 2, WE, HE, 'white', ec=EDGE, lw=0.6, z=2)
    ax.text(XE + WE / 2 - (0.05 if frozen else 0), y + (0.04 if sub else 0), t, ha='center', va='center', fontsize=FS, zorder=3)
    if sub: ax.text(XE + WE / 2, y - 0.065, sub, ha='center', va='center', fontsize=FSS - 0.4, color=MUTE, zorder=3)
    if frozen: snow(XE + WE - 0.08, y + 0.06, 0.035)


def proj(y, t, h=HP):
    rbox(XP, y - h / 2, WP, h, 'white', ec=TRN, lw=0.7, z=2)
    ax.text(XP + WP / 2, y, t, ha='center', va='center', fontsize=FSS, zorder=3, linespacing=1.15)


# faces: DOLPHIN, box, evidence
label(XI, YD, 'mouth crops 32$\\times$88$\\times$88\n+ audio, 1.28 s', linespacing=1.15)
front(YD, 'DOLPHIN')
arr((XE + WE, YD), (XP, YD)); label((XE + WE + XP) / 2, YD + 0.07, '1536', ha='center')
proj(YD, '$h_d$: MLP 1536$\\to$192')
label(XI, YB, 'face box (track)')
arr((0.85, YB), (XP, YB)); label((XE + WE + XP) / 2, YB + 0.07, '4', ha='center')
proj(YB, '$h_b$: linear 4$\\to$192')
label(XI, YG, 'binaural evidence, (b)', color=ACC)
arr((1.3, YG), (XP, YG), col=ACC); label((XE + WE + XP) / 2, YG + 0.07, '3 + flag', ha='center', color=ACC)
proj(YG, '$h_g$: linear 4$\\to$192')
ax.add_patch(Circle((XS - 0.12, YB), 0.055, fc='white', ec=LINE, lw=0.6, zorder=4))
ax.text(XS - 0.12, YB - 0.004, '+', ha='center', va='center', fontsize=7, zorder=5)
for y in (YD, YB, YG):
    ax.plot([XP + WP, XP + WP + 0.08], [y, y], color=LINE, lw=0.6, zorder=3)
    arr((XP + WP + 0.08, y), (XS - 0.12 - 0.055 * (1 if y == YB else 0.7), YB + (0.038 if y == YD else -0.038 if y == YG else 0)))
arr((XS - 0.065, YB), (XS + 0.05, YB))
tok(XS + 0.12, YB, 'face'); label(XS + 0.12, YB + 0.13, '$f_i$', ha='center', color=INK, fontsize=FS)
label(XS + 0.12, YB - 0.13, '$\\leq$8 faces', ha='center')

# audio
label(XI, YAU, 'binaural audio')
front(YAU, 'GCC-PHAT', frozen=False)
arr((0.78, YAU), (XE, YAU))
arr((XE + WE, YAU), (XP, YAU)); label((XE + WE + XP) / 2, YAU + 0.07, '188$\\times$66', ha='center')
proj(YAU, 'audio ViT: 8$\\times$6 patches,\n6 layers, 3 heads', h=0.25)
arr((XP + WP, YAU), (XS + 0.05, YAU)); label((XP + WP + XS) / 2 + 0.02, YAU + 0.07, 'CLS', ha='center')
tok(XS + 0.12, YAU, 'audio'); label(XS + 0.12, YAU + 0.13, '$a$', ha='center', color=INK, fontsize=FS)

# speech
label(XI, YSP, 'audio, past 6 s + 0.64 s')
front(YSP, 'Whisper-L3 enc.')
arr((1.12, YSP), (XE, YSP))
arr((XE + WE, YSP), (XP, YSP)); label((XE + WE + XP) / 2, YSP + 0.07, '8$\\times$2560', ha='center')
proj(YSP, 'per bin $\\to$64, MLP 512$\\to$192', h=0.25)
arr((XP + WP, YSP), (XS + 0.05, YSP))
tok(XS + 0.12, YSP, 'speech'); label(XS + 0.12, YSP - 0.13, '$s$', ha='center', color=INK, fontsize=FS)

# per-window attention
AY0, AY1 = YSP - 0.15, YD - 0.12
rbox(XA, AY0, WA, AY1 - AY0, 'white', ec=TRN, lw=0.7, z=2)
ax.text(XA + WA / 2, (AY0 + AY1) / 2, 'per-window attention\n1 layer, 4 heads', rotation=90, ha='center', va='center', fontsize=FSS, linespacing=1.2)
for y in (YB, YAU, YSP): arr((XS + 0.18, y), (XA, y))
for y, k, t in ((YB, 'face', '$\\hat f_i$'), (YAU, 'audio', '$\\hat a$'), (YSP, 'speech', '$\\hat s$')):
    arr((XA + WA, y), (XO - 0.07, y)); tok(XO, y, k); label(XO + 0.1, y, t, color=INK, fontsize=FS)
label(XO + 0.1, (YB + YAU) / 2, 'to (c)', ha='left')

# =============== (b) per-face binaural evidence ===============
BT, BB, BR = 2.1, 0.03, 2.13
rbox(0.02, BB, BR - 0.02, BT - BB, FEA, r=0.06, z=0)
ax.text(0.1, BT - 0.1, '(b) Per-face binaural evidence', fontsize=FST, fontweight='bold', va='center')
# chain u -> phi -> delta
cy = BT - 0.33
ax.text(0.12, cy, 'box centre $u_{t,i}$', fontsize=FSS, va='center')
arr((0.72, cy), (0.86, cy)); ax.text(0.89, cy, '$\\phi_{t,i}$', fontsize=FS, va='center')
label(0.79, cy + 0.1, 'calibration', ha='center', fontsize=FSS - 0.5)
arr((1.06, cy), (1.2, cy)); ax.text(1.23, cy, '$\\delta_{t,i}$ (expected ITD)', fontsize=FSS, va='center')
label(1.13, cy + 0.1, 'Eq. (1)', ha='center', fontsize=FSS - 0.5)
# GCC-PHAT curve (drawing)
PX0, PX1, PY0, PY1 = 0.3, 2.0, 0.33, 1.5
ax.plot([PX0, PX1], [PY0, PY0], color=LINE, lw=0.5); ax.plot([PX0, PX0], [PY0, PY1], color=LINE, lw=0.5)
label((PX0 + PX1) / 2, PY0 - 0.1, 'ITD', ha='center')
label(PX0 - 0.06, (PY0 + PY1) / 2, 'GCC-PHAT, mean over segment', rotation=90, ha='center')
xs = np.linspace(0, 1, 300); dA, dB = 0.66, 0.3
curve = 0.08 + 0.85 * np.exp(-((xs - dA) / 0.075) ** 2) + 0.12 * np.exp(-((xs - 0.2) / 0.06) ** 2) + 0.04 * np.sin(xs * 37)
curve = np.clip(curve, 0.02, None) / curve.max()
X = lambda v: PX0 + 0.05 + v * (PX1 - PX0 - 0.1); Y = lambda v: PY0 + 0.03 + v * (PY1 - PY0 - 0.2)
ax.plot(X(xs), Y(curve), color=INK, lw=0.7, zorder=3)
for d, who, txt in ((dA, 'A', 'face A: strong, sound from A'), (dB, 'B', 'face B: weak')):
    ax.plot([X(d), X(d)], [PY0, Y(1.08)], color=PC[who], lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.text(X(d), Y(1.12), f'$\\delta_{{{who}}}$', color=PC[who], ha='center', va='bottom', fontsize=FS)
    for o in (-0.025, 0, 0.025):
        v = np.interp(d + o, xs, curve); ax.add_patch(Circle((X(d + o), Y(v)), 0.022, fc=PC[who], ec='white', lw=0.3, zorder=5))
label(X(dA) + 0.17, Y(0.8), 'A: strong', color=PC['A'], ha='left')
label(X(dB) + 0.06, Y(0.32), 'B: weak', color=PC['B'], ha='left')
label(0.12, BB + 0.0 + 0.09, '$\\mathbf{g}_{t,i}$ = curve at $\\delta_{t,i}-1,\\,\\delta_{t,i},\\,\\delta_{t,i}+1$, plus a validity flag', ha='left', color=INK)

# =============== (c) causal attention over the past 6 s ===============
CL = 2.2
rbox(CL, BB, FW - 0.02 - CL, BT - BB, PER, r=0.06, z=0)
ax.text(CL + 0.08, BT - 0.1, '(c) Causal attention over the past 6 s', fontsize=FST, fontweight='bold', va='center')
cols = ['$t{-}30$', '...', '$t{-}2$', '$t{-}1$', '$t$', '$t{+}1$']
rows = [('audio', '$a$'), ('speech', '$s$'), ('face', '$f_1$'), ('face', '$f_2$'), ('face', '$f_3$')]
GX0, GDX, GY0, GDY, S = CL + 0.42, 0.27, BT - 0.42, 0.2, 0.13
present = {2: [1, 1, 1, 1, 1, 1], 3: [1, 1, 0, 1, 1, 1], 4: [0, 0, 0, 1, 1, 1]}   # f2 leaves the view at t-2, f3 appears at t-1
xc = lambda j: GX0 + j * GDX; yc = lambda i: GY0 - i * GDY
# attended region t-30 .. t
rbox(xc(0) - 0.12, yc(4) - 0.12, xc(4) - xc(0) + 0.24, yc(0) - yc(4) + 0.24, '#DCE6F3', r=0.03, z=1)
rbox(xc(4) - 0.1, yc(4) - 0.1, 0.2, yc(0) - yc(4) + 0.2, 'none', ec='#4F86B8', lw=0.8, r=0.03, z=5)
for j, c in enumerate(cols):
    ax.text(xc(j), yc(0) + 0.19, c, ha='center', va='center', fontsize=FSS, color=INK if j == 4 else MUTE)
for i, (k, t) in enumerate(rows):
    ax.text(GX0 - 0.2, yc(i), t, ha='right', va='center', fontsize=FS)
    for j in range(len(cols)):
        if j == 1:
            ax.text(xc(j), yc(i), '...', ha='center', va='center', fontsize=FSS, color=MUTE); continue
        on = present.get(i, [1] * 6)[j]
        if j == 5: rbox(xc(j) - S / 2, yc(i) - S / 2, S, S, 'white', ec=EDGE, lw=0.5, r=0.018, z=3, ls=(0, (2, 1.2))); continue
        if on: tok(xc(j), yc(i), k, s=S)
        else: rbox(xc(j) - S / 2, yc(i) - S / 2, S, S, 'none', ec=EDGE, lw=0.5, r=0.018, z=3, ls=(0, (2, 1.2)))
# track embedding: same face track across windows
for i in (2, 3, 4):
    js = [j for j in (0, 2, 3, 4) if present[i][j]]
    for j0, j1 in zip(js[:-1], js[1:]):
        ax.plot([xc(j0) + S / 2, xc(j1) - S / 2], [yc(i), yc(i)], color=TOK['face'], lw=0.7, zorder=2)
ax.text(xc(5), yc(4) - 0.2, 'not used', ha='center', va='center', fontsize=FSS - 0.4, color=MUTE)
ax.text(xc(2), yc(4) - 0.2, 'dashed: face not visible', ha='center', va='center', fontsize=FSS - 0.4, color=MUTE)
TX = CL + 0.1; TY = yc(4) - 0.42
for k, t in enumerate(['window $t$ attends to every token of windows $t{-}30 \\ldots t$',
                       '2 layers, 4 heads, FFN 768; bias per window distance',
                       'type embedding; track embedding links one face over time']):
    ax.text(TX, TY - k * 0.15, t, fontsize=FSS, va='center', color=INK if k == 0 else MUTE)
# heads
HX = xc(5) + 0.25; YM = (yc(2) + yc(3)) / 2
for y, t in ((YM + 0.2, '$p^{\\mathrm{face}}_{t,i}$ = MLP$([\\hat f_i, \\hat a, \\hat s])$'),
             (YM - 0.08, '$p^{\\mathrm{wear}}_t, p^{\\mathrm{off}}_t, p^{\\mathrm{sp}}_t$'),
             (YM - 0.25, '= linear$([\\hat a$, mean $\\hat f])$')):
    ax.text(HX, y, t, fontsize=FSS, va='center')
arr((xc(4) + 0.1, YM), (HX - 0.05, YM))

fig.savefig(f'{H}/perception.pdf'); fig.savefig(f'{H}/perception.png', dpi=400)
print('saved')
