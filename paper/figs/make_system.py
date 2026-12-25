"""Fig. 2 system overview (12-26): inputs -> frozen encoders -> causal perception model (avsl.stream, C2L) -> speaker memory
(avsl.memory: link / update / name / merge / locate + fallback) -> output (who + where).
Checked against code 12-26: stream.py = per-window attention over [audio, speech, faces] + causal attention over the past
NP = 30 windows (6 s), four outputs (face / wearer / off-screen / anyone speaks), --lage 1 = per-face ITD evidence;
memory.py defaults merge = fallback = voice-only rows = 1.
Left-to-right rows: faces (top), ITD map (middle), speech (bottom), so every arrow is short and none cross.
The waveform glyphs are drawings, not data. Frame + face boxes = teaser_data (EC_S02_R1 frame 1619).
怎么用: ~/ego_asd/.venv/bin/python paper/figs/make_system.py -> paper/figs/system.pdf / system.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge, Arc, Polygon, Rectangle
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
INK, MUTE, LINE, BUS = '#262A30', '#7A818B', '#5F6670', '#B5BBC3'
ENC, PER, MEM = '#ECEEF1', '#EAF1FA', '#F5F1EA'
ACC = '#C2571A'                                    # accent: the per-face ITD evidence
PC = {'A': '#E4743A', 'B': '#3A78D4', 'C': '#2A9D68'}; WEAR = '#8A5CC2'
TOK = {'audio': '#8C9BB0', 'speech': '#5AA9A3', 'face': '#E9A66A'}
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 6.5, 'text.color': INK, 'pdf.fonttype': 42})
FW, FH = 7.0, 2.62
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')
YF, YI, YS = 1.66, 1.08, 0.62                       # rows: faces, ITD map, speech
TT = 2.27                                           # section titles


def rbox(x, y, w, h, fc, ec='none', lw=0.8, r=0.05, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))


def arr(p, q, rad=0.0, col=LINE, lw=0.7, z=3, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>,head_length=2.4,head_width=1.5',
                                 color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0, linestyle=ls))


def wave(x, y, w, amp, seed, col=INK, lw=0.6):
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, 140)
    env = 0.25 + 0.75 * np.abs(np.sin(np.pi * t * 2.3 + seed))
    ax.plot(x + t * w, y + amp * env * rng.uniform(-1, 1, t.size), color=col, lw=lw, zorder=3)


def title(x, t): ax.text(x, TT, t, fontsize=7, fontweight='bold', va='center')


# ---------------- inputs ----------------
title(0.08, 'Input')
im = Image.open(f'{H}/teaser_data/001619.jpg'); W0, H0 = im.size
VX, VW = 0.06, 0.84; VH = VW * H0 / W0; VY = YF - VH / 2
ax.imshow(im, extent=(VX, VX + VW, VY, VY + VH), zorder=2)
row = {r['k']: r for r in json.load(open(f'{H}/teaser_data/EC_S02_R1_7820.json'))['rows']}[5 * 1619]
for cid, b in zip(row['cid'], row['box']):
    if cid >= 0:
        ax.add_patch(Rectangle((VX + b[0] * VW, VY + (1 - b[3]) * VH), (b[2] - b[0]) * VW, (b[3] - b[1]) * VH, fill=False, ec=TOK['face'], lw=0.8, zorder=3))
ax.text(VX + VW / 2, VY - 0.06, 'egocentric video', ha='center', va='top', fontsize=6.2, color=MUTE)
for i, (lab, yy) in enumerate([('L', 0.98), ('R', 0.74)]):
    ax.text(0.08, yy, lab, fontsize=5.8, color=MUTE, va='center')
    wave(0.18, yy, 0.72, 0.07, i + 3)
ax.text(0.48, 0.56, 'binaural audio', ha='center', va='top', fontsize=6.2, color=MUTE)

# ---------------- frozen encoders ----------------
EX, EW, EH = 1.02, 0.8, 0.3
title(EX, 'Frozen encoders')
for yc, t1, t2 in [(YF, 'lip features', 'DOLPHIN'), (YI, 'ITD map', 'GCC-PHAT'), (YS, 'speech features', 'causal Whisper')]:
    rbox(EX, yc - EH / 2, EW, EH, ENC)
    ax.text(EX + EW / 2, yc + 0.045, t1, ha='center', va='center', fontsize=6.4)
    ax.text(EX + EW / 2, yc - 0.075, t2, ha='center', va='center', fontsize=5.6, color=MUTE)
arr((VX + VW + 0.03, YF), (EX - 0.02, YF))
arr((0.93, 0.9), (EX - 0.02, YI)); arr((0.93, 0.8), (EX - 0.02, YS))

# ---------------- causal perception model ----------------
PX, PY, PW, PH = 1.94, 0.36, 2.66, 1.74
rbox(PX, PY, PW, PH, PER, r=0.07, z=0)
title(PX, 'Causal perception model')
TS, TG = 0.11, 0.035
FX = PX + 0.64                                      # token column (after the evidence box)
for i in range(3): rbox(FX + i * (TS + TG), YF - TS / 2, TS, TS, TOK['face'], r=0.02, z=3)
rbox(FX + (TS + TG), YI - TS / 2, TS, TS, TOK['audio'], r=0.02, z=3)
rbox(FX + (TS + TG), YS - TS / 2, TS, TS, TOK['speech'], r=0.02, z=3)
tc = FX + 1.5 * (TS + TG) - TG / 2
ax.text(tc, YF + 0.1, 'face tokens', ha='center', va='bottom', fontsize=5.6, color=MUTE)
ax.text(tc, YI - 0.1, 'audio token', ha='center', va='top', fontsize=5.6, color=MUTE)
ax.text(tc, YS - 0.1, 'speech token', ha='center', va='top', fontsize=5.6, color=MUTE)
arr((EX + EW + 0.02, YF), (FX - 0.02, YF)); arr((EX + EW + 0.02, YI), (FX + (TS + TG) - 0.02, YI)); arr((EX + EW + 0.02, YS), (FX + (TS + TG) - 0.02, YS))
# per-face ITD evidence, between the face row and the ITD row
EVX, EVW, EVH = PX + 0.07, 0.52, 0.26; EVY = (YF + YI) / 2 - EVH / 2
rbox(EVX, EVY, EVW, EVH, 'white', ec=ACC, lw=0.9, z=2)
ax.text(EVX + EVW / 2, EVY + EVH / 2 + 0.045, 'per-face', ha='center', va='center', fontsize=5.7, color=ACC)
ax.text(EVX + EVW / 2, EVY + EVH / 2 - 0.05, 'ITD evidence', ha='center', va='center', fontsize=5.7, color=ACC)
arr((EVX + 0.12, YI + 0.01), (EVX + 0.12, EVY - 0.01))                                        # ITD map row -> evidence
arr((EVX + 0.12, YF - 0.01), (EVX + 0.12, EVY + EVH + 0.01), ls=(0, (2, 1.5)))                # face boxes -> evidence
arr((EVX + EVW + 0.01, EVY + EVH / 2), (FX + 1 * (TS + TG) + TS / 2, YF - TS / 2 - 0.02), rad=0.25, col=ACC)
# per-window attention
AX_, AW = FX + 3 * (TS + TG) + 0.08, 0.22
rbox(AX_, YS - 0.2, AW, YF - YS + 0.4, 'white', ec='#9DB4D3', lw=0.7, z=2)
ax.text(AX_ + AW / 2, (YF + YS) / 2, 'per-window attention', rotation=90, ha='center', va='center', fontsize=6)
arr((FX + 3 * (TS + TG) - TG + 0.02, YF), (AX_ - 0.02, YF), lw=0.6)
for y in (YI, YS): arr((FX + 2 * (TS + TG) - TG + 0.02, y), (AX_ - 0.02, y), lw=0.6)
# causal temporal attention
CX, CW, CY, CH = AX_ + AW + 0.12, 0.56, YI - 0.3, 0.6
rbox(CX, CY, CW, CH, 'white', ec='#9DB4D3', lw=0.7, z=2)
NS, SW_ = 8, 0.045
x0 = CX + (CW - (NS * SW_ + (NS - 1) * 0.02)) / 2
for i in range(NS):
    rbox(x0 + i * (SW_ + 0.02), CY + CH - 0.27, SW_, 0.15, '#9DB4D3' if i == NS - 1 else '#D3DEEC', r=0.012, z=3)
cur = x0 + (NS - 1) * (SW_ + 0.02) + SW_ / 2
for i in (0, 3, 5):
    px = x0 + i * (SW_ + 0.02) + SW_ / 2
    arr((px, CY + CH - 0.11), (cur, CY + CH - 0.11), rad=-0.5, col='#7D93B2', lw=0.45)
ax.text(CX + CW / 2, CY + 0.19, 'causal attention', ha='center', va='center', fontsize=5.5)
ax.text(CX + CW / 2, CY + 0.08, 'past 6 s', ha='center', va='center', fontsize=5.6, color=MUTE)
arr((AX_ + AW + 0.02, YI), (CX - 0.02, YI))
# four outputs
OX = CX + CW + 0.17
ax.text(OX, YI + 0.47, 'P(speaking)', fontsize=5.9, va='center')
for j, (lab, c, v) in enumerate([('face $i$', TOK['face'], 0.75), ('wearer', WEAR, 0.15), ('off-screen', MUTE, 0.85), ('anyone', '#6C7A8C', 0.9)]):
    y = YI + 0.25 - j * 0.24
    ax.add_patch(Rectangle((OX, y - 0.03), 0.28, 0.06, fc='white', ec='#C9CDD3', lw=0.5, zorder=3))
    ax.add_patch(Rectangle((OX, y - 0.03), 0.28 * v, 0.06, fc=c, ec='none', zorder=4))
    ax.text(OX, y + 0.055, lab, fontsize=5.6, va='bottom', ha='left')
ax.plot([OX - 0.06] * 2, [YI + 0.31, YI - 0.5], color='#C9CDD3', lw=0.6, zorder=2)
arr((CX + CW + 0.02, YI), (OX - 0.065, YI))

# ---------------- speaker memory ----------------
MX, MY, MW, MH = 4.7, 0.36, 1.46, 1.74
rbox(MX, MY, MW, MH, MEM, r=0.07, z=0)
title(MX, 'Speaker memory')
arr((PX + PW + 0.01, YI), (MX - 0.01, YI), lw=0.8)
cols = [MX + 0.12, MX + 0.44, MX + 0.8, MX + 1.18]
hy = MY + MH - 0.13
for c, t in zip(cols[1:], ['face', 'voice', 'last dir.']):
    ax.text(c, hy, t, ha='center', va='center', fontsize=5.8, color=MUTE)
rows = [('A', PC['A'], True), ('B', PC['B'], True), ('C', PC['C'], True), ('W', WEAR, False), ('U1', MUTE, False)]
for r_, (lab, c, seen) in enumerate(rows):
    y = hy - 0.2 - r_ * 0.185
    ax.add_patch(Rectangle((MX + 0.06, y - 0.08), MW - 0.12, 0.16, fc='white' if r_ % 2 == 0 else '#FBF9F5', ec='none', zorder=1))
    ax.text(cols[0], y, lab, ha='left', va='center', fontsize=6, color=c, fontweight='bold')
    if seen: ax.add_patch(Circle((cols[1], y), 0.045, fc=c, ec='none', alpha=0.85, zorder=3))
    else: ax.text(cols[1], y, '–', ha='center', va='center', fontsize=6, color=MUTE)
    wave(cols[2] - 0.13, y, 0.26, 0.035, r_ + 10, col=c, lw=0.5)
    ax.text(cols[3], y, 'θ, ψ' if seen else '–', ha='center', va='center', fontsize=5.8 if seen else 6, color=INK if seen else MUTE)
ax.text(MX + 0.12, MY + 0.36, 'W = wearer, U1 = heard but never seen', fontsize=5.3, color=MUTE, va='center')
ax.text(MX + 0.12, MY + 0.18, 'link · update · name · merge · locate', fontsize=5.7, va='center')
# side inputs: face embedding + head yaw from the video (top), voice embedding from the audio (bottom)
BT, BB = 2.44, 0.16
ax.plot([VX + VW / 2, VX + VW / 2], [VY + VH + 0.02, BT], color=BUS, lw=0.6, zorder=0)
ax.plot([VX + VW / 2, MX + 1.15], [BT, BT], color=BUS, lw=0.6, zorder=0)
arr((MX + 1.15, BT), (MX + 1.15, MY + MH + 0.01), col=BUS, lw=0.6)
ax.text(3.0, BT + 0.03, 'face embedding (ArcFace), head yaw (from video)', ha='center', va='bottom', fontsize=5.7, color=MUTE)
ax.plot([0.48, 0.48], [0.46, BB], color=BUS, lw=0.6, zorder=0)
ax.plot([0.48, MX + 0.95], [BB, BB], color=BUS, lw=0.6, zorder=0)
arr((MX + 0.95, BB), (MX + 0.95, MY - 0.01), col=BUS, lw=0.6)
ax.text(3.0, BB - 0.03, 'voice embedding (WavLM)', ha='center', va='top', fontsize=5.7, color=MUTE)

# ---------------- output ----------------
OUX = 6.28
title(OUX, 'Output at t')
arr((MX + MW + 0.01, YI), (OUX + 0.04, YI), lw=0.8)
oc = (6.6, YI - 0.06); R0 = 0.24
ax.add_patch(Wedge(oc, R0 * 1.3, 90 - 57, 90 + 60, fc='#DCE6F3', ec='none', zorder=1))
ax.add_patch(Arc(oc, 2.6 * R0, 2.6 * R0, theta1=-20, theta2=200, color='#C9CDD3', lw=0.5, zorder=1))
def opos(th, r): return oc[0] - r * np.sin(np.radians(th)), oc[1] + r * np.cos(np.radians(th))
for lab, th, on in [('A', -76, True), ('B', 21, False), ('C', -20, False)]:
    x_, y_ = opos(th, R0)
    if on:
        ax.plot([oc[0], x_], [oc[1], y_], color=PC[lab], lw=0.6, ls=(0, (2, 1.4)), zorder=2)
        ax.add_patch(Circle((x_, y_), 0.055, fc=PC[lab], ec='white', lw=0.5, zorder=4))
        ax.text(x_, y_ - 0.003, lab, fontsize=5, color='white', ha='center', va='center', fontweight='bold', zorder=5)
    else:
        ax.add_patch(Circle((x_, y_), 0.05, fc='white', ec='#C9CDD3', lw=0.5, zorder=4))
        ax.text(x_, y_ - 0.003, lab, fontsize=4.8, color=MUTE, ha='center', va='center', zorder=5)
ax.add_patch(Circle(oc, 0.045, fc='white', ec=INK, lw=0.6, zorder=4))
ax.add_patch(Polygon([(oc[0], oc[1] + 0.085), (oc[0] - 0.02, oc[1] + 0.055), (oc[0] + 0.02, oc[1] + 0.055)], closed=True, fc=INK, ec='none', zorder=5))
ax.text(OUX + 0.02, oc[1] - 0.2, 'who: A\nwhere: 76° right\n(out of view)', ha='left', va='top', fontsize=5.8, color=INK, linespacing=1.35)

for ext in ('pdf', 'png'): fig.savefig(f'{H}/system.{ext}', dpi=400)
print('saved', f'{H}/system.pdf')
