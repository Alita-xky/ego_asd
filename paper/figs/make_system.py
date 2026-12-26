"""Fig. 2 system overview (12-26, v2): inputs -> frozen features -> causal perception model (avsl.stream, C2L) -> speaker
memory (avsl.memory: link / update / name / merge / locate + fallback) -> output (who + where).
Checked against code 12-26: stream.py = per-window attention over [audio, speech, faces] + causal attention over the past
NP = 30 windows (6 s), four outputs (face / wearer / off-screen / anyone speaks), --lage 1 = per-face binaural evidence (GCC
energy at the lag each face's box implies); memory.py defaults merge = fallback = voice-only rows = 1; a row's direction
= last azimuth theta and the wearer's yaw psi at that time.
One consistent example = teaser moment (d), EC_S02_R1 frame 1634: B and C visible and silent, A speaks off-screen; the
output bars, the highlighted memory row and the output view all show that moment (our estimate for A: 76 deg right).
Every element carries information: no decorative arrows. The waveform glyphs are drawings, not data.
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
INK, MUTE, LINE, BUS, EDGE = '#262A30', '#7A818B', '#5F6670', '#B5BBC3', '#C9CED6'
FEA, PER, MEM = '#F3F4F6', '#EDF3FA', '#F7F3EC'
ACC = '#C2571A'                                    # accent: the per-face binaural evidence
PC = {'A': '#E4743A', 'B': '#3A78D4', 'C': '#2A9D68'}; WEAR = '#8A5CC2'
TOK = {'audio': '#8C9BB0', 'speech': '#5AA9A3', 'face': '#E9A66A'}
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 6.5, 'text.color': INK, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Helvetica', 'mathtext.it': 'Helvetica:italic'})
FW, FH = 7.0, 2.42
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')
YF, YI, YS = 1.6, 1.06, 0.62                        # rows: faces, binaural features, speech
BOT, TOP = 0.32, 2.07                               # containers
TY = TOP - 0.11                                     # titles, inside the containers


def rbox(x, y, w, h, fc, ec='none', lw=0.7, r=0.05, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))


def arr(p, q, rad=0.0, col=LINE, lw=0.7, z=3, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>,head_length=2.4,head_width=1.5',
                                 color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0, linestyle=ls))


def wave(x, y, w, amp, seed, col=INK, lw=0.6):
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, 140)
    env = 0.25 + 0.75 * np.abs(np.sin(np.pi * t * 2.3 + seed))
    ax.plot(x + t * w, y + amp * env * rng.uniform(-1, 1, t.size), color=col, lw=lw, zorder=3)


def snow(x, y, r, col='#4F86B8', lw=0.6):
    for k in range(3):                                     # three spokes with a small V near each end
        a = np.radians(90 + 60 * k); dx, dy = r * np.cos(a), r * np.sin(a)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=col, lw=lw, zorder=6, solid_capstyle='round')
        for sgn in (1, -1):
            ex, ey = x + sgn * dx * 0.62, y + sgn * dy * 0.62
            for b in (35, -35):
                bb = a + np.radians(b) + (0 if sgn > 0 else np.pi)
                ax.plot([ex, ex + 0.38 * r * np.cos(bb)], [ey, ey + 0.38 * r * np.sin(bb)], color=col, lw=lw * 0.85, zorder=6, solid_capstyle='round')


def title(x, t): ax.text(x, TY, t, fontsize=6.8, fontweight='bold', va='center')


# ---------------- input ----------------
title(0.06, 'Input')
im = Image.open(f'{H}/teaser_data/001634.jpg'); W0, H0 = im.size
VX, VW = 0.06, 0.84; VH = VW * H0 / W0; VY = YF - VH / 2 + 0.02
ax.imshow(im, extent=(VX, VX + VW, VY, VY + VH), zorder=2)
row = {r['k']: r for r in json.load(open(f'{H}/teaser_data/EC_S02_R1_7820.json'))['rows']}[5 * 1634]
for cid, b in zip(row['cid'], row['box']):
    if cid >= 0:
        ax.add_patch(Rectangle((VX + b[0] * VW, VY + (1 - b[3]) * VH), (b[2] - b[0]) * VW, (b[3] - b[1]) * VH, fill=False, ec=TOK['face'], lw=0.8, zorder=3))
ax.text(VX + VW / 2, VY - 0.05, 'video (faces detected)', ha='center', va='top', fontsize=5.8, color=MUTE)
for i, (lab, yy) in enumerate([('L', 0.98), ('R', 0.76)]):
    ax.text(0.06, yy, lab, fontsize=5.6, color=MUTE, va='center')
    wave(0.17, yy, 0.73, 0.065, i + 3)
ax.text(0.48, 0.6, 'binaural audio', ha='center', va='top', fontsize=5.8, color=MUTE)

# ---------------- frozen features ----------------
EX, EW, EH = 1.04, 0.78, 0.3
rbox(EX - 0.06, BOT, EW + 0.12, TOP - BOT, FEA, r=0.07, z=0)
title(EX, 'Features'); snow(EX + 0.5, TY, 0.05)
for yc, t1, t2 in [(YF, 'lip features', 'DOLPHIN'), (YI, 'binaural features', 'GCC-PHAT'), (YS, 'speech features', 'causal Whisper')]:
    rbox(EX, yc - EH / 2, EW, EH, 'white', ec=EDGE, lw=0.6)
    ax.text(EX + EW / 2, yc + 0.045, t1, ha='center', va='center', fontsize=6.3)
    ax.text(EX + EW / 2, yc - 0.075, t2, ha='center', va='center', fontsize=5.5, color=MUTE)
arr((VX + VW + 0.03, YF), (EX - 0.02, YF))
arr((0.93, 0.9), (EX - 0.02, YI)); arr((0.93, 0.82), (EX - 0.02, YS))

# ---------------- causal perception model ----------------
PX, PW = 2.0, 2.7
rbox(PX, BOT, PW, TOP - BOT, PER, r=0.07, z=0)
title(PX + 0.08, 'Causal perception model')
TS, TG = 0.11, 0.035
FX = PX + 0.63
for i in range(3): rbox(FX + i * (TS + TG), YF - TS / 2, TS, TS, TOK['face'], r=0.02, z=3)
rbox(FX + (TS + TG), YI - TS / 2, TS, TS, TOK['audio'], r=0.02, z=3)
rbox(FX + (TS + TG), YS - TS / 2, TS, TS, TOK['speech'], r=0.02, z=3)
tc = FX + 1.5 * (TS + TG) - TG / 2
ax.text(tc, YF + 0.09, 'face tokens', ha='center', va='bottom', fontsize=5.5, color=MUTE)
ax.text(tc, YI - 0.09, 'audio token', ha='center', va='top', fontsize=5.5, color=MUTE)
ax.text(tc, YS - 0.09, 'speech token', ha='center', va='top', fontsize=5.5, color=MUTE)
arr((EX + EW + 0.02, YF), (FX - 0.02, YF)); arr((EX + EW + 0.02, YI), (FX + (TS + TG) - 0.02, YI)); arr((EX + EW + 0.02, YS), (FX + (TS + TG) - 0.02, YS))
# per-face binaural evidence: face box -> expected ITD, read off GCC-PHAT, added to that face's token
EVX, EVW, EVH = PX + 0.08, 0.52, 0.29; EVY = (YF + YI) / 2 - EVH / 2 - 0.035
rbox(EVX, EVY, EVW, EVH, 'white', ec=ACC, lw=0.9, z=2)
for k_, t_ in enumerate(['per-face', 'binaural', 'evidence']):
    ax.text(EVX + EVW / 2 + 0.03, EVY + EVH / 2 + 0.075 - k_ * 0.075, t_, ha='center', va='center', fontsize=5.7, color=ACC)
ex_ = EVX + 0.07
arr((ex_, YI + 0.01), (ex_, EVY - 0.01))                                                   # GCC-PHAT -> evidence
arr((ex_, YF - 0.01), (ex_, EVY + EVH + 0.01), ls=(0, (2, 1.5)))                           # face box -> evidence
ax.text(ex_ + 0.03, (YF + EVY + EVH) / 2 + 0.005, 'box', fontsize=5.2, color=MUTE, va='center')
ax.text((EX + EW + FX) / 2 + 0.12, YF + 0.03, 'lip + box', ha='center', va='bottom', fontsize=5.2, color=MUTE)   # the face token gets lips + box too
arr((EVX + EVW + 0.01, EVY + EVH / 2), (FX + (TS + TG) + TS / 2, YF - TS / 2 - 0.02), rad=0.25, col=ACC)
# per-window attention
AX_, AW = FX + 3 * (TS + TG) + 0.07, 0.22
rbox(AX_, YS - 0.19, AW, YF - YS + 0.38, 'white', ec='#9DB4D3', lw=0.7, z=2)
ax.text(AX_ + AW / 2, (YF + YS) / 2, 'per-window attention', rotation=90, ha='center', va='center', fontsize=5.9)
arr((FX + 3 * (TS + TG) - TG + 0.02, YF), (AX_ - 0.02, YF), lw=0.6)
for y in (YI, YS): arr((FX + 2 * (TS + TG) - TG + 0.02, y), (AX_ - 0.02, y), lw=0.6)
# causal temporal attention over the past 6 s
CX, CW, CY, CH = AX_ + AW + 0.1, 0.6, YI - 0.3, 0.6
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
ax.text(CX + CW / 2, CY + 0.08, 'past 6 s', ha='center', va='center', fontsize=5.4, color=MUTE)
arr((AX_ + AW + 0.02, YI), (CX - 0.02, YI))
# four outputs (values = the example moment: only off-screen speech)
OX = CX + CW + 0.13
for j, (lab, c, v) in enumerate([(r'$p^{\mathrm{face}}_i$', TOK['face'], 0.03), (r'$p^{\mathrm{wear}}$', WEAR, 0.03),
                                 (r'$p^{\mathrm{off}}$', MUTE, 0.98), (r'$p^{\mathrm{sp}}$', '#6C7A8C', 0.99)]):
    y = YI + 0.33 - j * 0.22
    ax.add_patch(Rectangle((OX, y - 0.028), 0.2, 0.056, fc='white', ec=EDGE, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((OX, y - 0.028), 0.2 * v, 0.056, fc=c, ec='none', zorder=4))
    ax.text(OX + 0.23, y, lab, fontsize=6.2, va='center', ha='left')
ax.plot([OX - 0.06] * 2, [YI + 0.37, YI - 0.37], color=EDGE, lw=0.6, zorder=2)
arr((CX + CW + 0.02, YI), (OX - 0.065, YI))

# ---------------- speaker memory ----------------
MX, MW = 4.8, 1.4
rbox(MX, BOT, MW, TOP - BOT, MEM, r=0.07, z=0)
title(MX + 0.08, 'Speaker memory')
arr((PX + PW + 0.01, YI), (MX - 0.01, YI), lw=0.8)
cols = [MX + 0.12, MX + 0.42, MX + 0.76, MX + 1.12]
hy = TY - 0.2
for c, t in zip(cols[1:], ['face', 'voice', r'last $(\theta, \psi)$']):
    ax.text(c, hy, t, ha='center', va='center', fontsize=5.6, color=MUTE)
rows = [('A', PC['A'], True), ('B', PC['B'], True), ('C', PC['C'], True), ('W', WEAR, False), ('U1', MUTE, False)]
RY = {}
for r_, (lab, c, seen) in enumerate(rows):
    y = hy - 0.2 - r_ * 0.18; RY[lab] = y
    hl = lab == 'A'                                 # the row named in this window
    ax.add_patch(FancyBboxPatch((MX + 0.06, y - 0.075), MW - 0.12, 0.15, boxstyle='round,pad=0,rounding_size=0.025',
                                fc='#FFF4EC' if hl else 'white', ec=PC['A'] if hl else 'none', lw=0.7, zorder=1))
    ax.text(cols[0], y, lab, ha='left', va='center', fontsize=6, color=c, fontweight='bold')
    if seen: ax.add_patch(Circle((cols[1], y), 0.042, fc=c, ec='none', alpha=0.85, zorder=3))
    else: ax.text(cols[1], y, '–', ha='center', va='center', fontsize=6, color=MUTE)
    wave(cols[2] - 0.13, y, 0.26, 0.033, r_ + 10, col=c, lw=0.5)
    ax.text(cols[3], y, r'$\theta, \psi$' if seen else '–', ha='center', va='center', fontsize=6, color=INK if seen else MUTE)
ax.text(MX + 0.12, RY['U1'] - 0.2, 'W: wearer   U1: heard, never seen', fontsize=5.3, color=MUTE, va='center')
# side inputs: face embedding + head yaw from the video (top), voice embedding from the audio (bottom)
BT, BB = 2.22, 0.15
ax.plot([VX + VW / 2, VX + VW / 2], [VY + VH + 0.02, BT], color=BUS, lw=0.6, zorder=0)
ax.plot([VX + VW / 2, MX + 1.15], [BT, BT], color=BUS, lw=0.6, zorder=0)
arr((MX + 1.15, BT), (MX + 1.15, TOP + 0.01), col=BUS, lw=0.6)
ax.text(3.0, BT + 0.03, r'face embedding (ArcFace), head yaw $\psi$ (from video)', ha='center', va='bottom', fontsize=5.6, color=MUTE)
ax.plot([0.48, 0.48], [0.5, BB], color=BUS, lw=0.6, zorder=0)
ax.plot([0.48, MX + 0.8], [BB, BB], color=BUS, lw=0.6, zorder=0)
arr((MX + 0.8, BB), (MX + 0.8, BOT - 0.01), col=BUS, lw=0.6)
ax.text(3.0, BB - 0.03, 'voice embedding (WavLM)', ha='center', va='top', fontsize=5.6, color=MUTE)

# ---------------- output ----------------
OUX = 6.26
title(OUX, 'Output at $t$')
oc = (6.6, RY['A'] - 0.02); R0 = 0.21
arr((MX + MW - 0.05, oc[1]), (oc[0] - 1.3 * R0 - 0.02, oc[1]), col=PC['A'], lw=0.8)       # the named row -> output
ax.add_patch(Wedge(oc, R0 * 1.3, 90 - 57, 90 + 60, fc='#DCE6F3', ec='none', zorder=1))
ax.add_patch(Arc(oc, 2.6 * R0, 2.6 * R0, theta1=-20, theta2=200, color=EDGE, lw=0.5, zorder=1))
th = -76; x_, y_ = oc[0] - R0 * np.sin(np.radians(th)), oc[1] + R0 * np.cos(np.radians(th))
ax.plot([oc[0], x_], [oc[1], y_], color=PC['A'], lw=0.6, ls=(0, (2, 1.4)), zorder=2)
ax.add_patch(Circle((x_, y_), 0.055, fc=PC['A'], ec='white', lw=0.5, zorder=4))
ax.text(x_, y_ - 0.003, 'A', fontsize=5, color='white', ha='center', va='center', fontweight='bold', zorder=5)
ax.add_patch(Circle(oc, 0.045, fc='white', ec=INK, lw=0.6, zorder=4))
ax.add_patch(Polygon([(oc[0], oc[1] + 0.085), (oc[0] - 0.02, oc[1] + 0.055), (oc[0] + 0.02, oc[1] + 0.055)], closed=True, fc=INK, ec='none', zorder=5))
ax.text(OUX + 0.02, oc[1] - 0.16, 'who: A (by voice)' + '\n' + r'where: $\theta - (\psi_t - \psi)$' + '\n' + '= 76° right' + '\n' + '(out of view)', ha='left', va='top', fontsize=5.5, color=INK, linespacing=1.45)

for ext in ('pdf', 'png'): fig.savefig(f'{H}/system.{ext}', dpi=400)
print('saved', f'{H}/system.pdf')
