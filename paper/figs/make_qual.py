"""Qualitative figure (Sec. 4.5): one real EasyCom test stretch (EC_S02_R0, 20 s), four moments on top, then the azimuth
of every speaking person over time for ground truth, TalkNet, DiariZen + TalkNet and ours (head-centred, left = up,
shaded band = camera view; filled = in view, open = out of view; colour = person, grey = an identity matched to nobody
in this stretch). Same session and colours as the teaser (EasyCom participant ids 7 / 3 / 5 = A / B / C).
Data: qual_data/EC_S02_R0_9250/data.json (m3 work/teaser/qual_dump.py; picked by work/teaser/qual_pick.py: off-screen
windows that ours names and locates within 20 deg but DiariZen + TalkNet does not), frames = m3 ec/frames5 at 1 fps.
Rows: TalkNet = ASDOt_talknet_ft_m3, DiariZen + TalkNet = std_dzt_talknet_ft_m3, ours = C2Lc_on (the Table 1 rows).
Prediction ids -> ground-truth people: the majority over the whole recording within 20 deg (qual_dump.py).
记什么: qual.pdf / qual.png.  怎么用: ~/ego_asd/.venv/bin/python make_qual.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/qual_data/EC_S02_R0_9250'
INK, MUTE, GRID = '#262A30', '#8A9099', '#E3E6EA'
VIEW_RGB = (0.80, 0.87, 0.96)
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 7, 'text.color': INK, 'axes.edgecolor': MUTE,
                     'xtick.color': MUTE, 'ytick.color': MUTE, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'pdf.fonttype': 42})
d = json.load(open(f'{DD}/data.json')); K0 = d['k0']; T1 = 20.0
rows = [r for r in d['rows'] if (r['k'] - K0) / 25 < T1]
cal = json.load(open(f'{H}/teaser_data/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
PEOPLE = {7: ('A', '#E4743A'), 3: ('B', '#3A78D4'), 5: ('C', '#2A9D68')}
GREY = '#A7ADB5'
MOMENTS = [(1, '(a)', 'A speaks out of view'), (4, '(b)', 'The wearer turns; A in view'),
           (8, '(c)', 'B speaks out of view'), (14, '(d)', 'The wearer turns; B in view')]
METHODS = [('gt', 'Ground\ntruth'), ('tn', 'TalkNet'), ('dzt', 'DiariZen\n+ TalkNet'), ('ours', 'Ours')]
az2px = lambda az: cal['cx'] + cal['f'] * np.tan(np.radians((az - cal['b']) / cal['a']))

# ---------------- layout (inches) ----------------
FW, LEFT, RIGHT, GAP = 7.0, 0.86, 0.06, 0.07
TL = 0.04; TW = (FW - TL - RIGHT - 3 * GAP) / 4; TH = TW * 9 / 16; CAPH = 0.15
SH, SG, XLH, LEGH = 0.40, 0.05, 0.27, 0.16
FH = CAPH + TH + 0.12 + 4 * SH + 3 * SG + XLH + LEGH
fig = plt.figure(figsize=(FW, FH))
ax_ = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])

# ---------------- four moments ----------------
ty = FH - CAPH - TH
byt = {round((r['k'] - K0) / 25, 2): r for r in rows}
for j, (t, tag, cap) in enumerate(MOMENTS):
    x = TL + j * (TW + GAP); a = ax_(x, ty, TW, TH); r = byt[float(t)]
    im = Image.open(f'{DD}/{(r["k"] // 5):06d}.jpg'); W, Hh = im.size; a.imshow(im, extent=(0, W, Hh, 0)); a.set_axis_off()
    for g in r['gt']:
        if g[1] is None or g[0] not in PEOPLE: continue
        nm, c = PEOPLE[g[0]]
        if g[3] == 1:                                   # label on the detected face of this person when there is one
            fa = [e[1] for mm in ('ours', 'tn') for e in r[mm] if e[2] == 'face' and d['map'][mm].get(e[0]) == g[0]]
            px = az2px(fa[0] if fa else g[1]) / cal['width'] * W
            a.text(px, 0.10 * Hh, nm, ha='center', va='top', color='white', fontsize=7, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.18', fc=c, ec='none'))
        else:
            left = g[1] > 0; xe = 0.035 * W if left else 0.965 * W
            a.annotate('', xy=(0.005 * W if left else 0.995 * W, 0.5 * Hh), xytext=(0.13 * W if left else 0.87 * W, 0.5 * Hh),
                       arrowprops=dict(arrowstyle='-|>', color=c, lw=1.6, mutation_scale=8))
            a.text(0.07 * W if left else 0.93 * W, 0.40 * Hh, nm, ha='center', va='bottom', color='white', fontsize=7, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.18', fc=c, ec='none'))
    fig.text((x + 0.0) / FW, (ty + TH + 0.035) / FH, f'{tag} {cap}', ha='left', va='bottom', fontsize=7)

# ---------------- azimuth strips ----------------
y0 = LEGH + XLH
strips = []
for m_i, (m, label) in enumerate(METHODS):
    y = y0 + (3 - m_i) * (SH + SG); a = ax_(LEFT, y, FW - LEFT - RIGHT, SH); strips.append(a)
    a.axhspan(FOV_R, FOV_L, color=VIEW_RGB, lw=0, zorder=0)
    for t, tag, _ in MOMENTS: a.axvline(t, color=MUTE, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for r in rows:
        t = (r['k'] - K0) / 25
        for e in r[m]:
            if m == 'gt':
                if e[1] is None: continue
                c = PEOPLE.get(e[0], ('?', GREY))[1]; inview = e[3] == 1
            else:
                p = d['map'][m].get(e[0]); c = PEOPLE[p][1] if p in PEOPLE else GREY; inview = e[2] == 'face'
            az = (e[1] + 180) % 360 - 180
            a.scatter(t, az, s=9, marker='o', facecolor=c if inview else 'white', edgecolor=c, lw=0.8, zorder=3)
    a.set_xlim(-0.3, T1 - 0.2); a.set_ylim(-185, 185); a.set_yticks([-90, 0, 90]); a.set_yticklabels(['−90°', '0°', '90°'], fontsize=5.5)
    a.tick_params(axis='both', length=2, width=0.5, pad=1.5)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    for s in ('left', 'bottom'): a.spines[s].set_linewidth(0.5)
    if m_i < 3: a.set_xticklabels([])
    a.text(-0.40 / (FW - LEFT - RIGHT), 0.5, label, transform=a.transAxes, ha='right', va='center', fontsize=7, linespacing=1.0)
    if m_i == 0:
        for t, tag, _ in MOMENTS: a.text(t, 192, tag, ha='center', va='bottom', fontsize=6.5, color=INK)
strips[-1].set_xlabel('Time (s)', labelpad=1.5)

# ---------------- legend ----------------
lx = LEFT; ly = 0.06
def item(x, txt, draw):
    a = ax_(x, ly - 0.01, 0.12, 0.12); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_axis_off(); draw(a)
    fig.text((x + 0.14) / FW, (ly + 0.05) / FH, txt, ha='left', va='center', fontsize=6.5)
item(lx, 'in view', lambda a: a.scatter(.5, .5, s=12, facecolor=INK, edgecolor=INK))
item(lx + 0.62, 'out of view', lambda a: a.scatter(.5, .5, s=12, facecolor='white', edgecolor=INK, lw=0.8))
item(lx + 1.42, 'camera view', lambda a: a.add_patch(FancyBboxPatch((.1, .25), .8, .5, boxstyle='square,pad=0', fc=VIEW_RGB, ec='none')))
xx = lx + 2.32
for pid, (nm, c) in PEOPLE.items():
    item(xx, nm, lambda a, c=c: a.scatter(.5, .5, s=12, facecolor=c, edgecolor=c)); xx += 0.36
item(xx, 'unmatched identity', lambda a: a.scatter(.5, .5, s=12, facecolor=GREY, edgecolor=GREY))
fig.text((FW - RIGHT) / FW, (ly + 0.05) / FH, 'Azimuth: left is positive', ha='right', va='center', fontsize=6.5, color=MUTE)

fig.savefig(f'{H}/qual.pdf'); fig.savefig(f'{H}/qual.png', dpi=220)
print('saved', FW, round(FH, 2))
