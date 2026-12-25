"""Teaser figure (Fig. 1, landscape, minimal): one real EasyCom test stretch (EC_S02_R1), four moments (a)-(d).

Row 1: the camera frame (speaking face boxed in the person's colour; other faces only a small grey letter).
Row 2: a head-centred top view of our online output (forward = up, camera view shaded): speaking people = filled
discs at OUR estimated direction; silent people = grey rings at their true direction (room direction from ground
truth + head yaw); the wearer in the centre, filled when our wearer output fires.
Room direction of a person = median over the stretch of (ground-truth head-relative direction + head yaw).
Face letters in the frames = the person whose true direction is nearest to the box direction.
Data: teaser_data/EC_S02_R1_7820.json (m3 work/teaser/dump.py), teaser_data/box2az.json, frames ec/frames5/EC_S02_R1/*.jpg.
NOTE 12-25: 'ours' = C2L_on (before the 0.64 s look-ahead fix); re-dump from C2Lc_on and re-render for the paper.
怎么用: ~/ego_asd/.venv/bin/python paper/figs/make_teaser.py  -> paper/figs/teaser.pdf / teaser.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge, Circle, Arc, Polygon
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/teaser_data'
INK, MUTE, RING, VIEW = '#2A2A2A', '#9A9A9A', '#C8C8C8', '#E8EFF7'
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 7, 'text.color': INK, 'pdf.fonttype': 42})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
PEOPLE = {7: ('A', '#E07A3F'), 3: ('B', '#3B7DD8'), 5: ('C', '#2E9E6A')}
WEAR = '#8B5FBF'
OURS2GT = {'299': 7, '156': 3, '251': 5}          # our ids -> GT ids (majority over the whole recording, work/teaser/pick2.py)
MOMENTS = [(1584, '(a) The wearer and C speak'), (1594, '(b) A speaks'), (1619, '(c) The wearer turns; B speaks'), (1634, '(d) A speaks out of view')]
byk = {r['k']: r for r in rows}
box_az = lambda b: cal['a'] * np.degrees(np.arctan(((b[0] + b[2]) / 2 * cal['width'] - cal['cx']) / cal['f'])) + cal['b']
world = {}
for r in rows:
    for g in r['gt']:
        if g[1] is not None and r['yaw'] is not None: world.setdefault(g[0], []).append(g[1] + r['yaw'])
world = {p: float(np.median(v)) for p, v in world.items()}

FW, FH = 7.0, 2.2
fig = plt.figure(figsize=(FW, FH))
ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
X0, CW, GAP = 0.3, 1.6, 0.09
TOP = FH - 0.04; FHt = CW * 9 / 16; FY = TOP - 0.17 - FHt
RH = FY - 0.06 - 0.02; RY = 0.02


def pos(th, r):                                    # th: head-relative degrees, 0 = forward (up), positive = left
    return -r * np.sin(np.radians(th)), r * np.cos(np.radians(th))


fig.text(0.12 / FW, (FY + FHt / 2) / FH, 'camera', rotation=90, ha='center', va='center', fontsize=6.5, color=MUTE)
fig.text(0.12 / FW, (RY + RH / 2) / FH, 'our output (top view)', rotation=90, ha='center', va='center', fontsize=6.5, color=MUTE)
for c, (j, title) in enumerate(MOMENTS):
    x = X0 + c * (CW + GAP); r = byk[5 * j]; yaw = r['yaw']
    fig.text(x / FW, TOP / FH, title, ha='left', va='top', fontsize=7)
    # ---- frame ----
    a = ax_in(x, FY, CW, FHt); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    a.imshow(im); a.axis('off')
    speaking = {g[0] for g in r['gt']}
    for cid, b in zip(r['cid'], r['box']):
        if cid < 0: continue
        az = box_az(b); gid = min(world, key=lambda p: abs((world[p] - yaw - az + 180) % 360 - 180))
        lab, col = PEOPLE[gid]; on = gid in speaking
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        if on:
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.4))
            a.text((x0 + x1) / 2, y0 - 4, lab, color='white', fontsize=6.5, ha='center', va='bottom', bbox=dict(boxstyle='round,pad=0.18', fc=col, ec='none'))
        else:
            a.text((x0 + x1) / 2, y0 - 4, lab, color=INK, fontsize=6.5, ha='center', va='bottom', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.8))
    if any(g[3] == 0 for g in r['gt']):
        lab, col = PEOPLE[7]
        a.annotate('', xy=(W - 2, Hh * 0.46), xytext=(W * 0.87, Hh * 0.46), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.5, mutation_scale=8))
        a.text(W * 0.86, Hh * 0.46, lab, color='white', fontsize=6.5, ha='right', va='center', bbox=dict(boxstyle='round,pad=0.18', fc=col, ec='none'))
    # ---- top view of our output ----
    ax = ax_in(x, RY, CW, RH); ax.set_aspect('equal'); ax.axis('off')
    half = 0.5 * 1.53 * CW / RH; ax.set_xlim(-half, half); ax.set_ylim(-0.28, 1.25)
    ax.add_patch(Wedge((0, 0), 1.12, 90 + FOV_R, 90 + FOV_L, fc=VIEW, ec='none', zorder=0))
    ax.add_patch(Arc((0, 0), 2.24, 2.24, theta1=-12, theta2=192, color=RING, lw=0.6, zorder=0))
    ours = {OURS2GT.get(o[0]): o[1] for o in r['ours'] if OURS2GT.get(o[0]) is not None}
    for gid, (lab, col) in PEOPLE.items():
        if gid in ours:
            th = ours[gid]; px, py = pos(th, 0.84)
            outside = not (FOV_R < th < FOV_L)
            if outside: ax.plot([0, px * 0.82], [0, py * 0.82], color=col, lw=0.7, ls=(0, (2, 1.6)), zorder=1)
            ax.add_patch(Circle((px, py), 0.13, fc=col, ec='none', zorder=4))
            ax.text(px, py - 0.008, lab, fontsize=6.5, color='white', ha='center', va='center', zorder=5)
            if outside: ax.text(px + 0.12, py - 0.19, 'out of view', fontsize=6, color=col, ha='right', va='top')
        else:
            px, py = pos(world[gid] - yaw, 0.84)
            ax.add_patch(Circle((px, py), 0.12, fc='white', ec=RING, lw=0.8, zorder=4))
            ax.text(px, py - 0.008, lab, fontsize=6.2, color=MUTE, ha='center', va='center', zorder=5)
    wear_on = r['pw'] > 0.5
    ax.add_patch(Circle((0, 0), 0.12, fc=WEAR if wear_on else 'white', ec=WEAR if wear_on else INK, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(0, 0.215), (-0.045, 0.15), (0.045, 0.15)], closed=True, fc=WEAR if wear_on else INK, ec='none', zorder=5))
    ax.text(0, -0.16, 'wearer', fontsize=6, color=WEAR if wear_on else MUTE, ha='center', va='top')

for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
