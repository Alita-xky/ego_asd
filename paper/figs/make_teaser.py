"""Teaser figure (Fig. 1, landscape): one real EasyCom test stretch (EC_S02_R1), four moments (a)-(d), one card per moment.

Top of each card: the camera frame (speaking face boxed in the person's colour; other faces only a small letter).
Bottom: a head-centred top view of our online output (forward = up, camera view shaded): speaking people = filled
discs at OUR estimated direction with a ray from the wearer; silent people = grey rings at their true direction (room
direction from ground truth + head yaw); the wearer in the centre, filled when our wearer output fires; in (c) a curved
arrow shows the head turn since (b) (yaw 9.8 -> 68.3 deg, a left turn).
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
from matplotlib.patches import Wedge, Circle, Arc, Polygon, FancyBboxPatch, FancyArrowPatch
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/teaser_data'
INK, MUTE, RING, CARD = '#262A30', '#8A9099', '#C9CDD3', '#F3F5F8'
VIEW_RGB = np.array([0.80, 0.87, 0.96])
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 7, 'text.color': INK, 'pdf.fonttype': 42})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
PEOPLE = {7: ('A', '#E4743A'), 3: ('B', '#3A78D4'), 5: ('C', '#2A9D68')}
WEAR = '#8A5CC2'
OURS2GT = {'299': 7, '156': 3, '251': 5}          # our ids -> GT ids (majority over the whole recording, work/teaser/pick2.py)
MOMENTS = [(1584, '(a)', 'The wearer and C speak'), (1594, '(b)', 'A speaks'),
           (1619, '(c)', 'The wearer turns; B speaks'), (1634, '(d)', 'A speaks out of view')]
TURN = 1619                                        # moment that gets the head-turn arrow
byk = {r['k']: r for r in rows}
box_az = lambda b: cal['a'] * np.degrees(np.arctan(((b[0] + b[2]) / 2 * cal['width'] - cal['cx']) / cal['f'])) + cal['b']
world = {}
for r in rows:
    for g in r['gt']:
        if g[1] is not None and r['yaw'] is not None: world.setdefault(g[0], []).append(g[1] + r['yaw'])
world = {p: float(np.median(v)) for p, v in world.items()}

# ---------------- layout (inches) ----------------
FW, LEFT, GAP, PAD = 7.0, 0.27, 0.07, 0.05
CARDW = (FW - LEFT - 0.03 - 3 * GAP) / 4; IW = CARDW - 2 * PAD; IH = IW * 9 / 16
TITH, TVH, LEGH = 0.17, 0.92, 0.2
CARDH = PAD + TITH + IH + 0.03 + TVH + 0.02
FH = LEGH + CARDH + 0.03
CY = LEGH                                          # card bottom
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1], zorder=-10); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis('off')
ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
YS, YT = 0.30, 1.24                                # top-view data y range
S = TVH / (YT + YS); XH = IW / 2 / S               # inches per data unit, data x half range


def pos(th, r):                                    # th: head-relative degrees, 0 = forward (up), positive = left
    return -r * np.sin(np.radians(th)), r * np.cos(np.radians(th))


def waves(ax, x, y, ang, col, r0=0.18, n=2, span=34):
    for i in range(n):
        rr = r0 + 0.065 * i
        ax.add_patch(Arc((x, y), 2 * rr, 2 * rr, theta1=ang - span, theta2=ang + span, color=col, lw=0.75, alpha=0.75 - 0.25 * i, capstyle='round'))


fy_frame = CY + 0.02 + TVH + 0.03
bg.text(0.13, fy_frame + IH / 2, 'egocentric view', rotation=90, ha='center', va='center', fontsize=6.3, color=MUTE)
bg.text(0.13, CY + 0.02 + TVH / 2, 'our output (top view)', rotation=90, ha='center', va='center', fontsize=6.3, color=MUTE)
grad = None
for c, (j, tag, title) in enumerate(MOMENTS):
    x = LEFT + c * (CARDW + GAP); r = byk[5 * j]; yaw = r['yaw']
    bg.add_patch(FancyBboxPatch((x, CY), CARDW, CARDH, boxstyle='round,pad=0,rounding_size=0.06', fc=CARD, ec='none'))
    t = bg.text(x + PAD, CY + CARDH - PAD - 0.005, tag, ha='left', va='top', fontsize=7, fontweight='bold')
    fig.canvas.draw() if c == 0 else None
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    bg.text(x + PAD + w + 0.035, CY + CARDH - PAD - 0.005, title, ha='left', va='top', fontsize=7)
    # ---- frame ----
    a = ax_in(x + PAD, fy_frame, IW, IH); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    art = a.imshow(im); a.axis('off')
    art.set_clip_path(FancyBboxPatch((0, 0), W - 1, Hh - 1, boxstyle='round,pad=0,rounding_size=10', transform=a.transData))
    speaking = {g[0] for g in r['gt']}
    for cid, b in zip(r['cid'], r['box']):
        if cid < 0: continue
        az = box_az(b); gid = min(world, key=lambda p: abs((world[p] - yaw - az + 180) % 360 - 180))
        lab, col = PEOPLE[gid]; on = gid in speaking
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        if on:
            a.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=3', fill=False, ec=col, lw=1.3))
            a.text((x0 + x1) / 2, y0 - 5, lab, color='white', fontsize=6.3, ha='center', va='bottom', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.35', fc=col, ec='none'))
        else:
            a.text((x0 + x1) / 2, y0 - 5, lab, color=INK, fontsize=6.3, ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.35', fc='white', ec='none', alpha=0.85))
    if any(g[3] == 0 for g in r['gt']):
        lab, col = PEOPLE[7]
        a.annotate('', xy=(W - 3, Hh * 0.46), xytext=(W * 0.87, Hh * 0.46), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.4, mutation_scale=8))
        a.text(W * 0.86, Hh * 0.46, lab, color='white', fontsize=6.3, ha='right', va='center', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.35', fc=col, ec='none'))
    # ---- top view of our output ----
    ax = ax_in(x + PAD, CY + 0.02, IW, TVH); ax.set_xlim(-XH, XH); ax.set_ylim(-YS, YT); ax.axis('off')
    if grad is None:                               # radial fade for the camera-view wedge
        gx, gy = np.meshgrid(np.linspace(-XH, XH, 300), np.linspace(-YS, YT, 240))
        rad = np.clip(np.hypot(gx, gy) / 1.12, 0, 1)
        grad = np.dstack([np.broadcast_to(VIEW_RGB, gx.shape + (3,)), (0.95 - 0.6 * rad)[..., None]])
    wedge = Wedge((0, 0), 1.12, 90 + FOV_R, 90 + FOV_L, transform=ax.transData)
    g = ax.imshow(grad, extent=(-XH, XH, -YS, YT), origin='lower', zorder=0, interpolation='bilinear'); g.set_clip_path(wedge)
    ax.add_patch(Arc((0, 0), 2.24, 2.24, theta1=-14, theta2=194, color=RING, lw=0.6, zorder=0))
    ax.add_patch(Arc((0, 0), 1.12, 1.12, theta1=-14, theta2=194, color=RING, lw=0.4, ls=(0, (1.5, 2)), zorder=0))
    ours = {OURS2GT.get(o[0]): o[1] for o in r['ours'] if OURS2GT.get(o[0]) is not None}
    for gid, (lab, col) in PEOPLE.items():
        if gid in ours:
            th = ours[gid]; px, py = pos(th, 0.84); outside = not (FOV_R < th < FOV_L)
            sx, sy = pos(th, 0.34 if r['pw'] > 0.5 else 0.2); ex, ey = pos(th, 0.70)
            ax.plot([sx, ex], [sy, ey], color=col, lw=0.8, alpha=0.7, ls=(0, (2.2, 1.6)) if outside else '-', zorder=1, solid_capstyle='round')
            ax.add_patch(Circle((px, py), 0.135, fc=col, ec='white', lw=0.8, zorder=4))
            ax.text(px, py - 0.006, lab, fontsize=6.5, color='white', ha='center', va='center', fontweight='bold', zorder=5)
            waves(ax, px, py, 90 + th, col)
            if outside: ax.text(px + 0.14, py - 0.2, 'out of view', fontsize=5.8, color=col, ha='right', va='top')
        else:
            px, py = pos(world[gid] - yaw, 0.84)
            ax.add_patch(Circle((px, py), 0.12, fc='white', ec=RING, lw=0.8, zorder=4))
            ax.text(px, py - 0.006, lab, fontsize=6.2, color=MUTE, ha='center', va='center', zorder=5)
    wear_on = r['pw'] > 0.5; wc = WEAR if wear_on else INK
    for sxn in (-1, 1):                            # ears
        ax.add_patch(Circle((sxn * 0.118, 0), 0.03, fc=wc if wear_on else 'white', ec=wc, lw=0.7, zorder=3))
    ax.add_patch(Circle((0, 0), 0.115, fc=WEAR if wear_on else 'white', ec=wc, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(0, 0.2), (-0.042, 0.135), (0.042, 0.135)], closed=True, fc=wc, ec='none', zorder=5))
    if wear_on:
        waves(ax, 0, 0.02, 90, WEAR, r0=0.22, n=2, span=26)
    if j == TURN:
        TC = '#5F6670'; RT = 0.27                  # left turn = counter-clockwise seen from above
        ax.add_patch(Arc((0, 0), 2 * RT, 2 * RT, theta1=-16, theta2=30, color=TC, lw=0.95, zorder=2))
        e0, e1 = np.radians(26), np.radians(40)
        ax.add_patch(FancyArrowPatch((RT * np.cos(e0), RT * np.sin(e0)), (RT * np.cos(e1), RT * np.sin(e1)), arrowstyle='-|>,head_length=3.0,head_width=2.0',
                                     color=TC, lw=0.95, zorder=2, shrinkA=0, shrinkB=0))
        ax.text(RT + 0.08, -0.02, 'head turn', fontsize=5.8, color=TC, ha='left', va='center')
    ax.text(0, -0.15, 'wearer', fontsize=5.8, color=WEAR if wear_on else MUTE, ha='center', va='top')

# ---------------- legend ----------------
ly = LEGH / 2 - 0.01; lx = LEFT + 0.05
def item(x, draw, label):
    draw(x); t = bg.text(x + 0.12, ly, label, fontsize=6.3, color=INK, va='center', ha='left')
    return x + 0.12 + t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.32
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.04, ly), 0.045, fc=PEOPLE[7][1], ec='none')), 'speaking, at our estimated direction')
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.04, ly), 0.042, fc='white', ec=RING, lw=0.8)), 'silent (true direction)')
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.04, ly), 0.045, fc=WEAR, ec='none')), 'wearer speaking')
lx = item(lx, lambda x: bg.add_patch(Wedge((x + 0.04, ly - 0.05), 0.12, 62, 118, fc=VIEW_RGB, ec='none')), 'camera field of view')
for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
