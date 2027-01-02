"""Teaser figure (Fig. 1, landscape), v2 (2027-01-02, advisor: show the continuity of ONE tracked target, not several
speakers, or it looks like ASD). One real EasyCom test stretch (EC_S02_R1), three moments, all about speaker A:
  v3 (2027-01-02, four moments, film-strip style as in AVTrack's qualitative figure): 1594 A speaks in view (-22 deg);
  1612 the wearer turns, A at the right edge (silent, -45.5 deg); 1616 A has left the view (memory: -74 deg);
  1634 A speaks out of view (-76 deg, true -78). Earlier moments stay in each top view as faded discs (A's track).
  v2 moments were:
  (a) frame 1594: A speaks in view (ours: A at -22 deg);
  (b) frame 1614: the wearer has turned left by ~50 deg, A has just left the view on the right, silent; A's direction in
      the memory = last seen azimuth - head turn since (-45.5 - (59.4 - 36.0) = -69 deg; true -68);
  (c) frame 1634: A speaks out of view (ours: A at -76 deg, true -78).
Top of each card: the camera frame; A's face boxed when visible, an arrow at the frame edge when A is out of view
(filled label = speaking, outlined = silent). Other people are not marked: the figure follows A.
Bottom: head-centred top view (forward = up, camera view shaded): A at OUR direction (filled + sound waves = reported
speaking; white with A's colour = silent; faded = A at the earlier moments); a grey tick on the outer ring = A's true direction; in (b)
a dotted arc from A's position in (a) shows how A's head-relative direction moves while the head turns.
A's tracked direction per window = box azimuth when visible, else memory compensation (same rule as avsl/memory.py).
Data: teaser_data/EC_S02_R1_7820.json (m3 work/teaser/dump.py, C2Lc_on), teaser_data/box2az.json, frames
ec/frames5/EC_S02_R1/{001594,001614,001634}.jpg. The old four-moment version: git history of this file.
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
ACOL, AID, AGT = '#E4743A', 299, 7                 # speaker A: colour, our id, ground-truth id
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 8, 'text.color': INK, 'pdf.fonttype': 42})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
MOMENTS = [(1594, '(a)', 'A speaks', '0 s'), (1612, '(b)', 'The wearer turns', '3.6 s'),
           (1616, '(c)', 'A leaves the view', '4.4 s'), (1634, '(d)', 'A speaks out of view', '8.0 s')]
TURN = (1612, 1616)                                 # moments that get the head-turn arrow
byk = {r['k']: r for r in rows}
box_az = lambda b: cal['a'] * np.degrees(np.arctan(((b[0] + b[2]) / 2 * cal['width'] - cal['cx']) / cal['f'])) + cal['b']
world = {}
for r in rows:
    for g in r['gt']:
        if g[1] is not None and r['yaw'] is not None: world.setdefault(g[0], []).append(g[1] + r['yaw'])
A_world = float(np.median(world[AGT]))
track, last = {}, None                             # A's tracked direction per frame: box when visible, else memory compensation
for r in rows:
    f = r['k'] // 5; vis = [box_az(b) for c, b in zip(r['cid'], r['box']) if c == AID]
    if vis: last = (vis[0], r['yaw']); track[f] = (vis[0], True)
    elif last is not None: track[f] = (last[0] - (r['yaw'] - last[1]), False)

# ---------------- layout (inches) ----------------
FW, LEFT, GAP, PAD = 7.0, 0.27, 0.07, 0.05
CARDW = (FW - LEFT - 0.03 - 3 * GAP) / 4; IW = CARDW - 2 * PAD; IH = IW * 9 / 16
TITH, TVH, LEGH = 0.17, 0.92, 0.2
CARDH = PAD + TITH + IH + 0.03 + TVH + 0.02
FH = LEGH + CARDH + 0.03
CY = LEGH
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1], zorder=-10); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis('off')
ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
YS, YT = 0.30, 1.24
S = TVH / (YT + YS); XH = IW / 2 / S
R_A = 0.84                                         # radius at which A is drawn


def pos(th, r):                                    # th: head-relative degrees, 0 = forward (up), positive = left
    return -r * np.sin(np.radians(th)), r * np.cos(np.radians(th))


def waves(ax, x, y, ang, col, r0=0.18, n=2, span=34):
    for i in range(n):
        rr = r0 + 0.065 * i
        ax.add_patch(Arc((x, y), 2 * rr, 2 * rr, theta1=ang - span, theta2=ang + span, color=col, lw=0.75, alpha=0.75 - 0.25 * i, capstyle='round'))


def label_box(a, x, y, txt, speaking, fs=7.5, ha='center', va='bottom'):
    if speaking:
        a.text(x, y, txt, color='white', fontsize=fs, ha=ha, va=va, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.35', fc=ACOL, ec='none'))
    else:
        a.text(x, y, txt, color=ACOL, fontsize=fs, ha=ha, va=va, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.35', fc='white', ec=ACOL, lw=0.9))


fy_frame = CY + 0.02 + TVH + 0.03
bg.text(0.13, fy_frame + IH / 2, 'egocentric view', rotation=90, ha='center', va='center', fontsize=7.2, color=MUTE)
bg.text(0.13, CY + 0.02 + TVH / 2, 'our output (top view)', rotation=90, ha='center', va='center', fontsize=7.2, color=MUTE)
grad = None
hist = []                                          # A's directions at the earlier moments
for c, (j, tag, title, tt) in enumerate(MOMENTS):
    x = LEFT + c * (CARDW + GAP); r = byk[5 * j]; yaw = r['yaw']
    th, visible = track[j]
    speaking = any(o[0] == str(AID) for o in r['ours'])
    gt = {g[0]: g for g in r['gt']}
    th_true = gt[AGT][1] if AGT in gt else A_world - yaw
    bg.add_patch(FancyBboxPatch((x, CY), CARDW, CARDH, boxstyle='round,pad=0,rounding_size=0.06', fc=CARD, ec='none'))
    t = bg.text(x + PAD, CY + CARDH - PAD - 0.005, tag, ha='left', va='top', fontsize=7.7, fontweight='bold')
    fig.canvas.draw() if c == 0 else None
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    bg.text(x + PAD + w + 0.035, CY + CARDH - PAD - 0.005, title, ha='left', va='top', fontsize=7.7)
    bg.text(x + CARDW - PAD, CY + CARDH - PAD - 0.005, tt, ha='right', va='top', fontsize=7.5, color=MUTE)
    # ---- frame ----
    a = ax_in(x + PAD, fy_frame, IW, IH); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    art = a.imshow(im); a.axis('off')
    art.set_clip_path(FancyBboxPatch((0, 0), W - 1, Hh - 1, boxstyle='round,pad=0,rounding_size=10', transform=a.transData))
    if visible:
        b = [bb for cc, bb in zip(r['cid'], r['box']) if cc == AID][0]
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        a.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=3', fill=False, ec=ACOL, lw=1.4 if speaking else 0.9))
        label_box(a, (x0 + x1) / 2, y0 - 6, 'A', speaking)
    else:                                          # A is to the right of the view (negative azimuth)
        a.annotate('', xy=(W - 4, Hh * 0.45), xytext=(W * 0.86, Hh * 0.45), arrowprops=dict(arrowstyle='-|>', color=ACOL, lw=1.5, mutation_scale=9))
        label_box(a, W * 0.85, Hh * 0.45, 'A', speaking, ha='right', va='center')
    # ---- top view ----
    ax = ax_in(x + PAD, CY + 0.02, IW, TVH); ax.set_xlim(-XH, XH); ax.set_ylim(-YS, YT); ax.axis('off')
    if grad is None:
        gx, gy = np.meshgrid(np.linspace(-XH, XH, 300), np.linspace(-YS, YT, 240))
        rad = np.clip(np.hypot(gx, gy) / 1.12, 0, 1)
        grad = np.dstack([np.broadcast_to(VIEW_RGB, gx.shape + (3,)), (0.95 - 0.6 * rad)[..., None]])
    wedge = Wedge((0, 0), 1.12, 90 + FOV_R, 90 + FOV_L, transform=ax.transData)
    g = ax.imshow(grad, extent=(-XH, XH, -YS, YT), origin='lower', zorder=0, interpolation='bilinear'); g.set_clip_path(wedge)
    ax.add_patch(Arc((0, 0), 2.24, 2.24, theta1=-14, theta2=194, color=RING, lw=0.6, zorder=0))
    ax.add_patch(Arc((0, 0), 1.12, 1.12, theta1=-14, theta2=194, color=RING, lw=0.4, ls=(0, (1.5, 2)), zorder=0))
    # true direction: grey tick on the outer ring
    t0, t1 = pos(th_true, 1.08), pos(th_true, 1.2)
    ax.plot([t0[0], t1[0]], [t0[1], t1[1]], color='#5F6670', lw=1.1, zorder=2, solid_capstyle='round')
    # A's track since the previous moment (b only): ghost at the old position + dotted arc
    for k, hth in enumerate(hist):                 # A's track so far: faded discs at the earlier moments, dotted arc between them
        al = 0.25 + 0.35 * (k + 1) / len(hist)
        ax.add_patch(Circle(pos(hth, R_A), 0.085, fc=ACOL, ec='none', alpha=al * 0.6, zorder=3))
    if hist:
        seq = hist + [th]
        for t0_, t1_ in zip(seq[:-1], seq[1:]):
            if abs(t1_ - t0_) < 14: continue
            sg = 1 if t1_ > t0_ else -1
            ths = np.linspace(t0_ + sg * 7, t1_ - sg * 9, 50); pts = np.array([pos(v, R_A) for v in ths])
            ax.plot(pts[:, 0], pts[:, 1], color=ACOL, lw=0.75, ls=(0, (1.6, 1.4)), alpha=0.75, zorder=2)
            e0, e1 = pos(t1_ - sg * 12, R_A), pos(t1_ - sg * 9, R_A)
            ax.add_patch(FancyArrowPatch(e0, e1, arrowstyle='-|>,head_length=2.4,head_width=1.7', color=ACOL, lw=0.75, zorder=2, shrinkA=0, shrinkB=0, alpha=0.85))
    px, py = pos(th, R_A); outside = not (FOV_R < th < FOV_L)
    if speaking:
        sx, sy = pos(th, 0.2); ex, ey = pos(th, 0.70)
        ax.plot([sx, ex], [sy, ey], color=ACOL, lw=0.8, alpha=0.7, ls=(0, (2.2, 1.6)) if outside else '-', zorder=1, solid_capstyle='round')
        ax.add_patch(Circle((px, py), 0.135, fc=ACOL, ec='white', lw=0.8, zorder=4))
        ax.text(px, py - 0.006, 'A', fontsize=7.6, color='white', ha='center', va='center', fontweight='bold', zorder=5)
        waves(ax, px, py, 90 + th, ACOL)
    else:
        ax.add_patch(Circle((px, py), 0.13, fc='white', ec=ACOL, lw=1.0, zorder=4))
        ax.text(px, py - 0.006, 'A', fontsize=7.6, color=ACOL, ha='center', va='center', fontweight='bold', zorder=5)
    if outside:
        ax.text(px + 0.26, py - 0.16, 'out of view', fontsize=6.8, color=ACOL, ha='right', va='top')   # kept inside the ring
    # wearer
    for sxn in (-1, 1):
        ax.add_patch(Circle((sxn * 0.118, 0), 0.03, fc='white', ec=INK, lw=0.7, zorder=3))
    ax.add_patch(Circle((0, 0), 0.115, fc='white', ec=INK, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(0, 0.2), (-0.042, 0.135), (0.042, 0.135)], closed=True, fc=INK, ec='none', zorder=5))
    if j in TURN:
        TC = '#5F6670'; RT = 0.27                  # left turn = counter-clockwise seen from above
        ax.add_patch(Arc((0, 0), 2 * RT, 2 * RT, theta1=-16, theta2=30, color=TC, lw=0.95, zorder=2))
        e0, e1 = np.radians(26), np.radians(40)
        ax.add_patch(FancyArrowPatch((RT * np.cos(e0), RT * np.sin(e0)), (RT * np.cos(e1), RT * np.sin(e1)), arrowstyle='-|>,head_length=3.0,head_width=2.0',
                                     color=TC, lw=0.95, zorder=2, shrinkA=0, shrinkB=0))
        if j == TURN[0]: ax.text(RT + 0.08, -0.15, 'head turn', fontsize=6.8, color=TC, ha='left', va='center')
    ax.text(0, -0.15, 'wearer', fontsize=6.8, color=MUTE, ha='center', va='top')
    hist.append(th)

# ---------------- legend ----------------
ly = LEGH / 2 - 0.01; lx = LEFT + 0.05
def item(x, draw, label):
    draw(x); t = bg.text(x + 0.13, ly, label, fontsize=7.2, color=INK, va='center', ha='left')
    return x + 0.13 + t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.3
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.045, ly), 0.05, fc=ACOL, ec='none')), 'A speaking')
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.045, ly), 0.046, fc='white', ec=ACOL, lw=0.9)), 'A silent')
lx = item(lx, lambda x: bg.add_patch(Circle((x + 0.045, ly), 0.042, fc=ACOL, ec='none', alpha=0.35)), 'A at earlier moments')
lx = item(lx, lambda x: bg.plot([x + 0.045, x + 0.045], [ly - 0.05, ly + 0.05], color='#5F6670', lw=1.1, solid_capstyle='round'), 'true direction')
lx = item(lx, lambda x: bg.add_patch(Wedge((x + 0.045, ly - 0.05), 0.12, 62, 118, fc=VIEW_RGB, ec='none')), 'camera field of view')
for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
