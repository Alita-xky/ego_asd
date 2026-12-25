"""Teaser figure (Fig. 1, landscape): one real EasyCom test stretch (EC_S02_R1, 312.6-332.2 s), real outputs.

Four moments (a)-(d): the camera frame, and below it a head-centred top view (forward = up, camera view shaded):
speakers our online system outputs = filled discs at OUR estimated direction (with sound arcs); other people = open
discs at their true direction (room direction from ground truth + head yaw, see below); the wearer in the centre
(purple + arcs when our wearer output fires). Bottom: who speaks when, one lane per person (pale = ground truth,
dark = ours; hatched = speaking while out of view), and what an ASD model / diarization output natively.
Room direction of a person = median over the stretch of (ground-truth head-relative direction + head yaw);
true head-relative direction at a moment = room direction - yaw at that moment. Face labels in the frames = the
person whose true direction is nearest to the box direction (all within a few degrees here).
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
from matplotlib.lines import Line2D
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/teaser_data'
INK, MUTE, GRID, VIEW = '#222222', '#8C8C8C', '#D6D6D6', '#E4ECF6'
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.major.width': 0.6, 'xtick.major.size': 2.5, 'pdf.fonttype': 42})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
TOFF, TEND, dt = 312.6, 19.6, 0.2
PEOPLE = {7: ('A', '#E4572E'), 3: ('B', '#2E86C1'), 5: ('C', '#17A589')}
WEAR = '#7D3C98'
OURS2GT = {'299': 7, '156': 3, '251': 5}          # our ids -> GT ids (majority over the whole recording, work/teaser/pick2.py)
MOMENTS = [(1584, 'a', 'wearer and C speak'), (1594, 'b', 'A speaks'), (1619, 'c', 'head turns, B speaks'), (1634, 'd', 'A speaks out of view')]
t = np.array([r['k'] / 25 for r in rows]) - TOFF
byk = {r['k']: r for r in rows}
box_az = lambda b: cal['a'] * np.degrees(np.arctan(((b[0] + b[2]) / 2 * cal['width'] - cal['cx']) / cal['f'])) + cal['b']
world = {}
for r in rows:
    for g in r['gt']:
        if g[1] is not None and r['yaw'] is not None: world.setdefault(g[0], []).append(g[1] + r['yaw'])
world = {p: float(np.median(v)) for p, v in world.items()}

FW, FH = 7.0, 3.5
fig = plt.figure(figsize=(FW, FH))
ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
CW, GAP, X0 = 1.6, 0.13, 0.115
TOP = FH - 0.05
TL_X0, TL_X1 = 0.62, 6.02                          # timeline span; notes column to its right
tx = lambda tt: (TL_X0 + (TL_X1 - TL_X0) * tt / TEND) / FW


def pos(th, r):                                    # th: head-relative degrees, 0 = forward (up), positive = left
    return -r * np.sin(np.radians(th)), r * np.cos(np.radians(th))


def sound(ax, x, y, th_to_wearer, col, r0=0.13):
    for i, rr in enumerate((r0, r0 + 0.06, r0 + 0.12)):
        ax.add_patch(Arc((x, y), 2 * rr, 2 * rr, theta1=th_to_wearer - 45, theta2=th_to_wearer + 45, color=col, lw=0.8, alpha=1 - 0.28 * i, zorder=3))


ry = None
for c, (j, tag, title) in enumerate(MOMENTS):
    x = X0 + c * (CW + GAP); r = byk[5 * j]; yaw = r['yaw']
    fig.text((x + CW / 2) / FW, TOP / FH, f'({tag}) {title}', ha='center', va='top', fontsize=7, fontweight='bold')
    # ---- frame ----
    fh = CW * 9 / 16; fy = TOP - 0.17 - fh
    a = ax_in(x, fy, CW, fh); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    a.imshow(im); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
    speaking = {g[0] for g in r['gt']}
    for cid, b in zip(r['cid'], r['box']):
        if cid < 0: continue
        az = box_az(b); gid = min(world, key=lambda p: abs((world[p] - yaw - az + 180) % 360 - 180))
        lab, col = PEOPLE[gid]; on = gid in speaking
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.3 if on else 0.7, ls='-' if on else (0, (2, 1.4)), alpha=1 if on else 0.85))
        a.text((x0 + x1) / 2, y0 - 4, lab, color='white', fontsize=6, fontweight='bold', ha='center', va='bottom',
               bbox=dict(boxstyle='round,pad=0.16', fc=col, ec='none', alpha=1 if on else 0.55))
    if any(g[3] == 0 for g in r['gt']):
        a.annotate('', xy=(W - 1, Hh * 0.5), xytext=(W * 0.86, Hh * 0.5), arrowprops=dict(arrowstyle='-|>', color=PEOPLE[7][1], lw=1.4, mutation_scale=8))
        a.text(W * 0.85, Hh * 0.5, 'A', color='white', fontsize=6, fontweight='bold', ha='right', va='center', bbox=dict(boxstyle='round,pad=0.16', fc=PEOPLE[7][1], ec='none'))
    # ---- head-centred top view ----
    rh = 0.9; ry = fy - 0.03 - rh
    ax = ax_in(x + (CW - rh * 1.35) / 2, ry, rh * 1.35, rh); ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.35, 1.35); ax.set_ylim(-0.5, 1.5)
    ax.add_patch(Wedge((0, 0), 1.18, 90 + FOV_R, 90 + FOV_L, fc=VIEW, ec='none', zorder=0))
    ax.add_patch(Arc((0, 0), 2.36, 2.36, theta1=-10, theta2=190, color=GRID, lw=0.6, zorder=0))
    if c == 1: ax.text(-0.05, 0.3, 'camera view', fontsize=5.4, color='#6A7F99', ha='center', va='bottom')
    ours = [(OURS2GT.get(o[0]), o[1]) for o in r['ours']]
    out_ids = {g for g, _ in ours}
    for gid, (lab, col) in PEOPLE.items():
        if gid in out_ids: continue                  # drawn below at our estimate
        th = world[gid] - yaw; px, py = pos(th, 0.86)
        ax.add_patch(Circle((px, py), 0.12, fc='white', ec=col, lw=0.8, zorder=4, alpha=0.9))
        ax.text(px, py - 0.01, lab, fontsize=6, color=col, ha='center', va='center', zorder=5)
    for gid, th in ours:
        if gid is None: continue
        lab, col = PEOPLE[gid]; px, py = pos(th, 0.86)
        ax.add_patch(Circle((px, py), 0.13, fc=col, ec='white', lw=0.6, zorder=4))
        ax.text(px, py - 0.01, lab, fontsize=6.5, color='white', fontweight='bold', ha='center', va='center', zorder=5)
        sound(ax, px, py, np.degrees(np.arctan2(-py, -px)), col, 0.17)
        outside = not (FOV_R < th < FOV_L)
        if outside:
            ax.text(px, py - 0.2, f'{th:.0f}°\nout of view', fontsize=5.6, color=col, ha='center', va='top', fontweight='bold', linespacing=0.95)
            gt_th = [g[1] for g in r['gt'] if g[0] == gid and g[1] is not None]
            if gt_th: ax.text(px, py - 0.56, f'(true {gt_th[0]:.0f}°)', fontsize=5.2, color=MUTE, ha='center', va='top')
        else: ax.text(px, py + 0.17, f'{th:.0f}°', fontsize=5.6, color=col, ha='center', va='bottom')
    wear_on = r['pw'] > 0.5
    ax.add_patch(Circle((0, 0), 0.13, fc=WEAR if wear_on else 'white', ec=WEAR if wear_on else INK, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(0, 0.235), (-0.05, 0.165), (0.05, 0.165)], closed=True, fc=WEAR if wear_on else INK, ec='none', zorder=5))
    if wear_on:
        for i, rr in enumerate((0.2, 0.27)):
            ax.add_patch(Arc((0, 0), 2 * rr, 2 * rr, theta1=200, theta2=340, color=WEAR, lw=0.8, alpha=1 - 0.35 * i, zorder=3))
    ax.text(0, -0.36 if wear_on else -0.2, 'wearer' + (' speaks' if wear_on else ''), fontsize=5.6, color=WEAR if wear_on else MUTE, ha='center', va='top', fontweight='bold' if wear_on else 'normal')
    fig.add_artist(Line2D([(x + CW / 2) / FW, tx(j / 5 - TOFF)], [(ry - 0.02) / FH, (ry - 0.15) / FH], color='#B0B0B0', lw=0.5))

# ---- timeline: who speaks when ----
LANES = [('A', 7), ('B', 3), ('C', 5), ('wearer', 'W'), ('ASD', 'asd'), ('diarization', 'dz')]
ny = len(LANES); tl_y0 = 0.26; tl_h = ry - 0.17 - tl_y0
al = ax_in(TL_X0, tl_y0, TL_X1 - TL_X0, tl_h); al.set_xlim(0, TEND)
yof = {'dz': 0.2, 'asd': 1.2, 'W': 2.7, 5: 3.7, 3: 4.7, 7: 5.7}
al.set_ylim(-0.4, 6.75)


def segs(mask):
    out, s0 = [], None
    for ti, m in zip(list(t) + [t[-1] + dt], list(mask) + [False]):
        if m and s0 is None: s0 = ti
        if not m and s0 is not None: out.append((s0 - dt / 2, ti - dt / 2)); s0 = None
    return out


for name, key in LANES:
    y = yof[key]
    if key in PEOPLE or key == 'W':
        col = PEOPLE[key][1] if key in PEOPLE else WEAR
        if key == 'W':
            gt_on = [r['w'] == 1 for r in rows]; gt_off = [False] * len(rows); ours_on = [r['pw'] > 0.5 for r in rows]
        else:
            gt_on = [any(g[0] == key and g[3] == 1 for g in r['gt']) for r in rows]
            gt_off = [any(g[0] == key and g[3] == 0 for g in r['gt']) for r in rows]
            ours_on = [any(OURS2GT.get(o[0]) == key for o in r['ours']) for r in rows]
        for s0, s1 in segs(gt_on): al.add_patch(Rectangle((s0, y - 0.32), s1 - s0, 0.64, fc=col, ec='none', alpha=0.22))
        for s0, s1 in segs(gt_off):
            al.add_patch(Rectangle((s0, y - 0.32), s1 - s0, 0.64, fc=col, ec='none', alpha=0.22))
            al.add_patch(Rectangle((s0, y - 0.32), s1 - s0, 0.64, fill=False, ec=col, hatch='//////', lw=0, alpha=0.5))
            al.text((s0 + s1) / 2, y + 0.4, 'out of view', fontsize=5.4, color=col, ha='center', va='bottom', fontweight='bold')
        for s0, s1 in segs(ours_on): al.add_patch(Rectangle((s0, y - 0.11), s1 - s0, 0.22, fc=col, ec='none'))
    elif key == 'asd':
        for s0, s1 in segs([any(a_[2] == 'face' for a_ in r['asd']) for r in rows]): al.add_patch(Rectangle((s0, y - 0.18), s1 - s0, 0.36, fc='#A6A6A6', ec='none'))
    else:
        cur, start, sg = None, None, []
        for ti, r in zip(list(t) + [t[-1] + dt], rows + [{'dz': None}]):
            lab = ' '.join(r['dz']) if r['dz'] else None
            if lab != cur:
                if cur is not None: sg.append((start - dt / 2, ti - dt / 2, cur))
                cur, start = lab, ti
        for s0, s1, lab in sg:
            al.add_patch(Rectangle((s0, y - 0.18), s1 - s0, 0.36, fc='#CFCFCF', ec='white', lw=0.5))
            if s1 - s0 >= 0.9: al.text((s0 + s1) / 2, y, lab.replace('spk', 'spk '), ha='center', va='center', fontsize=5, color='#555555')
al.axhline(1.95, color=GRID, lw=0.5)
al.set_yticks([yof[k] for _, k in LANES]); al.set_yticklabels([n for n, _ in LANES], fontsize=6.3)
for tk, (n, k) in zip(al.get_yticklabels(), LANES):
    tk.set_color(PEOPLE[k][1] if k in PEOPLE else WEAR if k == 'W' else '#666666'); tk.set_fontweight('bold' if (k in PEOPLE or k == 'W') else 'normal')
al.tick_params(axis='y', length=0, pad=3)
for s in ('top', 'right', 'left'): al.spines[s].set_visible(False)
al.set_xticks([0, 5, 10, 15]); al.set_xlabel('time (s)', labelpad=0.5, fontsize=6.3)
for j, tag, _ in MOMENTS:
    al.axvline(j / 5 - TOFF, color='#B0B0B0', lw=0.5, ls=(0, (2, 2)), zorder=0)
# notes column (right of the timeline)
NX = TEND + 0.35
al.text(NX, yof['asd'], 'visible faces only', fontsize=5.6, color=MUTE, ha='left', va='center', clip_on=False)
al.text(NX, yof['dz'], 'anonymous labels,\nno direction', fontsize=5.6, color=MUTE, ha='left', va='center', linespacing=1.0, clip_on=False)
for yy, (lab, kw) in zip((5.2, 4.2), (('ground truth', dict(fc='#888888', alpha=0.25, h=0.64)), ('ours (online)', dict(fc='#555555', alpha=1, h=0.22)))):
    al.add_patch(Rectangle((NX, yy - kw['h'] / 2), 0.9, kw['h'], fc=kw['fc'], alpha=kw['alpha'], ec='none', clip_on=False))
    al.text(NX + 1.1, yy, lab, fontsize=5.6, color=INK, ha='left', va='center', clip_on=False)
yy = 3.2; al.add_patch(Rectangle((NX, yy - 0.32), 0.9, 0.64, fc='#888888', alpha=0.25, ec='none', clip_on=False))
al.add_patch(Rectangle((NX, yy - 0.32), 0.9, 0.64, fill=False, ec='#888888', hatch='//////', lw=0, alpha=0.6, clip_on=False))
al.text(NX + 1.1, yy, 'out of view', fontsize=5.6, color=INK, ha='left', va='center', clip_on=False)

for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
