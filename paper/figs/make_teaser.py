"""Teaser figure (Fig. 1, two-column, landscape): one real EasyCom test stretch (EC_S02_R1, 312.6-332.2 s), real outputs.

Left: top view in room coordinates (people stay put, the head turns): the camera view at (a) and at (c), the head turn,
the three speakers at their room directions (median over the stretch of ground-truth direction + head yaw), and at (c)
speaker A talking outside the view with our online estimate.
Right: three frames linked to their moments; speaker direction over time (head-relative, positive = wearer's left),
camera view shaded, ground truth as pale bands, our online output as dots; lanes: the wearer, what an ASD model outputs
natively (visible faces only), what diarization outputs natively (anonymous labels, no direction).
Data: teaser_data/EC_S02_R1_7820.json (m3 work/teaser/dump.py: ec/trackgt/easycom9_test_gt.json, ident/<run>/FULL_easycom9_tracks.json,
ident/ASDC_talknet_ft_m3 tracks kind 'face', audio_only diarizen_v2 rttm, s1x/<run>/easycom9_test_wearer.npy + pw, ec/meta9/video_yaw_v2.json),
teaser_data/box2az.json, frames ec/frames5/EC_S02_R1/{001594,001619,001634}.jpg.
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
INK, MUTE, BAND = '#2B2B2B', '#8A8A8A', '#EEEEEE'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555',
                     'xtick.color': '#555555', 'ytick.color': '#555555', 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
TOFF = 312.6; TEND = 19.6; dt = 0.2
PEOPLE = {7: ('A', '#E8743B'), 3: ('B', '#3D7DCA'), 5: ('C', '#4BA36B')}
OURS2GT = {'299': 7, '156': 3, '251': 5}          # our ids -> GT ids (majority over the whole recording, work/teaser/pick2.py)
WEAR = '#8E6CC0'
FRAMES = [(1594, 'a'), (1619, 'b'), (1634, 'c')]
t = np.array([r['k'] / 25 for r in rows]) - TOFF
byk = {r['k']: r for r in rows}

FW, FH = 7.0, 2.42
fig = plt.figure(figsize=(FW, FH))
ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
XL, XR = 2.72, 6.96                                # timeline span (inches)
tx = lambda tt: (XL + (XR - XL) * tt / TEND) / FW  # time -> figure x

# ================= left: top view (room coordinates) =================
def pos(th, r=1.0):                                # th: degrees, 0 = up, positive = left (counter-clockwise)
    return -r * np.sin(np.radians(th)), r * np.cos(np.radians(th))

world = {}
for r in rows:
    if r['yaw'] is None: continue
    for g in r['gt']:
        if g[1] is not None: world.setdefault(g[0], []).append(g[1] + r['yaw'])
world = {p: float(np.median(v)) for p, v in world.items()}
ya, yc = byk[5 * FRAMES[0][0]]['yaw'], byk[5 * FRAMES[2][0]]['yaw']
ROT = (ya + yc) / 2                                # draw the room so that the mean heading points up
ha_, hc_ = ya - ROT, yc - ROT
ax = ax_in(0.0, 0.42, 2.12, 2.12 * 1.78 / 2.64); ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.32, 1.32); ax.set_ylim(-0.42, 1.36)
R = 1.18
ax.add_patch(Wedge((0, 0), R, 90 + hc_ + FOV_R, 90 + hc_ + FOV_L, fc=BAND, ec='none', zorder=0))
ax.add_patch(Wedge((0, 0), R, 90 + ha_ + FOV_R, 90 + ha_ + FOV_L, fc='none', ec='#B0B0B0', lw=0.7, ls=(0, (2.5, 2)), zorder=1))
for h_, lab, col in ((ha_, 'view at (a)', MUTE), (hc_, 'view at (c)', '#5E5E5E')):
    x, y = pos(h_, R + 0.04); ax.text(x, y, lab, fontsize=6, color=col, ha='left' if x > 0 else 'right', va='bottom')
ax.add_patch(Arc((0, 0), 0.6, 0.6, theta1=90 + ha_, theta2=90 + hc_, color=INK, lw=0.8))
xe, ye = pos(hc_, 0.30); xs_, ys_ = pos(hc_ - 6, 0.30)
ax.annotate('', xy=(xe, ye), xytext=(xs_, ys_), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, mutation_scale=6))
xh, yh = pos(hc_ + 34, 0.36); ax.text(xh, yh, f'head turn\n{yc - ya:.0f}°', fontsize=6, ha='right', va='center', linespacing=0.95)
for h_, ls in ((ha_, (0, (2, 1.5))), (hc_, '-')):
    x1, y1 = pos(h_, 0.22); ax.plot([0, x1], [0, y1], color='#9A9A9A', lw=0.6, ls=ls, zorder=2)
ax.add_patch(Circle((0, 0), 0.1, fc='white', ec=INK, lw=0.8, zorder=4))
nose = [pos(hc_, 0.155), pos(hc_ + 30, 0.09), pos(hc_ - 30, 0.09)]; ax.add_patch(Polygon(nose, closed=True, fc=INK, ec='none', zorder=5))
ax.text(-0.14, -0.04, 'wearer', fontsize=6, ha='right', va='center')
for gid, (lab, col) in PEOPLE.items():
    x, y = pos(world[gid] - ROT, 0.95); ax.add_patch(Circle((x, y), 0.1, fc=col, ec='white', lw=0.8, zorder=4))
    ax.text(x, y - 0.005, lab, fontsize=7, color='white', fontweight='bold', ha='center', va='center', zorder=5)
thA = world[7] - ROT; xA, yA = pos(thA, 0.95)
for i, rr in enumerate((0.15, 0.21, 0.27)):
    ax.add_patch(Arc((xA, yA), 2 * rr, 2 * rr, theta1=90 + thA + 130, theta2=90 + thA + 230, color=PEOPLE[7][1], lw=0.8, alpha=1 - 0.25 * i))
rc = byk[5 * FRAMES[2][0]]
oc = [o for o in rc['ours'] if OURS2GT.get(o[0]) == 7][0]; gc = [g for g in rc['gt'] if g[0] == 7][0]
xo, yo = pos(oc[1] + yc - ROT, 0.95); ax.add_patch(Circle((xo, yo), 0.15, fc='none', ec=INK, lw=0.8, ls=(0, (1.5, 1)), zorder=3))
ax.annotate(f'at (c): A talks out of view\nours {oc[1]:.0f}°, true {gc[1]:.0f}°', xy=(xo + 0.06, yo - 0.14), xytext=(0.1, -0.3), fontsize=6,
            ha='left', va='center', linespacing=1.05, arrowprops=dict(arrowstyle='-', color='#777777', lw=0.5))
ax.text(-1.3, 1.34, 'top view', fontsize=6.5, color=MUTE, ha='left', va='top', fontweight='bold')

# ================= right: frames =================
FHt = 0.70; FWd = FHt * 16 / 9
gap = ((XR - XL) - 3 * FWd) / 2; fy = FH - 0.05 - FHt
for c, (j, tag) in enumerate(FRAMES):
    fx = XL + c * (FWd + gap); a = ax_in(fx, fy, FWd, FHt); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    a.imshow(im); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_linewidth(0.5); s.set_color('#666666')
    r = byk[5 * j]; speaking = {g[0] for g in r['gt']}
    for cid, b in zip(r['cid'], r['box']):
        if cid < 0: continue
        gid = OURS2GT.get(str(cid)); lab, col = PEOPLE.get(gid, ('?', 'w')); on = gid in speaking
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.3 if on else 0.6, ls='-' if on else (0, (2, 1.5))))
        a.text((x0 + x1) / 2, y0 - 5, lab, color='white', fontsize=6, fontweight='bold', ha='center', va='bottom',
               bbox=dict(boxstyle='round,pad=0.18', fc=col, ec='none', alpha=0.95 if on else 0.6))
    off = [g for g in r['gt'] if g[3] == 0]
    if off:
        lab, col = PEOPLE[off[0][0]]
        a.annotate('', xy=(W - 2, Hh * 0.22), xytext=(W * 0.84, Hh * 0.22), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.2, mutation_scale=7))
        a.text(W * 0.83, Hh * 0.22, f'{lab} (out of view)', color='white', fontsize=5.6, fontweight='bold', ha='right', va='center',
               bbox=dict(boxstyle='round,pad=0.18', fc=col, ec='none'))
    a.text(5, 5, f'({tag})', color='white', fontsize=6, va='top', ha='left', bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='none', alpha=0.55))
    fig.add_artist(Line2D([(fx + FWd / 2) / FW, tx(j / 5 - TOFF)], [fy / FH, (fy - 0.13) / FH], color='#A0A0A0', lw=0.5, transform=fig.transFigure))

# ================= right: direction over time =================
DY0 = 0.90; DH = fy - 0.15 - DY0
ad = ax_in(XL, DY0, XR - XL, DH)
ad.axhspan(FOV_R, FOV_L, color=BAND, zorder=0, lw=0)
ad.text(TEND - 0.1, FOV_R + 3, 'camera view', fontsize=6, color=MUTE, ha='right', va='bottom')


def runs(pts):
    out, cur = [], []
    for p in pts:
        if cur and p[0] - cur[-1][0] > dt + 1e-6: out.append(cur); cur = []
        cur.append(p)
    if cur: out.append(cur)
    return out


for gid, (lab, col) in PEOPLE.items():
    gts = [(ti, g[1]) for ti, r in zip(t, rows) for g in r['gt'] if g[0] == gid and g[1] is not None]
    for run in runs(gts):
        xs = [p[0] for p in run]; ys = [p[1] for p in run]
        if len(run) == 1: xs = [xs[0] - dt / 2, xs[0] + dt / 2]; ys = ys * 2
        ad.plot(xs, ys, color=col, lw=4.2, alpha=0.28, solid_capstyle='round', zorder=1)
    ou = [(ti, o[1]) for ti, r in zip(t, rows) for o in r['ours'] if OURS2GT.get(o[0]) == gid]
    if ou: ad.scatter(*zip(*ou), s=6, color=col, edgecolor='white', lw=0.25, zorder=3)
oth = [(ti, o[1]) for ti, r in zip(t, rows) for o in r['ours'] if o[0] not in OURS2GT]
if oth: ad.scatter(*zip(*oth), s=6, color='#666666', edgecolor='white', lw=0.25, zorder=3)
for j, tag in FRAMES: ad.axvline(j / 5 - TOFF, color='#A0A0A0', lw=0.5, ls=(0, (2, 2)), zorder=0)
ad.set_xlim(0, TEND); ad.set_ylim(-118, 66); ad.set_yticks([-90, -45, 0, 45]); ad.set_ylabel('direction (°)', labelpad=1, fontsize=6.5)
ad.tick_params(labelbottom=False, bottom=False)
for s in ('top', 'right', 'bottom'): ad.spines[s].set_visible(False)
hd = [Line2D([], [], color='#999999', lw=4.2, alpha=0.4, solid_capstyle='round'), Line2D([], [], marker='o', ls='', ms=3, color='#555555', mec='white', mew=0.3)]
ad.legend(hd, ['ground truth', 'ours (online)'], loc='lower left', bbox_to_anchor=(0.0, -0.04), fontsize=6, frameon=True, facecolor='white', edgecolor='none', framealpha=1.0, borderpad=0.2, ncol=2, handlelength=1.4, columnspacing=1.2)

# ================= right: lanes =================
al = ax_in(XL, 0.28, XR - XL, 0.56)
Y = {'w': 2.0, 'asd': 1.0, 'dz': 0.0}
for ti, r in zip(t, rows):
    if r['w'] == 1: al.add_patch(Rectangle((ti - dt / 2, Y['w'] - 0.3), dt, 0.6, fc=WEAR, ec='none', alpha=0.28))
    if r['pw'] > 0.5: al.scatter([ti], [Y['w']], s=6, color=WEAR, edgecolor='white', lw=0.25, zorder=3)
    if any(a_[2] == 'face' for a_ in r['asd']): al.add_patch(Rectangle((ti - dt / 2, Y['asd'] - 0.2), dt, 0.4, fc='#9B9B9B', ec='none'))
cur, start, segs = None, None, []
for ti, r in zip(list(t) + [t[-1] + dt], rows + [{'dz': None}]):
    lab = ' '.join(r['dz']) if r['dz'] else None
    if lab != cur:
        if cur is not None: segs.append((start, ti, cur))
        cur, start = lab, ti
for s0, s1, lab in segs:
    al.add_patch(Rectangle((s0 - dt / 2, Y['dz'] - 0.2), s1 - s0, 0.4, fc='#C9C9C9', ec='white', lw=0.5))
    if s1 - s0 >= 0.8: al.text((s0 + s1) / 2 - dt / 2, Y['dz'], lab.replace('spk', 'spk '), ha='center', va='center', fontsize=5, color='#444444')
al.set_xlim(0, TEND); al.set_ylim(-0.5, 2.5); al.set_yticks([Y['dz'], Y['asd'], Y['w']])
al.set_yticklabels(['diarization', 'ASD', 'wearer'], fontsize=6.5); al.tick_params(axis='y', length=0, pad=2)
al.set_xticks([0, 5, 10, 15]); al.set_xlabel('time (s)', labelpad=0.5, fontsize=6.5)
for s in ('top', 'right', 'left'): al.spines[s].set_visible(False)
for j, tag in FRAMES: al.axvline(j / 5 - TOFF, color='#A0A0A0', lw=0.5, ls=(0, (2, 2)), zorder=0)
al.text(TEND, Y['asd'] + 0.24, 'visible faces only', fontsize=5.5, color=MUTE, ha='right', va='bottom')
al.text(TEND, Y['dz'] + 0.24, 'anonymous labels, no direction', fontsize=5.5, color=MUTE, ha='right', va='bottom')

for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
