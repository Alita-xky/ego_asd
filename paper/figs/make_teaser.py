"""Teaser figure (Fig. 1): one real EasyCom test stretch (EC_S02_R1, 312.8-332.0 s), real system outputs.

Top: three frames. Bottom: speaker direction over time (positive = wearer's left), camera view shaded;
ground truth as wide pale bands, our online output as dots; then three lanes: the wearer, what an ASD model
outputs natively (visible faces only), what diarization outputs natively (anonymous labels, no direction).
Data: teaser_data/EC_S02_R1_7820.json (dumped on m3 by work/teaser/dump.py from ec/trackgt/easycom9_test_gt.json,
ident/<run>/FULL_easycom9_tracks.json, ident/ASDC_talknet_ft_m3 tracks (kind 'face' only), audio_only diarizen_v2 rttm,
s1x/<run>/easycom9_test_wearer.npy + pw), frames ec/frames5/EC_S02_R1/{001594,001619,001634}.jpg.
NOTE 12-25: 'ours' = C2L_on (before the 0.64 s look-ahead fix); re-dump from C2Lc_on and re-render for the paper.
怎么用: ~/ego_asd/.venv/bin/python paper/figs/make_teaser.py  -> paper/figs/teaser.pdf / teaser.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/teaser_data'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2})
rows = json.load(open(f'{DD}/EC_S02_R1_7820.json'))['rows']
cal = json.load(open(f'{DD}/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
T0, T1 = 312.6, 332.2
# people: GT id -> (label, colour); our ids -> GT id (majority over the whole recording, see work/teaser/pick2.py)
PEOPLE = {7: ('A', '#E07B39'), 3: ('B', '#3A78C2'), 5: ('C', '#3A9E5C')}
OURS2GT = {'299': 7, '156': 3, '251': 5}
WEAR = ('Wearer', '#8E5BB5')
FRAMES = [(1594, 'a'), (1619, 'b'), (1634, 'c')]
t = np.array([r['k'] / 25 for r in rows]) - T0; dt = 0.2; T1 -= T0; T0 = 0.0; TOFF = 312.6

fig = plt.figure(figsize=(3.4, 3.5))
gs = fig.add_gridspec(3, 3, height_ratios=[0.66, 1.5, 0.72], hspace=0.16, wspace=0.03, left=0.155, right=0.99, top=0.99, bottom=0.085)

# ---- frames ----
byk = {r['k']: r for r in rows}
for c, (j, tag) in enumerate(FRAMES):
    ax = fig.add_subplot(gs[0, c]); im = Image.open(f'{DD}/{j:06d}.jpg'); W, Hh = im.size
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.4)
    r = byk[5 * j]; speaking = {g[0] for g in r['gt']}
    for cid, b in zip(r['cid'], r['box']):
        if cid < 0: continue
        gid = OURS2GT.get(str(cid)); lab, col = PEOPLE.get(gid, ('?', 'w'))
        x0, y0, x1, y1 = b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh
        on = gid in speaking
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.4 if on else 0.6, ls='-' if on else (0, (2, 1.5))))
        ax.text((x0 + x1) / 2, y1 + 5, lab, color=col, fontsize=6, fontweight='bold' if on else 'normal', va='top', ha='center',
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.4))
    off = [g for g in r['gt'] if g[3] == 0]
    if off:
        lab, col = PEOPLE[off[0][0]]
        ax.annotate('', xy=(W - 3, Hh * 0.30), xytext=(W * 0.80, Hh * 0.30), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.2))
        ax.text(W * 0.78, Hh * 0.30, f'{lab} speaking\nout of view', color=col, fontsize=5.6, fontweight='bold', ha='right', va='center', linespacing=0.95,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
    ax.text(6, 8, f'({tag})', color='white', fontsize=6, va='top', bbox=dict(fc='black', ec='none', alpha=0.55, pad=0.5))

# ---- direction over time ----
ax = fig.add_subplot(gs[1, :])
ax.axhspan(FOV_R, FOV_L, color='#EDEDED', zorder=0)
ax.text(T1 - 0.1, FOV_R + 3, 'camera view', fontsize=6, color='#777777', ha='right', va='bottom')
for gid, (lab, col) in PEOPLE.items():
    for ti, r in zip(t, rows):
        for g in r['gt']:
            if g[0] == gid and g[1] is not None:
                ax.add_patch(Rectangle((ti - dt / 2, g[1] - 7), dt, 14, fc=col, ec='none', alpha=0.28, zorder=1))
    xs, ys = [], []
    for ti, r in zip(t, rows):
        for o in r['ours']:
            if OURS2GT.get(o[0]) == gid: xs.append(ti); ys.append(o[1])
    ax.scatter(xs, ys, s=3.2, color=col, zorder=3, lw=0)
others = [(ti, o[1]) for ti, r in zip(t, rows) for o in r['ours'] if o[0] not in OURS2GT]
if others: ax.scatter(*zip(*others), s=3.2, color='#555555', zorder=3, lw=0)
for j, tag in FRAMES:
    ax.axvline(j / 5 - TOFF, color='#999999', lw=0.5, ls=(0, (2, 2)), zorder=0); ax.text(j / 5 - TOFF, 66, tag, ha='center', va='bottom', fontsize=5.5, color='#666666')
ax.set_xlim(T0, T1); ax.set_ylim(-100, 64); ax.set_yticks([-90, -45, 0, 45]); ax.set_ylabel('direction (°)', labelpad=1)
ax.tick_params(labelbottom=False)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, fc='#999999', alpha=0.35, ec='none'), plt.Line2D([], [], marker='o', ls='', ms=2.2, color='#444444')]
ax.legend(h, ['ground truth', 'ours (online)'], loc='lower left', fontsize=6, frameon=False, handlelength=1.2, borderaxespad=0.2, ncol=2)
ax.text(T0 - 0.15, 62, 'left', fontsize=4.8, color='#888888', ha='right', va='center'); ax.text(T0 - 0.15, -100, 'right', fontsize=4.8, color='#888888', ha='right', va='center')

# ---- lanes: wearer / ASD / diarization ----
ax2 = fig.add_subplot(gs[2, :], sharex=ax)
Y = {'w': 2.0, 'asd': 1.0, 'dz': 0.0}
for ti, r in zip(t, rows):
    if r['w'] == 1: ax2.add_patch(Rectangle((ti - dt / 2, Y['w'] - 0.32), dt, 0.64, fc=WEAR[1], ec='none', alpha=0.28))
    if r['pw'] > 0.5: ax2.scatter([ti], [Y['w']], s=3.2, color=WEAR[1], lw=0, zorder=3)
    if any(a[2] == 'face' for a in r['asd']): ax2.add_patch(Rectangle((ti - dt / 2, Y['asd'] - 0.22), dt, 0.44, fc='#8C8C8C', ec='none'))
# diarization: merge consecutive windows with the same label set into bars, label each bar once
cur, start = None, None
segs = []
for ti, r in zip(list(t) + [t[-1] + dt], rows + [{'dz': None}]):
    lab = ' '.join(r['dz']) if r['dz'] else None
    if lab != cur:
        if cur is not None: segs.append((start, ti, cur))
        cur, start = lab, ti
for s0, s1, lab in segs:
    ax2.add_patch(Rectangle((s0 - dt / 2, Y['dz'] - 0.22), s1 - s0, 0.44, fc='#BDBDBD', ec='white', lw=0.4))
    if s1 - s0 >= 0.8: ax2.text((s0 + s1) / 2 - dt / 2, Y['dz'], lab.replace('spk', 's'), ha='center', va='center', fontsize=4.6, color='#333333')
ax2.set_ylim(-0.6, 2.6); ax2.set_yticks([Y['dz'], Y['asd'], Y['w']]); ax2.set_yticklabels(['diarization', 'ASD', 'wearer'], fontsize=6.5)
ax2.tick_params(axis='y', length=0, pad=1)
ax2.set_xlabel('time (s)', labelpad=1); ax2.set_xticks([0, 5, 10, 15])
for s in ('top', 'right', 'left'): ax2.spines[s].set_visible(False)
ax2.text(T1, Y['asd'] + 0.33, 'visible faces only', fontsize=5.6, color='#777777', ha='right', va='bottom')
ax2.text(T1, Y['dz'] + 0.33, 'anonymous labels, no direction, offline', fontsize=5.6, color='#777777', ha='right', va='bottom')
for j, tag in FRAMES: ax2.axvline(j / 5 - TOFF, color='#999999', lw=0.5, ls=(0, (2, 2)), zorder=0)

for ext in ('pdf', 'png'): fig.savefig(f'{H}/teaser.{ext}', dpi=400)
print('saved', f'{H}/teaser.pdf')
