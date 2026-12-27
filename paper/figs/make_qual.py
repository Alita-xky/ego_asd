"""Qualitative figure (Sec. 4.3, Fig. 3), laid out like the ASD / AVIS papers (TalkNet, AVTrack, Jiang CVPR22): rows =
ground truth, TalkNet, DiariZen + TalkNet, ours; columns = five moments (1 / 4 / 8 / 14 / 18 s) of one real EasyCom test
stretch (EC_S02_R0, from k = 9250; same session and colours as the teaser: EasyCom ids 7 / 3 / 5 = A / B / C).
In each frame: a box in the person's colour around every face the method reports as speaking; a tag with an arrow at the
left / right edge for every speaker reported OUT of view, on that side, with the azimuth (head-centred, left positive);
a purple "Wearer" tag when the wearer is reported speaking. Grey = an identity that is none of A / B / C. Each method cell
gets a green check when every ground-truth speaker is reported with the right identity within 20 deg (HOTA threshold),
nothing else is reported, and the wearer is reported exactly when he speaks; a red cross otherwise (correct()).
Prediction ids -> people: majority over the whole recording within 20 deg (qual_dump_m3.py).
Data: qual_data/EC_S02_R0_9250/{data.json (qual_dump_m3.py), boxes.json (qual_boxes_m3.py), wearer.json (qual_wearer_m3.py:
[gt, ours, DiariZen + TalkNet] wearer flags per window), frames at 1 fps (m3 ec/frames5)}.
Rows = the Table 1 runs: TalkNet = ASDOt_talknet_ft_m3, DiariZen + TalkNet = std_dzt_talknet_ft_m3 (per-window labels from
std_rows.py --save_pred 1, name std_dzt_talknet_ft_m3_pv, DER 38.35 = Table 1), ours = C2Lc_on.
记什么: qual.pdf / qual.png.  怎么用: ~/ego_asd/.venv/bin/python make_qual.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); DD = f'{H}/qual_data/EC_S02_R0_9250'
INK, MUTE = '#262A30', '#8A9099'
VIEW_RGB = (0.80, 0.87, 0.96)
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 7, 'text.color': INK, 'pdf.fonttype': 42})
d = json.load(open(f'{DD}/data.json')); K0 = d['k0']; byk = {r['k']: r for r in d['rows']}
boxes = {int(k): v for k, v in json.load(open(f'{DD}/boxes.json')).items()}
cal = json.load(open(f'{H}/teaser_data/box2az.json')); FOV_L, FOV_R = cal['fov_left'], cal['fov_right']
PEOPLE = {7: ('A', '#E4743A'), 3: ('B', '#3A78D4'), 5: ('C', '#2A9D68')}
GREY = '#9AA0A8'
TIMES = [1, 4, 8, 14, 18]
METHODS = [('gt', 'Ground\ntruth'), ('tn', 'TalkNet'), ('dzt', 'DiariZen\n+ TalkNet'), ('ours', 'Ours')]
Y0, Y1 = 0.16, 0.84                                   # vertical crop of the frames (faces sit at 0.39-0.65)

# ---------------- layout (inches) ----------------
FW, LAB, RIGHT, CG = 7.0, 0.62, 0.02, 0.045
CW = (FW - LAB - RIGHT - 4 * CG) / 5; IH = CW * (270 * (Y1 - Y0) / 480)
RG, HEAD, LEGH = 0.06, 0.17, 0.22
FH = HEAD + 4 * IH + 3 * RG + LEGH
fig = plt.figure(figsize=(FW, FH))
ax_ = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
wear = {int(k): v for k, v in json.load(open(f'{DD}/wearer.json')).items()}   # [gt, ours, DiariZen + TalkNet]
WEAR = '#8A5CC2'; OK, BAD = '#2E9E5B', '#D64545'
ad = lambda a, b: abs((a - b + 180) % 360 - 180)


def person(m, e):
    """(letter, colour) of a detection / ground-truth entry"""
    if m == 'gt': return PEOPLE.get(e[0], ('?', GREY))
    p = d['map'][m].get(e[0]); return PEOPLE[p] if p in PEOPLE else ('?', GREY)


def correct(m, r, k):
    """a cell is right when every ground-truth speaker is reported with the right identity within 20 deg (the HOTA
    threshold), nothing else is reported, and the wearer is reported exactly when he speaks"""
    gts = [g for g in r['gt'] if g[1] is not None]; dets = r[m]
    w = wear[k][0]; wm = {'tn': 0, 'ours': wear[k][1], 'dzt': wear[k][2]}[m]
    if w != wm: return False
    used = set()
    for g in gts:
        hit = [j for j, e in enumerate(dets) if d['map'][m].get(e[0]) == g[0] and ad(e[1], g[1]) <= 20 and j not in used]
        if not hit: return False
        used.add(hit[0])
    return len(used) == len(dets)


def tag(a, x, y, txt, c, ha):
    a.text(x, y, txt, ha=ha, va='center', color='white', fontsize=6.5, fontweight='bold', zorder=5,
           bbox=dict(boxstyle='round,pad=0.22', fc=c, ec='none'))


for ri, (m, label) in enumerate(METHODS):
    ytop = FH - HEAD - ri * (IH + RG)
    fig.text((LAB - 0.08) / FW, (ytop - IH / 2) / FH, label, ha='right', va='center', fontsize=7, linespacing=1.05)
    for ci, t in enumerate(TIMES):
        k = K0 + 25 * t; r = byk[k]; x = LAB + ci * (CW + CG)
        a = ax_(x, ytop - IH, CW, IH); im = Image.open(f'{DD}/{k // 5:06d}.jpg')
        a.imshow(im, extent=(0, 1, 1, 0), aspect='auto'); a.set_xlim(0, 1); a.set_ylim(Y1, Y0); a.set_axis_off()
        slots = boxes.get(k, [])
        ents = [g for g in r['gt'] if g[1] is not None] if m == 'gt' else r[m]
        side = {'L': 0, 'R': 0}
        for e in ents:
            nm, c = person(m, e); inview = (e[3] == 1) if m == 'gt' else (e[2] == 'face')
            if inview:
                for b, cid, pid in slots:
                    if (pid == e[0]) if m == 'gt' else (str(cid) == e[0]):
                        a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.5, zorder=4))
            else:                                       # out of view: an arrow at the edge on the speaker's side + angle
                sd = 'L' if e[1] > 0 else 'R'; yy = Y0 + (Y1 - Y0) * (0.80 - 0.2 * side[sd]); side[sd] += 1   # low, over the table: no faces there
                if sd == 'L':
                    a.add_patch(Polygon([[0.0, yy], [0.06, yy - 0.085], [0.06, yy + 0.085]], fc=c, ec='none', zorder=5))
                    tag(a, 0.075, yy, f'{nm} {abs(e[1]):.0f}°', c, 'left')
                else:
                    a.add_patch(Polygon([[1.0, yy], [0.94, yy - 0.085], [0.94, yy + 0.085]], fc=c, ec='none', zorder=5))
                    tag(a, 0.925, yy, f'{nm} {abs(e[1]):.0f}°', c, 'right')
        wm = wear[k][0] if m == 'gt' else {'tn': 0, 'ours': wear[k][1], 'dzt': wear[k][2]}[m]
        if wm: tag(a, 0.5, Y0 + (Y1 - Y0) * 0.14, 'Wearer', WEAR, 'center')   # top centre: wall, clear of faces and edge tags
        if m != 'gt':
            ok = correct(m, r, k)
            a.text(0.975, Y0 + 0.03, '✓' if ok else '✗', ha='right', va='top', fontsize=9, fontweight='bold', family='DejaVu Sans',
                   color='white', zorder=6, bbox=dict(boxstyle='circle,pad=0.12', fc=OK if ok else BAD, ec='none'))
        if ri == 0:
            fig.text((x + CW / 2) / FW, (ytop + 0.04) / FH, f'({"abcde"[ci]}) {t} s', ha='center', va='bottom', fontsize=7)

# ---------------- legend ----------------
ly = 0.075; lx = LAB
def item(x, txt, draw, w=0.16):
    a = ax_(x, ly - 0.035, w, 0.12); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_axis_off(); draw(a)
    fig.text((x + w + 0.04) / FW, (ly + 0.025) / FH, txt, ha='left', va='center', fontsize=6.5)
    return x + w + 0.04 + 0.075 * len(txt) * 0.62 + 0.2
for pid, (nm, c) in PEOPLE.items():
    lx = item(lx, nm, lambda a, c=c: a.add_patch(Rectangle((0.15, 0.15), 0.7, 0.7, fill=False, ec=c, lw=1.5)))
lx = item(lx, 'other identity', lambda a: a.add_patch(Rectangle((0.15, 0.15), 0.7, 0.7, fill=False, ec=GREY, lw=1.5)))
lx = item(lx, 'out of view, with azimuth', lambda a: (a.add_patch(Polygon([[0.0, 0.5], [0.3, 0.1], [0.3, 0.9]], fc=GREY, ec='none')), a.add_patch(FancyBboxPatch((0.36, 0.2), 0.6, 0.6, boxstyle='round,pad=0,rounding_size=0.15', fc=GREY, ec='none'))), w=0.22)
lx = item(lx, 'wearer speaks', lambda a: a.add_patch(Rectangle((0.05, 0.25), 0.9, 0.5, fc=WEAR, ec='none')))
lx = item(lx, 'right / wrong', lambda a: (a.add_patch(Circle((0.25, 0.5), 0.22, fc=OK, ec='none')), a.add_patch(Circle((0.75, 0.5), 0.22, fc=BAD, ec='none'))))

fig.savefig(f'{H}/qual.pdf'); fig.savefig(f'{H}/qual.png', dpi=220)
print('saved', FW, round(FH, 2))
