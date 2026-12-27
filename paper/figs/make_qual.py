"""Qualitative figure (Sec. 4.3), laid out like the ASD / AVIS papers (TalkNet, AVTrack, Jiang CVPR22): rows = ground truth,
TalkNet, DiariZen + TalkNet, ours; columns = five moments of one real EasyCom test stretch (EC_S02_R0, from k = 9250).
In each frame, a box in the person's colour marks every face the method reports as speaking; under each frame, a 360 deg
direction strip (head-centred, left of the wearer = left of the strip; shaded = camera view) carries a triangle at the
azimuth of every reported speaker, so off-screen speakers show up too (Jiang CVPR22 draws a 360 deg map the same way).
Colours = people (same session and colours as the teaser: EasyCom ids 7 / 3 / 5 = A / B / C), grey = an identity
matched to nobody here. Prediction ids -> people: majority over the whole recording within 20 deg (qual_dump_m3.py).
Data: qual_data/EC_S02_R0_9250/{data.json (qual_dump_m3.py), boxes.json (m3 work/teaser/qual_boxes.py), frames at 1 fps}.
Rows = the Table 1 runs: TalkNet = ASDOt_talknet_ft_m3, DiariZen + TalkNet = std_dzt_talknet_ft_m3, ours = C2Lc_on.
记什么: qual.pdf / qual.png.  怎么用: ~/ego_asd/.venv/bin/python make_qual.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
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
Y0, Y1 = 0.20, 0.80                                   # vertical crop of the frames (faces sit at 0.39-0.65)

# ---------------- layout (inches) ----------------
FW, LAB, RIGHT, CG = 7.0, 0.62, 0.02, 0.045
CW = (FW - LAB - RIGHT - 4 * CG) / 5; IH = CW * (270 * (Y1 - Y0) / 480)
SG, STH, RG, HEAD, LEGH = 0.05, 0.085, 0.07, 0.17, 0.2
TICKH = 0.1                                           # strip tick labels under the last row
RH = IH + SG + STH
FH = HEAD + 4 * RH + 3 * RG + TICKH + LEGH
fig = plt.figure(figsize=(FW, FH))
ax_ = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
s2x = lambda az: (180 - ((az + 180) % 360 - 180)) / 360   # strip: +180 (behind, via the left) at 0 ... -180 at 1


def person(m, e):
    """colour of a detection / ground-truth entry"""
    if m == 'gt': return PEOPLE.get(e[0], ('?', GREY))[1]
    p = d['map'][m].get(e[0]); return PEOPLE[p][1] if p in PEOPLE else GREY


for ri, (m, label) in enumerate(METHODS):
    ytop = FH - HEAD - ri * (RH + RG)
    fig.text((LAB - 0.08) / FW, (ytop - IH / 2 - 0.02) / FH, label, ha='right', va='center', fontsize=7, linespacing=1.05)
    for ci, t in enumerate(TIMES):
        k = K0 + 25 * t; r = byk[k]; x = LAB + ci * (CW + CG)
        # frame + boxes
        a = ax_(x, ytop - IH, CW, IH); im = Image.open(f'{DD}/{k // 5:06d}.jpg')
        a.imshow(im, extent=(0, 1, 1, 0), aspect='auto'); a.set_xlim(0, 1); a.set_ylim(Y1, Y0); a.set_axis_off()
        slots = boxes.get(k, [])
        if m == 'gt':
            for g in r['gt']:
                if g[1] is None or g[3] != 1: continue
                for b, cid, pid in slots:
                    if pid == g[0]: a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=person(m, g), lw=1.4))
        else:
            for e in r[m]:
                if e[2] != 'face': continue
                for b, cid, pid in slots:
                    if str(cid) == e[0]: a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=person(m, e), lw=1.4))
        # the frame is the shaded part of the strip: a faint funnel between them
        fa = ax_(x, ytop - IH - SG, CW, SG); fa.set_xlim(0, 1); fa.set_ylim(0, 1); fa.set_axis_off()
        fa.add_patch(Polygon([[0, 1], [1, 1], [s2x(FOV_R), 0], [s2x(FOV_L), 0]], closed=True, fc=VIEW_RGB, ec='none', alpha=0.45))
        # 360 deg strip
        s = ax_(x, ytop - IH - SG - STH, CW, STH); s.set_xlim(0, 1); s.set_ylim(0, 1); s.set_axis_off()
        s.add_patch(Rectangle((0, 0.0), 1, 1, fc='#F1F3F5', ec='none'))
        s.add_patch(Rectangle((s2x(FOV_L), 0.0), s2x(FOV_R) - s2x(FOV_L), 1, fc=VIEW_RGB, ec='none'))
        for az in (90, 0, -90): s.plot([s2x(az)] * 2, [0, 0.22], color=MUTE, lw=0.4)
        ents = [g for g in r['gt'] if g[1] is not None] if m == 'gt' else r[m]
        for e in ents:
            xx = s2x(e[1]); c = person(m, e)
            s.add_patch(Polygon([[xx - 0.028, 0.92], [xx + 0.028, 0.92], [xx, 0.12]], closed=True, fc=c, ec='none', clip_on=False))
        if ri == 3:
            for az, lab in ((90, '90°'), (0, '0°'), (-90, '−90°')):
                ha = 'center'
                fig.text((x + s2x(az) * CW) / FW, (ytop - IH - SG - STH - 0.02) / FH, lab, ha=ha, va='top', fontsize=5.5, color=MUTE)
        if ri == 0:
            fig.text((x + CW / 2) / FW, (ytop + 0.04) / FH, f'({"abcde"[ci]}) {t} s', ha='center', va='bottom', fontsize=7)

# ---------------- legend ----------------
ly = 0.07; lx = LAB
def item(x, txt, draw, w=0.16):
    a = ax_(x, ly - 0.03, w, 0.11); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_axis_off(); draw(a)
    fig.text((x + w + 0.04) / FW, (ly + 0.025) / FH, txt, ha='left', va='center', fontsize=6.5)
    return x + w + 0.04 + 0.075 * len(txt) * 0.62 + 0.18
for pid, (nm, c) in PEOPLE.items():
    lx = item(lx, nm, lambda a, c=c: a.add_patch(Rectangle((0.15, 0.15), 0.7, 0.7, fill=False, ec=c, lw=1.4)))
lx = item(lx, 'other identity', lambda a: a.add_patch(Rectangle((0.15, 0.15), 0.7, 0.7, fill=False, ec=GREY, lw=1.4)))
lx = item(lx, 'direction of a speaker', lambda a: a.add_patch(Polygon([[0.32, 0.85], [0.68, 0.85], [0.5, 0.2]], fc=INK, ec='none')))
lx = item(lx, 'camera view', lambda a: a.add_patch(Rectangle((0.05, 0.3), 0.9, 0.4, fc=VIEW_RGB, ec='none')))

fig.savefig(f'{H}/qual.pdf'); fig.savefig(f'{H}/qual.png', dpi=220)
print('saved', FW, round(FH, 2))
