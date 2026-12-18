"""Figures for the 11-23 progress report (reads ./data, writes ./figs/*.pdf)."""
import json, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); F = os.path.join(os.path.dirname(D), 'figs')
fm.fontManager.addfont('/System/Library/Fonts/Hiragino Sans GB.ttc')
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e6e5e1', '#ffffff'
COL = {'A': '#2a78d6', 'B': '#eb6834', 'C': '#1baf7a', 'D': '#eda100'}
NAME = {'A': 'A  Zhao 原版', 'B': 'B  DOLPHIN', 'C': 'C  DOLPHIN 随机参数', 'D': 'D  DOLPHIN + 分离器'}
RUN = {'A': 'zhao_repro', 'B': 'B_dolphin', 'C': 'C_dolphin_rand', 'D': 'D_dolphin_sep'}
plt.rcParams.update({'font.family': 'Hiragino Sans GB', 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42,
                     'axes.unicode_minus': False})


def ap(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(y) == 0 or y.sum() == 0: return np.nan
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def curves():
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    for k in 'ABCD':
        p = os.path.join(D, RUN[k], 'log.jsonl')
        if not os.path.exists(p): continue
        L = [json.loads(l) for l in open(p)]
        ep = [l['epoch'] + 1 for l in L]; v = [l['loss'] for l in L]
        ax.plot(ep, v, color=COL[k], lw=2, marker='o', ms=3.5, label=NAME[k])
        b = int(np.argmin(v)); ax.plot(ep[b], v[b], 'o', ms=8, mfc=COL[k], mec=SURF, mew=2, zorder=5)
    ax.set_xlabel('训练轮数'); ax.set_ylabel('验证集 loss（越低越好）')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'curves.pdf')); plt.close(fig)


def direction():
    Z = np.load(os.path.join(D, 'dircheck.npz')); ok = np.isfinite(Z['itd_ms']); vis = ok & (Z['visible'] == 1); off = ok & (Z['visible'] == 0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={'width_ratios': [1.15, 1]})
    h = a1.hexbin(Z['x'][vis], Z['itd_ms'][vis], gridsize=40, cmap='Blues', bins='log', extent=(-1, 1, -0.35, 0.35), mincnt=1, linewidths=0.2)
    a1.set_xlabel('说话人的脸在画面里的左右位置（左 -1，右 +1）'); a1.set_ylabel('声音到左右耳的时间差（毫秒）'); a1.set_ylim(-0.35, 0.35)
    a1.set_title('说话人在画面里：时间差和脸的位置基本一一对应', fontsize=9.5, color=INK)
    bins = np.linspace(-0.6, 0.6, 61)
    for m, k, lab in [(vis, 'A', f'画面内（{vis.sum() / 1000:.0f}k 段）'), (off, 'B', f'画面外（{off.sum() / 1000:.0f}k 段）')]:
        c, e = np.histogram(Z['itd_ms'][m], bins=bins, density=True)
        a2.plot((e[:-1] + e[1:]) / 2, c, color=COL[k], lw=2, label=lab)
    a2.set_xlabel('声音到左右耳的时间差（毫秒）'); a2.set_ylabel('占比'); a2.legend(fontsize=8.5)
    a2.set_title('说话人在画面外：大多在左右两侧', fontsize=9.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'direction.pdf')); plt.close(fig)


def motion():
    m = np.abs(np.load(os.path.join(D, 'motion_test.npz'))['shift_w_per_s'])
    edges = [0, np.nanpercentile(m, 50), np.nanpercentile(m, 75), np.nanpercentile(m, 90), np.inf]
    labels = ['最慢的一半', '中等', '较快', '最快的 10%']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for k in 'ABCD':
        p = os.path.join(D, RUN[k], 'per_sample_test.npz')
        if not os.path.exists(p): continue
        P = np.load(p); fs = P['face_sample'].astype(int); e2, apv = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (m >= lo) & (m < hi); sc = s & (P['n_gt'] > 0) & np.isfinite(P['e2'])
            e2.append(np.nanmean(P['e2'][sc])); fmask = s[fs]; apv.append(ap(P['face_score'][fmask], P['face_label'][fmask]))
        x = np.arange(4)
        a1.plot(x, apv, color=COL[k], lw=2, marker='o', ms=5, label=NAME[k]); a2.plot(x, e2, color=COL[k], lw=2, marker='o', ms=5, label=NAME[k])
    for a, t in [(a1, '判断每张脸在不在说话：AP（越高越好）'), (a2, 'E2：真说话人离最近的报告多远（格，越低越好）')]:
        a.set_xticks(range(4)); a.set_xticklabels(labels, fontsize=8.5); a.set_xlabel('头转得多快（按测试样本分四档）'); a.set_title(t, fontsize=9.5)
    a1.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(F, 'motion.pdf')); plt.close(fig)


if __name__ == '__main__':
    os.makedirs(F, exist_ok=True); curves(); direction(); motion(); print('FIGS', sorted(os.listdir(F)))
