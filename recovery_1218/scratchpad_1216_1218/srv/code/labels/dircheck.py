"""Feasibility of direction labels for every speaker (incl. off-screen) from multi-wearer recordings.

For listener view L and another camera wearer S: windows of 0.48 s where S talks alone - transcript says only S
talks AND S's own near-field mic (his glasses) is active AND L's near-field mic is quiet. In such a window the sound
at L's two ears is S's voice, so the interaural time difference (ITD, GCC-PHAT of L's left/right channels, 200-4000 Hz,
0.25-sample resolution, +-1 ms) is a direction label for S - whether or not S is in L's picture.
Check: when S's face is in L's picture at the window centre, compare ITD with the face's horizontal position.
记什么 (<KEEP>/_qa/dircheck.npz + printed summary): one row per window: conv, L, S, frame, itd_ms, peak, visible, x
怎么用: python -m labels.dircheck [--procs 32]
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np, soundfile as sf
from .common import FPS, conv_info, speech_mask, workdir, video_rows
from .audio import shift

KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')
CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
WIN, NFFT, HOP, UP, MAXMS = 12, 1024, 256, 4, 1.0


def itd(x, sr):
    """x [S, 2] -> (ITD ms, peak sharpness) by GCC-PHAT averaged over STFT frames, band 200-4000 Hz."""
    w = np.hanning(NFFT); n = 1 + (len(x) - NFFT) // HOP
    if n < 4: return np.nan, 0.0
    idx = np.arange(NFFT)[None] + HOP * np.arange(n)[:, None]
    L, R = np.fft.rfft(x[idx, 0] * w, axis=1), np.fft.rfft(x[idx, 1] * w, axis=1)
    G = L * np.conj(R); G = (G / (np.abs(G) + 1e-12)).mean(0)
    f = np.fft.rfftfreq(NFFT, 1 / sr); G[(f < 200) | (f > 4000)] = 0
    cc = np.fft.irfft(G, n=NFFT * UP); m = int(MAXMS / 1000 * sr * UP)
    cc = np.concatenate([cc[-m:], cc[:m + 1]]); k = int(np.argmax(cc))
    return (k - m) / (sr * UP) * 1000, float(cc[k] / (np.abs(cc).mean() + 1e-12))


def faces_of(conv, L):
    d = os.path.join(CACHE, conv, f'P{L}', 'meta.npz')
    if not os.path.exists(d): return None
    m = np.load(d); return {k: m[k] for k in m.files}


def run(conv):
    try:
        ci = conv_info(conv); cams, persons = ci['cams'], ci['persons']
        n = int(ci['duration'] * FPS)
        az = np.load(workdir(conv) + '/audio.npz')
        lag = {p: int(az[f'lag{p}']) if f'lag{p}' in az.files else 0 for p in cams}
        talk = {q: speech_mask(ci['segments'][q], n) for q in persons}
        vad = {p: az[f'd{p}'][1][:n] > 0.5 for p in cams}
        rows = []
        for L in cams:
            x, sr = sf.read(ci['videos'][L]['wav'], dtype='float32', always_2d=True)
            if x.shape[1] < 2: continue
            tv = {q: shift(talk[q], lag[L], False) for q in persons}
            vv = {p: shift(vad[p], lag[L], False) for p in cams}
            meta = faces_of(conv, L)
            for S in cams:
                if S == L: continue
                others = np.zeros(n, bool)
                for q in persons:
                    if q != S: others |= tv[q]
                for k0 in range(0, n - WIN, WIN):
                    sl = slice(k0, k0 + WIN)
                    if not (tv[S][sl].all() and not others[sl].any() and vv[S][sl].mean() >= 0.75 and vv[L][sl].mean() <= 0.1):
                        continue
                    a, b = int(k0 / FPS * sr), int((k0 + WIN) / FPS * sr)
                    t, pk = itd(x[a:b, :2], sr)
                    kc = k0 + WIN // 2; vis, xn = 0, np.nan
                    if meta is not None:
                        for ti in range(len(meta['tid'])):
                            f0, ln = int(meta['f0'][ti]), int(meta['len'][ti])
                            if meta['note'][ti] == 0 and int(meta['identity'][ti]) == S and f0 <= kc < f0 + ln:
                                bx = meta['boxes'][meta['off'][ti] + kc - f0]; W = max(int(meta['W']), 1)
                                vis, xn = 1, float((bx[0] + bx[2]) / 2 / W * 2 - 1); break
                    rows.append((L, S, kc, t, pk, vis, xn))
        return conv, rows, None
    except Exception as e:
        return conv, [], repr(e)[:200]


def main():
    a = argparse.ArgumentParser(); a.add_argument('--procs', type=int, default=32); a = a.parse_args()
    convs = sorted({v['conversation_id'] for v in video_rows()})
    C, rows, errs = [], [], {}
    with Pool(a.procs) as pool:
        for conv, r, e in pool.imap_unordered(run, convs):
            if e: errs[conv] = e
            for x in r: C.append(conv); rows.append(x)
    R = np.array(rows, float); d = os.path.join(KEEP, '_qa'); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 'dircheck.npz'), conv=np.array(C), L=R[:, 0], S=R[:, 1], frame=R[:, 2], itd_ms=R[:, 3],
             peak=R[:, 4], visible=R[:, 5], x=R[:, 6])
    from scipy.stats import spearmanr
    ok = np.isfinite(R[:, 3]); vis = ok & (R[:, 5] == 1); good = vis & (R[:, 4] >= np.median(R[ok, 4]))
    rho = spearmanr(R[vis, 3], R[vis, 6]).correlation; rho_g = spearmanr(R[good, 3], R[good, 6]).correlation
    sgn = np.sign(rho); side = vis & (np.abs(R[:, 6]) > 0.3)
    agree = float(np.mean(np.sign(R[side, 3]) * sgn == np.sign(R[side, 6])))
    print(json.dumps({'windows_S_alone': int(ok.sum()), 'seconds': round(ok.sum() * WIN / FPS), 'visible_frac': round(float(vis.sum() / ok.sum()), 3),
                      'offscreen_windows': int((ok & (R[:, 5] == 0)).sum()), 'spearman_itd_vs_x_visible': round(float(rho), 3),
                      'spearman_sharp_peaks_half': round(float(rho_g), 3), 'left_right_agreement_|x|>0.3': round(agree, 3),
                      'n_side_windows': int(side.sum()), 'errors': errs}), flush=True)


if __name__ == '__main__':
    main()
