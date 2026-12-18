"""Audio stage: device sync check + near-field ("own voice is loudest on own glasses") VAD.

记什么 (per conversation, saved to WORK/<conv>/audio.npz + report json):
  - offsets between the wearers' recordings (should be ~0 if EgoCom alignment holds)
  - offset between each wav and the audio track inside its MP4 (wav t=0 must be video t=0)
  - per device band energy L_i(t) at 25 fps and near-field margin d_i(t) = L_i - max_{j!=i} L_j
  - how well d_i separates "i speaks" from "someone else speaks" (AUC, per transcript)
  - sync: each device's constant clock offset vs the transcript (lag{p}, frames; first batch showed 0.04-0.32 s,
    stable over a 25 min take). Found as the shift where the device's own-mic energy best separates "only the
    wearer speaks" from "only others speak". L and d are saved on the TRANSCRIPT clock; transcript time t is
    device/video time t + lag/25 s, so a view's labels are the transcript masks shifted by lag (assemble does it).
  - near-field VAD vs transcript agreement (frame precision / recall / F1)
怎么用: python -m labels.audio <conversation_id>
"""
import json, subprocess, sys
import numpy as np, soundfile as sf
from scipy import signal
from .common import FPS, SR, conv_info, speech_mask, workdir, outdir

HOP = SR // FPS          # 640 samples = 40 ms
MAXLAG = 2 * FPS         # sync search range +-2 s


def load16k(path):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def mp4_audio16k(mp4):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.run([ff, '-v', 'error', '-i', mp4, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def band_energy_db(x, lo=100, hi=4000):
    f, t, Z = signal.stft(x, SR, nperseg=2 * HOP, noverlap=HOP)   # boundary='zeros': frame k centred at k*HOP
    band = (f >= lo) & (f <= hi)
    e = (np.abs(Z[band]) ** 2).sum(0)
    return 10 * np.log10(e + 1e-10)        # frame k <-> time k/25 s


def shift(x, s, fill=0):
    """y[k] = x[k - s] (no wrap-around)."""
    y = np.full_like(x, fill); n = len(x)
    if s >= 0: y[s:] = x[:n - s] if s else x
    else: y[:n + s] = x[-s:]
    return y


def lag_by_envelope(a, b, max_lag_s=2.0):
    """lag (s) such that b(t + lag) ~ a(t); positive lag = b is late. 100 Hz energy envelopes."""
    h = SR // 100
    ea = np.log1p(np.add.reduceat(a[: len(a) // h * h] ** 2, np.arange(0, len(a) // h * h, h)))
    eb = np.log1p(np.add.reduceat(b[: len(b) // h * h] ** 2, np.arange(0, len(b) // h * h, h)))
    n = min(len(ea), len(eb)); ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    L = int(max_lag_s * 100)
    c = signal.correlate(eb, ea, mode='full', method='fft')
    mid = n - 1
    seg = c[mid - L: mid + L + 1]
    k = int(np.argmax(seg)) - L
    peak = float(seg.max() / (np.sqrt((ea ** 2).sum() * (eb ** 2).sum()) + 1e-9))
    return k / 100.0, peak


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def prf(pred, ref):
    tp = (pred & ref).sum(); p = tp / max(pred.sum(), 1); r = tp / max(ref.sum(), 1)
    return float(p), float(r), float(2 * p * r / max(p + r, 1e-9))


def run(conv):
    ci = conv_info(conv)
    cams = ci['cams']
    rep = {'conv': conv, 'persons': ci['persons'], 'cams': cams}
    wav = {p: load16k(ci['videos'][p]['wav']) for p in cams}
    # 1 wav vs its own MP4 audio track
    rep['wav_vs_mp4'] = {}
    for p in cams:
        try:
            m = mp4_audio16k(ci['videos'][p]['mp4'])
            lag, pk = lag_by_envelope(wav[p], m)
            rep['wav_vs_mp4'][p] = {'lag_s': lag, 'peak': round(pk, 3), 'len_wav_s': len(wav[p]) / SR, 'len_mp4_s': len(m) / SR}
        except Exception as e:
            rep['wav_vs_mp4'][p] = {'error': str(e)[:200]}
    # 2 device-to-device offsets (relative to first camera)
    ref = cams[0]
    rep['device_lag_s'] = {}
    for p in cams[1:]:
        lag, pk = lag_by_envelope(wav[ref], wav[p])
        rep['device_lag_s'][p] = {'lag_s': lag, 'peak': round(pk, 3)}
    # 3 energies at 25 fps, aligned to frame grid of the conversation
    n = int(ci['duration'] * FPS)
    L = {}
    for p in cams:
        e = band_energy_db(wav[p])
        L[p] = np.pad(e, (0, max(0, n - len(e))), constant_values=e.min())[:n]
    talk = {p: speech_mask(ci['segments'].get(p, []), n) for p in ci['persons']}
    anyone = np.any([talk[p] for p in ci['persons']], 0)
    # 4 per-device offset vs transcript, then move L onto the transcript clock
    rep['sync'] = {}; lag = {}
    for p in cams:
        oa = np.any([talk[q] for q in ci['persons'] if q != p], 0)
        own, oth = talk[p] & ~oa, ~talk[p] & oa
        if own.sum() < 10 * FPS or oth.sum() < 10 * FPS:
            lag[p] = 0; rep['sync'][p] = {'lag_s': 0.0, 'note': 'too little single-speaker speech'}; continue
        lo = float(L[p].min())
        sc = [(auc(shift(L[p], -g, lo)[own], shift(L[p], -g, lo)[oth]), g) for g in range(-MAXLAG, MAXLAG + 1)]
        a0 = dict((g, a) for a, g in sc)[0]; ab, lag[p] = max(sc)
        rep['sync'][p] = {'lag_s': lag[p] / FPS, 'auc_at_0': round(a0, 3), 'auc_best': round(ab, 3)}
    for p in cams:
        L[p] = shift(L[p], -lag[p], float(L[p].min()))
    rep['nearfield'] = {}
    d = {}
    for p in cams:
        others = [q for q in cams if q != p]
        d[p] = L[p] - np.max([L[q] for q in others], 0) if others else L[p] * 0
        only_p = talk[p] & ~np.any([talk[q] for q in ci['persons'] if q != p], 0)
        other_only = ~talk[p] & anyone
        pos, neg = d[p][only_p], d[p][other_only]
        # threshold: midpoint of medians; VAD = margin above threshold, 5-frame median smoothing
        thr = float((np.median(pos) + np.median(neg)) / 2) if len(pos) and len(neg) else 0.0
        vad = signal.medfilt((d[p] > thr).astype(float), 5) > 0.5
        vad &= L[p] > np.percentile(L[p], 20)          # not in silence
        P, R, F = prf(vad, talk[p])
        rep['nearfield'][p] = {'auc_own_vs_other': round(auc(pos, neg), 3),
                               'median_margin_own_db': round(float(np.median(pos)), 1) if len(pos) else None,
                               'median_margin_other_db': round(float(np.median(neg)), 1) if len(neg) else None,
                               'thr_db': round(thr, 1), 'vad_vs_transcript_P_R_F1': [round(P, 3), round(R, 3), round(F, 3)],
                               'transcript_speech_s': round(talk[p].sum() / FPS, 1), 'vad_speech_s': round(vad.sum() / FPS, 1),
                               'vad_only_s': round((vad & ~talk[p]).sum() / FPS, 1),
                               'transcript_only_s': round((talk[p] & ~vad).sum() / FPS, 1)}
        d[p] = np.stack([d[p], vad.astype(np.float32)])
    np.savez(workdir(conv) + '/audio.npz', **{f'L{p}': L[p] for p in cams}, **{f'd{p}': d[p] for p in cams},
             **{f'lag{p}': np.int64(lag[p]) for p in cams})
    json.dump(rep, open(outdir(conv) + '/audio_report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == '__main__':
    run(sys.argv[1])
