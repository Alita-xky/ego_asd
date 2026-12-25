"""12-22 ONLINE DiariZen (user: "补在线DiariZen+TalkNet这一行"): the same DiariZen models (WavLM-conformer segmentation
BUT-FIT/diarizen-wavlm-large-s80-md-v2 + its wespeaker ResNet34 embedding), but every decision uses only audio up to
0.64 s after the 0.2 s window's centre = our system's look-ahead (avsl/stream.py: half the 1.28 s feature span).

seg  (DiariZen venv, CPU): rolling windows of W = 8 s ending every S = 0.4 s (audio left-padded with W s of zeros, so a
     window never sees audio after its end) -> hard multi-label local segmentation (powerset -> multilabel, 11-frame
     median filter, as DiariZen offline) + one embedding per active local speaker (overlap excluded, as DiariZen
     offline) -> cache <A>/online/<split>/<src>/<vi>.npz
clus (any env with numpy/scipy): incremental clustering of the local speakers, window by window, as diart (Coria et
     al. 2021): Hungarian on cosine distance to the global centroids, a match counts if distance < delta_new, an unmatched
     local speaker active >= rho_update of the window opens a new global speaker, other unmatched ones take the closest
     free centroid; centroids = running sums of the matched long local speakers. A 20 ms frame at time t takes the
     labels of the LATEST window whose end <= t + 0.54 s (the frame lies in a 0.2 s window whose centre is >= t - 0.1)
     -> RTTM <out>/<src>/<vi>.rttm. delta_new is the only new setting: chosen on EgoCom val (as our 0.25 / 0.5).
怎么用: seg : . $A/venv/bin/activate; HF_HOME=$A/hf HF_HUB_OFFLINE=1 python diarizen_online.py seg --split test --part 0 --nparts 24
        clus: python3 diarizen_online.py clus --split test --delta 0.8 --out $A/out/diarizen_on
"""
import argparse, glob, json, os, time
import numpy as np

A = os.environ.get('AO', '/home/ma-user/modelarts/user-job-dir/ego_asd/audio_only')
W, S, LOOK, SR = 8.0, 0.4, 0.54, 16000
TAU_MIN_FR, RHO_UPDATE, MAX_SPK = 1, 0.3, 20


def wav_list(split):
    root = f'{A}/wav' if split == 'test' else f'{A}/wav_{split}'
    return sorted(glob.glob(f'{root}/*/*.wav'), key=lambda f: (f.split('/')[-2], int(os.path.basename(f)[:-4])))


def my_part(splits, part, nparts):
    """(split, wav) pairs of this part: longest first, each to the part with the least audio so far (balanced, deterministic)"""
    fs = sorted(((os.path.getsize(f), sp, f) for sp in splits for f in wav_list(sp)), key=lambda x: (-x[0], x[2])); load = [0] * nparts; mine = []
    for n, sp, f in fs:
        j = int(np.argmin(load)); load[j] += n
        if j == part: mine.append((sp, f))
    return mine


def do_seg(a):
    import torch
    from scipy.io import wavfile
    from scipy.ndimage import median_filter
    from pyannote.audio import Inference
    from diarizen.pipelines.inference import DiariZenPipeline
    torch.set_num_threads(a.threads)
    pipe = DiariZenPipeline.from_pretrained('BUT-FIT/diarizen-wavlm-large-s80-md-v2')
    seg = Inference(pipe._segmentation.model, duration=W, step=S, skip_aggregation=True, batch_size=16, device=torch.device('cpu'))
    emb, min_ns = pipe._embedding, pipe._embedding.min_num_samples
    for split, f in my_part(a.split.split(','), a.part, a.nparts):
        src, vi = f.split('/')[-2], os.path.basename(f)[:-4]; o = f'{A}/online/{split}/{src}/{vi}.npz'
        if os.path.exists(o): continue
        os.makedirs(os.path.dirname(o), exist_ok=True); t = time.time()
        sr, x = wavfile.read(f); assert sr == SR
        x = x.astype(np.float32) / 32768.0; T = len(x) / SR
        st = int(S * SR); tail = (int(np.ceil(len(x) / st)) + 3) * st - len(x)    # zeros after the end (never speech); whole steps -> no ragged last chunk
        xp = np.concatenate([np.zeros(int(W * SR), np.float32), x, np.zeros(tail, np.float32)])
        wav = torch.from_numpy(xp)[None]
        sg = seg({'waveform': wav, 'sample_rate': SR}, soft=False)
        d = median_filter(np.nan_to_num(sg.data), size=(1, 11, 1), mode='reflect').astype(np.uint8)   # (C, F, 4)
        C, F, K = d.shape; N = int(W * SR)
        ends = np.arange(C) * S                                                  # chunk c = original [c*S - W, c*S]
        min_fr = int(np.ceil(F * min_ns / N))
        E = np.full((C, K, 256), np.nan, np.float16); todo = []
        for c in range(C):
            clean = d[c] * (d[c].sum(1, keepdims=True) < 2)
            for k in range(K):
                if d[c, :, k].sum() < TAU_MIN_FR: continue
                m = clean[:, k] if clean[:, k].sum() > min_fr else d[c, :, k]
                todo.append((c, k, m))
        for b in range(0, len(todo), 32):
            B = todo[b:b + 32]; s0 = [int(round(c * S * SR)) for c, _, _ in B]
            wb = torch.stack([wav[0, s:s + N] for s in s0])[:, None]
            mb = torch.from_numpy(np.stack([m for _, _, m in B]).astype(np.float32))
            out = emb(wb, masks=mb)
            for (c, k, _), e in zip(B, out): E[c, k] = e
        np.savez_compressed(o + '.tmp.npz', seg=d, emb=E, ends=ends, T=T, F=F)
        os.replace(o + '.tmp.npz', o)
        print('DZON_SEG', split, src, vi, C, 'chunks', round(T), 's audio', round(time.time() - t), 's', flush=True)
    print('DZON_SEG_PART_DONE', a.part, flush=True)


def cluster(z, delta, rho=RHO_UPDATE, tau=TAU_MIN_FR):
    """window-by-window diart-style assignment -> list of {local speaker: global id} per window"""
    from scipy.optimize import linear_sum_assignment
    d, E = z['seg'], z['emb'].astype(np.float32); C, F, K = d.shape
    cen = []; maps = []
    for c in range(C):
        e = E[c]; ok = ~np.isnan(e).any(1); n = np.linalg.norm(np.where(ok[:, None], e, 0), axis=1)
        act = [k for k in range(K) if ok[k] and n[k] > 0 and d[c, :, k].sum() >= tau]
        lng = {k for k in act if d[c, :, k].mean() >= rho}
        u = {k: e[k] / n[k] for k in act}; mp = {}
        if not cen:
            for k in act: cen.append(u[k].copy()); mp[k] = len(cen) - 1
            maps.append(mp); continue
        if act:
            Cn = np.stack([q / np.linalg.norm(q) for q in cen])
            D = 1 - np.stack([u[k] for k in act]) @ Cn.T
            r, cc = linear_sum_assignment(D)
            mp = {act[i]: int(j) for i, j in zip(r, cc) if D[i, j] < delta}
            missed = [k for k in act if k not in mp]; new = []
            for k in missed:
                if k in lng and len(cen) + len(new) < MAX_SPK: new.append(k)
                else:
                    free = [int(j) for j in np.argsort(D[act.index(k)]) if int(j) not in mp.values()]
                    if free: mp[k] = free[0]
            for k, j in list(mp.items()):
                if k not in missed and k in lng: cen[j] = cen[j] + u[k]
            for k in new: cen.append(u[k].copy()); mp[k] = len(cen) - 1
        maps.append(mp)
    return maps


def emit(z, maps, look=LOOK):
    """20 ms frames -> labels from the latest window with end <= t + LOOK -> RTTM turns"""
    d, ends, T, F = z['seg'], z['ends'], float(z['T']), int(z['F'])
    fs = 0.02; n = int(np.ceil(T / fs)); t = (np.arange(n) + 0.5) * fs
    c = np.searchsorted(ends, t + look, side='right') - 1                      # latest end <= t + look
    lab = {}
    for i in range(n):
        ci = c[i]
        if ci < 0: continue
        f = int((t[i] - (ends[ci] - W)) / W * F)
        if not 0 <= f < F: continue
        for k, g in maps[ci].items():
            if d[ci, f, k]: lab.setdefault(g, np.zeros(n, bool))[i] = True
    turns = []
    for g, m in lab.items():
        x = np.diff(np.r_[0, m.astype(np.int8), 0]); st, en = np.where(x == 1)[0], np.where(x == -1)[0]
        turns += [(s * fs, e * fs, g) for s, e in zip(st, en)]
    return sorted(turns)


def do_clus(a):
    n = 0
    for f in sorted(glob.glob(f'{A}/online/{a.split}/*/*.npz')):
        src, vi = f.split('/')[-2], os.path.basename(f)[:-4]
        if a.srcs and src not in a.srcs.split(','): continue
        z = dict(np.load(f)); turns = emit(z, cluster(z, a.delta, a.rho, a.tau), a.look)
        o = f'{a.out}/{src}/{vi}.rttm'; os.makedirs(os.path.dirname(o), exist_ok=True)
        with open(o, 'w') as w:
            for s, e, g in turns: w.write(f'SPEAKER {src}_{vi} 1 {s:.3f} {e - s:.3f} <NA> <NA> spk{g} <NA> <NA>\n')
        n += 1
    print('DZON_CLUS', a.split, a.delta, a.rho, a.tau, n, 'views ->', a.out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['seg', 'clus']); p.add_argument('--split', default='test')
    p.add_argument('--part', type=int, default=0); p.add_argument('--nparts', type=int, default=1); p.add_argument('--threads', type=int, default=6)
    p.add_argument('--delta', type=float, default=0.8); p.add_argument('--out', default=''); p.add_argument('--srcs', default='')
    p.add_argument('--rho', type=float, default=RHO_UPDATE); p.add_argument('--tau', type=int, default=TAU_MIN_FR)   # 12-25: tuned on EgoCom val with delta, as diart tunes its three
    p.add_argument('--look', type=float, default=LOOK, help='12-25 diagnostic only: allowed look-ahead past the frame (main row: 0.54)')
    a = p.parse_args(); do_seg(a) if a.stage == 'seg' else do_clus(a)
