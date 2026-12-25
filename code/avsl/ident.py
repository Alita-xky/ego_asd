"""Stage 3: identity memory -> WHO is speaking (11-30).

Runs over one view at a time, in time order, with the stage-1 / stage-2 outputs of each 0.2 s window:
  faces   p_f[s]   speaking probability of the head in slot s (stage 2 where available, else stage 1)
  state   p_w, p_off  wearer-speaking / off-screen-speaker probabilities (stage-1 state head, softmax)
  voice   e       WavLM-SV embedding of the window's audio (avsl.spk_feats)
  link    cluster id of each visible head (= a person): --link oracle uses the ground-truth identity of the track
          ("tracks are already grouped", upper bound); --link arc uses avsl.ident_link's automatic face linking
          (<idx>/<src>_<split>_link_arc<suffix>.npz), the real system; --link track = every track its own person;
          --link voice = tracks merged by VOICE only (Ego4D-2022 signature-library style, no face vectors): the
          prototype of a track is the p_f-gated mean of the voice vectors of its windows (whole track, post hoc),
          tracks are merged greedily in order of first window when cos >= t_vlink and they never overlap in time.
Memory per view: one voice prototype per person cluster (sum of e weighted by p_f of that person's head), one for the
wearer (weighted by p_w). A window with p_off > t_off is off-screen speech: its e is compared (cosine) with the
prototypes of every person NOT visible right now; the best one above t_sim is named, else 'U' (unknown / new person).
  --mem voice     the above
  --mem recency   no voice: off-screen speech is given to the person who spoke on screen most recently (baseline)
  --mem none      off-screen speech is always 'U' (what an ASD system without identity does)
  --upd oracle    prototypes built from the ground-truth speaking labels instead of p_f / p_w (upper bound)
Scoring per view at window level (0.2 s): gt set = ident_gt talk; pred set = {W | p_w > t_w} + {cluster of heads
with p_f > t_f} + {named off-screen cluster}. Clusters are mapped to persons by maximum overlap (Hungarian), W fixed.
  DER = (miss + false alarm + confusion) / gt speaker-windows, and the parts that matter for identity:
  off_recall  share of gt off-screen person-windows whose person is in the pred set (named correctly)
  off_prec    share of named off-screen windows that are right
  off_recall_known  the same recall over windows whose person was seen speaking on screen earlier (nameable at all)
记什么: <out>/<name>_<src>.json (metrics, thresholds) + <out>/<name>_<src>_pred.json (--save_pred: per view the predicted
        label set of every window, {view index: [[k, [labels]], ..]}; labels = cluster id, 'W' wearer, 'U' unnamed; avsl.ego4d_der)
怎么用: python -m avsl.ident --srcs egocom,easycom9,ego4d --s2 $R/temporal/T_ctx_regA --mem voice --out $R/ident/runs --name V1
"""
import argparse, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import joint_zhao as J
from .temporal import index_arrays, K, state_probs
from .zhao_data import DIRK, DIRMAX, ITD_MAX, NB, itd2deg, box_itd, woodworth_ms

R = J.R


def sig(x): return 1 / (1 + np.exp(-x))


def load(src, split, s1, idx, s2, proj='', win='', link='oracle', suffix=''):
    ld = lambda n: np.load(f'{s1}/{src}_{split}_{n}.npy', mmap_mode='r')
    fl, st, fvalid = np.asarray(ld('fl'), np.float32), np.asarray(ld('st'), np.float32), np.asarray(ld('fvalid'), bool)
    spk = np.asarray(np.load(f"{J.SPK[src]}{os.environ.get('AVSL_SPK_SUFFIX', '')}/{split}_spk.npy", mmap_mode='r'), np.float32)   # 12-25 _c = online (avsl.spk_causal)
    if proj:                                                         # learned identity space (avsl.ident_train)
        from .ident_train import load_proj
        spk = load_proj(proj)(spk)
    vi, kk, tid = index_arrays(src, split, idx); g = np.load(f'{idx}/{src}_{split}_ident.npz')
    pf = sig(fl) * fvalid
    if s2 and split == 'test':                                   # stage-2 scores replace stage 1 where stage 2 judged
        z = np.load(f'{s2}/test_{src}/per_sample_test.npz'); fs = z['face_score']
        assert 0 <= fs.min() and fs.max() <= 1, ('stage-2 face_score not a probability', fs.min(), fs.max())
        pf[z['face_sample'].astype(int), z['face_slot'].astype(int)] = fs
    sp_ = state_probs(st); pw, poff = sp_[:, 0].copy(), sp_[:, 1].copy()                    # wearer / off-screen probabilities
    if win and split == 'test':                                      # stage-2 per-window heads (temporal --targets win)
        z = np.load(f'{win}/test_{src}/win_test.npz'); sm = z['sample'].astype(int); pw[sm] = z['score'][:, 0]; poff[sm] = z['score'][:, 1]
    spk = spk / (np.linalg.norm(spk, axis=1, keepdims=True) + 1e-6)
    cid = (g['pid'] if link == 'oracle' else np.where(tid >= 0, tid, -1) if link == 'track' or link == 'voice'  # predicted person of each head:
           else np.load(f'{idx}/{src}_{split}_link_arc{suffix}.npz')['cid'])                           # gt / every track its own / face linking
    return dict(pf=pf, pw=pw, poff=poff, spk=spk, vi=vi, k=kk, tid=tid, pid=g['pid'], cid=cid, wpid=g['wpid'], talk=g['talk'],
                yf=np.asarray(ld('flabel'), np.int64), box=np.asarray(ld('box'), np.float32), dr=np.asarray(ld('dr'), np.float32))


def link_voice(d, a):
    """--link voice: cid = track clusters by voice similarity (see module doc) -> [N, K] cluster id per head.
    --link arcvoice: the same merging applied to the face-linked slots (units = avsl.ident_link slots, their
    intervals = the intervals of their tracks) = face linking first, then voice merging of slots that never co-occur."""
    DS = d['spk'].shape[1]; cid = np.full(d['tid'].shape, -1, np.int64); key = d['tid'] if a.link == 'voice' else d['cid']
    for v in np.unique(d['vi']):
        rows = np.where(d['vi'] == v)[0]; tr = {}; un = {}                     # track -> [k0, k1]; unit -> [sum, mass, tracks, heads]
        for i in rows:
            e = d['spk'][i]; pf = d['pf'][i]; k = int(d['k'][i])
            for s in range(K):
                t, u = int(d['tid'][i, s]), int(key[i, s])
                if t < 0 or u < 0: continue
                sp = tr.setdefault(t, [k, k]); sp[0] = min(sp[0], k); sp[1] = max(sp[1], k)
                r = un.setdefault(u, [np.zeros(DS), 0.0, set(), []]); w = float(pf[s] * (pf[s] > a.t_f))
                r[0] += w * e; r[1] += w; r[2].add(t); r[3].append((i, s))
        slots = []                                                                          # [sum, mass, [(k0, k1)]]
        for u in sorted(un, key=lambda u: min(tr[t][0] for t in un[u][2])):
            vs, m, ts, heads = un[u]; ivu = [tuple(tr[t]) for t in ts]; best, bs = -1, a.t_vlink
            if m >= a.m_min:
                for si, (ss, sm, iv) in enumerate(slots):
                    if sm < a.m_min or any(x <= k1 and k0 <= y for x, y in iv for k0, k1 in ivu): continue
                    c = float(vs @ ss) / (np.linalg.norm(vs) * np.linalg.norm(ss) + 1e-9)
                    if c >= bs: best, bs = si, c
            if best < 0: slots.append([vs.copy(), m, list(ivu)]); best = len(slots) - 1
            else: slots[best][0] += vs; slots[best][1] += m; slots[best][2] += ivu
            for i, s in heads: cid[i, s] = best
    return cid


def load_sep(vdir, proj_fn=None):
    """Load DOLPHIN-separated WavLM embeddings for one view -> dict (k, track_idx) -> D-d embedding."""
    sep_path = os.path.join(vdir, 'spk_sep.npy')
    if not os.path.exists(sep_path):
        return None
    emb = np.load(sep_path).astype(np.float32)
    valid = np.load(os.path.join(vdir, 'spk_sep_valid.npy'))
    tids = json.load(open(os.path.join(vdir, 'spk_sep_tid.json')))
    n_grid, Ks, D = emb.shape
    if proj_fn is not None:
        flat = emb.reshape(-1, D)
        flat = proj_fn(flat)
        emb = flat.reshape(n_grid, Ks, -1)
    hop = 5
    lookup = {}
    for gi in range(n_grid):
        k = gi * hop
        for s in range(Ks):
            if valid[gi, s] and tids[gi][s]:
                ti = int(tids[gi][s].split('T')[-1])
                e = emb[gi, s]
                e = e / (np.linalg.norm(e) + 1e-6)
                lookup[(k, ti)] = e
    return lookup


def run_view(d, rows, a, sep=None):
    """rows = sample indices of one view in time order -> per window: predicted labels (list) and gt labels (list)"""
    DS = d['spk'].shape[1]; proto, mass = {}, {}; wsum, wmass = np.zeros(DS), 0.0; last_spk = None
    P, G, offpred, SR = [], [], [], []                                  # SR: label -> face slot (>= 0) or -1 (off-screen)
    n_sep_used = 0
    for i in rows:
        e = d['spk'][i]; vis = {int(q) for q in d['cid'][i] if q >= 0}; w = int(d['wpid'][i])      # vis: predicted persons on screen
        gt = {int(q) for q in d['talk'][i] if q >= 0}; pred = set()
        pf = d['pf'][i]; yf = d['yf'][i]; k = int(d['k'][i])
        if a.upd == 'oracle': wt_f = (yf == 1).astype(np.float32); wt_w = float(w in gt)
        else: wt_f, wt_w = pf * (pf > a.t_f), d['pw'][i] * (d['pw'][i] > a.t_w)      # gated: below threshold adds nothing
        n_spk = int((wt_f > 0).sum()) if a.solo else 0
        sr = {}
        if d['pw'][i] > a.t_w: pred.add('W')
        for s in range(K):
            q = int(d['cid'][i, s])
            if q < 0: continue
            if wt_f[s] > 0 and (not a.solo or n_spk == 1):
                ti = int(d['tid'][i, s])
                e_proto = sep.get((k, ti)) if sep else None
                if e_proto is not None:
                    proto[q] = proto.get(q, np.zeros(DS)) + wt_f[s] * e_proto; n_sep_used += 1
                else:
                    proto[q] = proto.get(q, np.zeros(DS)) + wt_f[s] * e
                mass[q] = mass.get(q, 0.0) + float(wt_f[s])
            if pf[s] > a.t_f: pred.add(q); last_spk = q; sr[q] = s
        wsum += wt_w * e; wmass += wt_w
        op = None
        if d['poff'][i] > a.t_off:
            if a.mem == 'voice':
                best, bs = None, a.t_sim
                for q, m in mass.items():
                    if q in vis or m < a.m_min: continue
                    sm = float(e @ proto[q]) / m / (np.linalg.norm(proto[q] / m) + 1e-6)
                    if sm > bs: best, bs = q, sm
                op = best if best is not None else 'U'
            elif a.mem == 'recency': op = last_spk if last_spk is not None and last_spk not in vis else 'U'
            else: op = 'U'
            pred.add(op); sr[op] = -1
        P.append(pred); G.append(gt); offpred.append(op); SR.append(sr)
    if sep and n_sep_used: print(f'  SEP_PROTO {n_sep_used} face embeddings from separated audio', flush=True)
    return P, G, offpred, SR


def grid_peaks(dr, claimed, t=0.5):
    """grid logits [NB] -> ITDs (ms) of the unclaimed peaks (prob > t, local maxima), strongest first, and the probabilities.
    Bins within +-2 of a visible speaking face's own lag are 'claimed' by that face (explained by the picture) and zeroed."""
    p = sig(np.asarray(dr, np.float64)).copy()
    for b in claimed: p[max(b - 2, 0):b + 3] = 0
    pk = [i for i in range(len(p)) if p[i] > t and p[i] >= p[max(i - 1, 0)] and p[i] >= p[min(i + 1, len(p) - 1)]]
    pk.sort(key=lambda i: -p[i])
    return [(i + 0.5) / len(p) * 2 * ITD_MAX - ITD_MAX for i in pk], p


def dir_deg(dr):
    """direction head output of one window -> azimuth deg (+left): regression = ITD / ITD_MAX; bins = softmax-expected ITD"""
    if len(dr) == 1: itd = float(dr[0]) * ITD_MAX
    else:
        ctr = (np.arange(DIRK) + 0.5) / DIRK * 2 * DIRMAX - DIRMAX; pr = np.exp(dr - dr.max()); pr /= pr.sum(); itd = float(pr @ ctr)
    return float(itd2deg(np.array([itd]))[0])


def claimed_bins(d, i, cal, t_f):
    """grid bins at the own lag of every visible head judged speaking in window i (explained by the picture)"""
    return [int((np.clip(box_itd(cal, float(d['box'][i, s, 0] + d['box'][i, s, 2]) / 2), -ITD_MAX, ITD_MAX) + ITD_MAX) / (2 * ITD_MAX) * NB)
            for s in range(K) if d['tid'][i, s] >= 0 and d['pf'][i, s] > t_f]


def grid_off_prob(d, cal, t_f):
    """--off_from grid (12-04): off-screen speech probability = strongest unclaimed grid peak of the window (any number of
    speakers, localised); the cand head's 'off' output is not used. Returns [N] or None when the run has no grid."""
    if d['dr'].shape[1] != NB: return None
    out = np.zeros(len(d['pf']), np.float32)
    for i in range(len(out)):
        pk, p = grid_peaks(d['dr'][i], claimed_bins(d, i, cal, t_f), t=-1.0)
        out[i] = p.max() if len(p) else 0.0
    return out


def track_dets(d, rows, P, SR, cal, yaw=None, t_grid=0.3):
    """--save_tracks without --spatial: original track assembly from run_view output."""
    L = []; lo, hi = sorted([cal['fov_left'], cal['fov_right']])
    behind = lambda az: (float(np.sign(az) * (180 - abs(az))) if az != 0 else 180.0) if lo < az < hi else az
    for i, pred, sr in zip(rows, P, SR):
        dets = []; grid = len(d['dr'][i]) == NB
        if grid: peaks, probs = grid_peaks(d['dr'][i], claimed_bins(d, i, cal, 0.5))
        for q in pred:
            s = sr.get(q)
            if q == 'W' or s is None: continue
            if s >= 0:
                px = float(d['box'][i, s, 0] + d['box'][i, s, 2]) / 2 * cal['width']
                az = cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']; kind = 'face'
            elif grid:
                kind = 'off'
                if not peaks: peaks = [(int(np.argmax(probs)) + 0.5) / NB * 2 * ITD_MAX - ITD_MAX]
                for j, it in enumerate(peaks[1:]): dets.append([f'{q}+{j + 1}', round(behind(float(itd2deg(np.array([it]))[0])), 2), kind])
                az = behind(float(itd2deg(np.array([peaks[0]]))[0]))
            else:
                az = behind(dir_deg(d['dr'][i])); kind = 'off'
            dets.append([str(q), round(float(az), 2), kind])
        L.append([int(d['k'][i]), dets])
    return L


def spatial_tracker(d, rows, cal, yaw, offpred=None, t_f=0.5, decay=0.95, t_det=0.3):
    """Per-person spatial state tracker (12-04). Each known person carries (azimuth, confidence).
    Visible: azimuth from face-box calibration, confidence = max(pf, old * decay).
    Invisible: azimuth propagated by wearer head-yaw change, confidence *= decay.
    Off-screen: voice memory names the speaker, tracker provides direction.
      - voice names a tracked off-screen person -> emit with tracker direction (even below t_det)
      - otherwise fall back to off-screen persons above t_det"""
    state = {}; L = []; n_off = 0; n_voice = 0
    for idx, i in enumerate(rows):
        k = int(d['k'][i]); cur_yaw = yaw.get(k) if yaw else None; dets = []; vis = set()
        for s in range(K):
            q = int(d['cid'][i, s])
            if q < 0: continue
            vis.add(q)
            px = float(d['box'][i, s, 0] + d['box'][i, s, 2]) / 2 * cal['width']
            az = cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']
            old_conf = state[q][2] if q in state else 0.0
            state[q] = [az, cur_yaw, max(float(d['pf'][i, s]), old_conf * decay)]
            if d['pf'][i, s] > t_f:
                dets.append([str(q), round(float(az), 2), 'face'])
        emitted = set()
        if cur_yaw is not None:
            off_dirs = {}
            for q in list(state):
                if q in vis: continue
                saz, syaw, sconf = state[q]
                if syaw is None: continue
                new_conf = sconf * decay; state[q][2] = new_conf
                dyaw = (cur_yaw - syaw + 180) % 360 - 180
                off_dirs[q] = ((saz - dyaw + 180) % 360) - 180
            op = offpred[idx] if offpred is not None else None
            if op is not None and op != 'U' and op in off_dirs and state[op][2] > t_det * 0.5:
                dets.append([str(op), round(float(off_dirs[op]), 2), 'off'])
                emitted.add(op); n_off += 1; n_voice += 1
            for q, paz in off_dirs.items():
                if q in emitted: continue
                if state[q][2] > t_det:
                    dets.append([str(q), round(float(paz), 2), 'off']); n_off += 1
        L.append([k, dets])
    print(f'SPATIAL_TRACKER {n_off} off-screen dets ({n_voice} voice-confirmed)', flush=True)
    return L


def voice_tracker(d, rows, cal, yaw, offpred, t_f=0.5, off_dir='memory'):
    """12-06 tracker. Every person seen on screen keeps the azimuth and wearer yaw of the last window they were visible.
    Visible: a head with pf > t_f speaks. Off-screen: only in windows where run_view named an off-screen speaker (poff > t_off,
    then voice memory / --mem recency picked a person not on screen); direction = their last azimuth moved by the wearer's
    head turn since then (--off_dir memory) or the strongest unclaimed grid peak (--off_dir audio). No audio evidence, no output."""
    last = {}; L = []; n_off = 0; lo, hi = sorted([cal['fov_left'], cal['fov_right']])
    for idx, i in enumerate(rows):
        k = int(d['k'][i]); y = yaw.get(k); dets = []
        for s in range(K):
            q = int(d['cid'][i, s])
            if q < 0: continue
            px = float(d['box'][i, s, 0] + d['box'][i, s, 2]) / 2 * cal['width']
            az = cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']
            if y is not None: last[q] = (az, y)
            if d['pf'][i, s] > t_f: dets.append([str(q), round(float(az), 2), 'face'])
        op = offpred[idx]; az = None
        if op not in (None, 'U'):
            if off_dir == 'audio':
                pk, p = grid_peaks(d['dr'][i], claimed_bins(d, i, cal, t_f))
                it = pk[0] if pk else (int(np.argmax(p)) + 0.5) / len(p) * 2 * ITD_MAX - ITD_MAX
                az = float(itd2deg(np.array([it]))[0])
                if lo < az < hi: az = float(np.sign(az) * (180 - abs(az))) if az != 0 else 180.0
            elif op in last and y is not None:
                saz, sy = last[op]; az = (saz - ((y - sy + 180) % 360 - 180) + 180) % 360 - 180
        if az is not None: dets.append([str(op), round(float(az), 2), 'off']); n_off += 1
        L.append([k, dets])
    print(f'VOICE_TRACKER {n_off} off-screen dets', flush=True)
    return L


def score_view(P, G, offpred, d, rows):
    """Hungarian map pred clusters -> gt persons (W fixed to the wearer), then window-level DER parts and off-screen stats"""
    w = int(d['wpid'][rows[0]])
    cl = sorted({x for p in P for x in p if x not in ('W', 'U')} | {w}); gp = sorted({x for g in G for x in g})
    C = np.zeros((len(cl), len(gp)))
    for p, g in zip(P, G):
        for x in p:
            if x in ('W', 'U'): continue
            for y in g: C[cl.index(x), gp.index(y)] += 1
    mp = {}
    if len(cl) and len(gp):
        r, c = linear_sum_assignment(-C)
        mp = {cl[i]: gp[j] for i, j in zip(r, c) if C[i, j] > 0}
    mp['W'] = w
    s = dict(gt=0, miss=0, fa=0, conf=0, off_gt=0, off_hit=0, off_known=0, off_known_hit=0, off_named=0, off_named_ok=0, windows=len(P))
    seen_spk = set()
    for p, g, op, i in zip(P, G, offpred, rows):
        pm = {mp.get(x, ('?', x)) for x in p}                       # unmapped clusters / 'U' stay distinct wrong labels
        hit = len(g & pm); s['gt'] += len(g); s['conf'] += min(len(g), len(pm)) - hit
        s['miss'] += max(len(g) - len(pm), 0); s['fa'] += max(len(pm) - len(g), 0)
        vis = {int(q) for q in d['pid'][i] if q >= 0}; off = g - vis - {w}
        for q in off:
            s['off_gt'] += 1; ok = q in pm; s['off_hit'] += ok
            if q in seen_spk: s['off_known'] += 1; s['off_known_hit'] += ok
        if op not in (None, 'U'):
            s['off_named'] += 1; s['off_named_ok'] += mp.get(op, None) in off
        seen_spk |= vis & g
    return s


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--split', default='test')
    a.add_argument('--s1', default=f'{R}/s1x/J4E9_W3_s1'); a.add_argument('--idx', default='')
    a.add_argument('--s2', default='', help='temporal run dir with test_<src>/per_sample_test.npz')
    a.add_argument('--proj', default='', help='avsl.ident_train proj.pt: learned voice identity space instead of raw WavLM-SV')
    a.add_argument('--win', default='', help='temporal --targets win run dir: its wearer / off-screen scores replace the stage-1 state head')
    a.add_argument('--mem', default='voice', choices=['voice', 'recency', 'none']); a.add_argument('--upd', default='pred', choices=['pred', 'oracle'])
    a.add_argument('--link', default='oracle', choices=['oracle', 'arc', 'track', 'voice', 'arcvoice'], help='arc: automatic face linking (avsl.ident_link); track: no linking, every track is a person; voice: tracks merged by voice only (Ego4D-2022 style); arcvoice: face linking, then voice merging of the slots')
    a.add_argument('--link_suffix', default='', help='read <src>_<split>_link_arc<suffix>.npz (ident_link --suffix)')
    a.add_argument('--t_vlink', type=float, default=0.5, help='--link voice: cosine threshold for merging two tracks')
    a.add_argument('--t_f', type=float, default=0.5); a.add_argument('--t_w', type=float, default=0.5); a.add_argument('--t_off', type=float, default=0.5)
    a.add_argument('--t_sim', type=float, default=0.3); a.add_argument('--m_min', type=float, default=1.0); a.add_argument('--solo', type=int, default=0, help='solo-speaker prototype: only accumulate when this face is the sole speaker in the window (cleaner mixed-audio embedding)')
    a.add_argument('--sep_dir', default='', help='view dirs with spk_sep.npy (DOLPHIN-separated WavLM embeddings per face): prototypes built from separated audio, queries from mix')
    a.add_argument('--out', default=f'{R}/ident/runs'); a.add_argument('--name', required=True); a.add_argument('--save_pred', type=int, default=0)
    a.add_argument('--save_tracks', default='', help='12-04: head-box calibration json (avsl.ec_track_gt box2az.json) -> <out>/<name>_<src>_tracks.json for avsl.track_eval')
    a.add_argument('--off_from', default='cand', choices=['cand', 'grid', 'max'], help='12-04 grid runs: off-screen probability from the cand head, the strongest unclaimed grid peak, or their max (needs --save_tracks calibration)')
    a.add_argument('--spatial', default='none', choices=['none', 'oracle', 'video', 'static'], help='spatial tracker: per-person state with yaw-compensated propagation (oracle = mocap, video = ORB, static = no head-turn compensation)')
    a.add_argument('--video_yaw', default='', help='video_yaw.json for --spatial video')
    a.add_argument('--decay', type=float, default=0.95, help='spatial tracker: confidence decay per 0.2s window when invisible')
    a.add_argument('--tracker', default='persist', choices=['persist', 'voice'], help='12-06 voice: off-screen output only on off-screen speech, who = voice memory, where = last azimuth + head turn (no decay / t_det)')
    a.add_argument('--off_dir', default='memory', choices=['memory', 'audio'], help='12-06 --tracker voice: off-screen direction from the last-seen azimuth or from the strongest unclaimed grid peak')
    a.add_argument('--t_det', type=float, default=0.3, help='spatial tracker: off-screen detection threshold on decayed confidence')
    a.add_argument('--view_names', default='', help='json list of view names (bypasses base_of import when NPU is busy)')
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'; os.makedirs(a.out, exist_ok=True)
    for src in a.srcs.split(','):
        d = load(src, a.split, a.s1, idx, a.s2, a.proj, a.win, a.link, a.link_suffix); tot = {}; preds = {}
        if a.link in ('voice', 'arcvoice'): d['cid'] = link_voice(d, a)
        if a.off_from != 'cand':
            g = grid_off_prob(d, json.load(open(a.save_tracks)), a.t_f)
            if g is not None: d['poff'] = g if a.off_from == 'grid' else np.maximum(d['poff'], g); print('OFF_FROM', a.off_from, 'share > t_off', round(float((d['poff'] > a.t_off).mean()), 4), flush=True)
        tracks = {}
        if a.save_tracks:
            cal = json.load(open(a.save_tracks))
            if a.view_names:
                names = json.load(open(a.view_names))
            else:
                from .ident_gt import base_of
                _views = base_of(src, a.split).views
                names = [os.path.basename(os.path.dirname(V.dir)) for V in _views]
                if len(names) != len(set(names)):
                    names = [os.path.basename(os.path.dirname(V.dir)) + "/" + os.path.basename(V.dir) for V in _views]
        if a.spatial == 'oracle' and a.save_tracks:
            from .ec_track_gt import load_run as _load_gt_run
            from scipy.spatial.transform import Rotation as _Rot
        _vyaw = json.load(open(a.video_yaw)) if a.spatial == 'video' and a.video_yaw else {}
        _sep_views = {}
        if a.sep_dir and a.save_tracks:
            _proj_fn = None
            if a.proj:
                from .ident_train import load_proj
                _proj_fn = load_proj(a.proj)
            for vn in names:
                vdir = os.path.join(a.sep_dir, vn, 'P2') if os.path.isdir(os.path.join(a.sep_dir, vn, 'P2')) else os.path.join(a.sep_dir, vn)
                sl = load_sep(vdir, proj_fn=_proj_fn)
                if sl: _sep_views[vn] = sl; print(f'SEP_LOADED {vn}: {len(sl)} entries', flush=True)
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]
            sep = _sep_views.get(names[int(v)]) if a.sep_dir and a.save_tracks else None
            P, G, op, SR = run_view(d, rows, a, sep=sep); s = score_view(P, G, op, d, rows)
            view_yaw = None
            if a.save_tracks and a.spatial == 'oracle':
                name = names[int(v)]; sn, rn = int(name[4:6]), int(name.split('_R')[1]); run = _load_gt_run(sn, rn)
                view_yaw = {}
                for ii in rows:
                    kk = int(d['k'][ii]); i20 = int(round(0.8 * kk)); wp = run['pose'].get((run['wearer'], i20))
                    if wp is None:
                        for dd in range(1, 11):
                            for jj in (i20 - dd, i20 + dd):
                                wp = run['pose'].get((run['wearer'], jj))
                                if wp is not None: break
                            if wp is not None: break
                    if wp is not None: view_yaw[kk] = float(_Rot.from_quat(wp[1]).as_euler('yxz', degrees=True)[0])
            elif a.save_tracks and a.spatial == 'static':
                view_yaw = {int(d['k'][ii]): 0.0 for ii in rows}
            elif a.save_tracks and a.spatial == 'video' and names[int(v)] not in _vyaw:
                raise SystemExit(f'no video yaw for view {names[int(v)]} in {a.video_yaw}')
            elif a.save_tracks and a.spatial == 'video' and names[int(v)] in _vyaw:
                vy = _vyaw[names[int(v)]]; view_yaw = {int(k): v for k, v in vy.items()}
            if a.save_tracks:
                if a.spatial != 'none' and view_yaw:
                    if a.tracker == 'voice': tracks[names[int(v)]] = voice_tracker(d, rows, cal, view_yaw, op, t_f=a.t_f, off_dir=a.off_dir)
                    else: tracks[names[int(v)]] = spatial_tracker(d, rows, cal, view_yaw, offpred=op, t_f=a.t_f, decay=a.decay, t_det=a.t_det)
                else:
                    tracks[names[int(v)]] = track_dets(d, rows, P, SR, cal)
            if a.save_pred: preds[int(v)] = [[int(d['k'][i]), sorted(str(x) for x in p)] for i, p in zip(rows, P)]
            for k2, v2 in s.items(): tot[k2] = tot.get(k2, 0) + v2
        m = dict(src=src, split=a.split, args=vars(a), counts=tot,
                 DER=round((tot['miss'] + tot['fa'] + tot['conf']) / max(tot['gt'], 1), 4),
                 miss=round(tot['miss'] / max(tot['gt'], 1), 4), fa=round(tot['fa'] / max(tot['gt'], 1), 4), conf=round(tot['conf'] / max(tot['gt'], 1), 4),
                 off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4), off_recall_known=round(tot['off_known_hit'] / max(tot['off_known'], 1), 4),
                 off_prec=round(tot['off_named_ok'] / max(tot['off_named'], 1), 4), off_named=tot['off_named'])
        json.dump(m, open(f'{a.out}/{a.name}_{src}.json', 'w'), indent=1)
        if a.save_pred: json.dump(preds, open(f'{a.out}/{a.name}_{src}_pred.json', 'w'))
        if a.save_tracks: json.dump(tracks, open(f'{a.out}/{a.name}_{src}_tracks.json', 'w')); print('TRACKS', f'{a.out}/{a.name}_{src}_tracks.json', flush=True)
        print('IDENT', a.name, src, json.dumps({k2: m[k2] for k2 in ('DER', 'miss', 'fa', 'conf', 'off_recall', 'off_recall_known', 'off_prec', 'off_named')}), flush=True)


if __name__ == '__main__':
    main()
