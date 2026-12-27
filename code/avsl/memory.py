"""Memory block, clean version (12-17): WHO speaks (visible people, the wearer, people off-screen) and WHERE, from the
perception outputs. Replaces avsl.ident's many modes for the final system; avsl.ident stays for the old baselines / ablations.

One table per view, one row per person: face identity (avsl.ident_link's face linking gives the row id of every visible
head = op A), voice prototype (WavLM-SV -> learned projection, accumulated while the person speaks alone), last seen
azimuth and the wearer's yaw at that time. A row may be voice-only (heard, never seen; ids -1001, -1002, ..). The wearer: voice only.
Per 0.2 s window, in time order:
  A link    new face tracks -> persons (avsl.ident_link, read as cid)
  B update  a speaking visible face (p_f > t) adds the window's voice to its prototype, the wearer (p_w > t) to his, but
            only when exactly one candidate speaks in the window (mixed audio pollutes); every visible face refreshes
            its last azimuth / yaw
  C name    off-screen speech (p_off > t): the voice is compared with every person NOT visible now; best cosine >= t_voice
            -> that person, else a new voice-only row
  rule      speech nobody claimed (p_speech > t, nothing above t): the voice is compared with EVERY person (visible too)
            and the wearer; best >= t_voice -> that one (a visible match = that face speaks without lip evidence), else
            a new voice-only row
  D merge   a voice-only row whose prototype matches (>= t_voice) a row it never co-occurred with is merged into it;
            windows already output keep their labels (online: no rewriting of the past)
  E where   visible: head-box centre -> azimuth (calibration); off-screen: last azimuth - head turn since (video yaw);
            a row without a last azimuth: the ear pair's GCC-PHAT peak (s1 'gref'), mirrored behind if inside the FOV
Ablation flags (12-27): --name_by direction (op C by the closest remembered direction instead of voice), --name_by none
--fallback 0 (no memory: one anonymous off-screen label, GCC-PHAT direction).
Thresholds: t = 0.5 (speaking, all four outputs), t_merge (op D, chosen on EgoCom val); naming has none (the most similar
candidate; a new voice-only row only when there is no candidate: EgoCom val 12-17, any naming threshold hurts);
face linking has its own (ident_link --t_link 0.25). Experiment flags, not part of the method: --off_dir audio|fuse, --voice_rows 0, --fallback 0,
--merge 0, --solo 0 (update on every speaker).
Inputs: avsl.ident.load (stage-1 export + stage-2 scores + --win window scores + --proj); p_speech = --win column 2 when
the context model has it, else the stage-1 'sp' logit, else max of the candidates. 'gref' = <s1>/<src>_<split>_gref.npy.
Outputs = avsl.ident's: <out>/<name>_<src>.json (DER parts, off-screen naming), <name>_<src>_pred.json (--save_pred, for
avsl.ego4d_der), <name>_<src>_tracks.json (--save_tracks <box2az.json>, for avsl.track_eval).
怎么用: python -m avsl.memory --srcs easycom9 --s1 $R/s1x/C1_s1 --s2 $R/temporal/C1_ctx --win $R/temporal/C1_ctx --proj $R/ident/proj1/proj.pt \\
            --save_tracks $R/ec/trackgt/box2az.json --video_yaw $R/ec/meta9/video_yaw_v2.json --out $R/ident/C1 --name FULL
"""
import argparse, json, os
import numpy as np
from . import joint_zhao as J
from .ident import load, score_view, sig
from .temporal import K
from .zhao_data import itd2deg

R = J.R


def wrap(x): return (x + 180) % 360 - 180


def box_az(cal, box):
    px = float(box[0] + box[2]) / 2 * cal['width']
    return cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']


def audio_az(cal, itd_ms):
    """ear-pair ITD (ms) -> azimuth; an off-screen speaker cannot be inside the field of view, so mirror it behind"""
    az = float(itd2deg(np.array([itd_ms]))[0]); lo, hi = sorted([cal['fov_left'], cal['fov_right']])
    if lo < az < hi: az = float(np.sign(az) * (180 - abs(az))) if az != 0 else 180.0
    return az


def extra_inputs(d, src, split, s1, win):
    """p_speech and the raw GCC-PHAT peak per window (both optional in older exports)"""
    N = len(d['vi']); psp = None
    if win and split == 'test' and os.path.exists(f'{win}/test_{src}/win_test.npz'):
        z = np.load(f'{win}/test_{src}/win_test.npz')
        if z['score'].shape[1] > 2: psp = np.maximum(d['pf'].max(1), np.maximum(d['pw'], d['poff'])); psp[z['sample'].astype(int)] = z['score'][:, 2]; src_sp = 'context'
    if psp is None and os.path.exists(f'{s1}/{src}_{split}_sp.npy'):
        psp = sig(np.asarray(np.load(f'{s1}/{src}_{split}_sp.npy', mmap_mode='r'), np.float32)); src_sp = 'stage1'
    if psp is None: psp = np.maximum(d['pf'].max(1), np.maximum(d['pw'], d['poff'])); src_sp = 'max_of_candidates'
    gref = np.asarray(np.load(f'{s1}/{src}_{split}_gref.npy', mmap_mode='r'), np.float32) if os.path.exists(f'{s1}/{src}_{split}_gref.npy') else None
    d['psp'], d['gref'] = psp, gref; print(f'MEMORY {src} p_speech from {src_sp}, gref {"yes" if gref is not None else "no"}', flush=True)
    return d


class Table:
    """the per-view memory table"""
    def __init__(self, DS, t_voice, t_merge, need_voice=1):
        self.rows, self.DS, self.t_voice, self.t_merge, self.nv = {}, DS, t_voice, t_merge, 0
        self.w = np.zeros(DS); self.wm = 0.0                                   # the wearer's voice
        self.need_voice = need_voice; self.nm = [0, 0]                        # namings, namings with no candidate that has a voice
        self.alias = {}                                                        # merged row -> surviving row (for --relabel)

    def row(self, q, face=True):
        if q not in self.rows: self.rows[q] = dict(proto=np.zeros(self.DS), mass=0.0, az=None, yaw=None, face=face, seen=set(), heard=set())
        return self.rows[q]

    def new_voice(self):
        self.nv += 1; return self.row(-1000 - self.nv, face=False)                # voice-only rows: negative ids (score_view sorts cluster ids)

    def cos(self, e, r):
        if r['mass'] <= 0: return -1.0
        p = r['proto'] / r['mass']; return float(e @ p) / (np.linalg.norm(p) + 1e-6)

    def match(self, e, cands, wearer=False):
        best, bs = None, self.t_voice; self.nm[0] += 1
        if self.need_voice: cands = [q for q in cands if self.rows[q]['mass'] > 0]   # a row never heard cannot be named by voice
        if not cands and not (wearer and self.wm > 0): self.nm[1] += 1
        for q in cands:
            c = self.cos(e, self.rows[q])
            if c >= bs: best, bs = q, c
        if wearer and self.wm > 0:
            p = self.w / self.wm; c = float(e @ p) / (np.linalg.norm(p) + 1e-6)
            if c >= bs: best, bs = 'W', c
        return best

    def add_voice(self, q, e, wgt, k):
        if q == 'W': self.w += wgt * e; self.wm += wgt; return
        r = self.rows[q]; r['proto'] += wgt * e; r['mass'] += wgt; r['heard'].add(k)

    def merge(self, q):
        """op D: a voice-only row q joins the best-matching row it never co-occurred with (face rows preferred)"""
        r = self.rows[q]
        if r['face'] or r['mass'] <= 0: return None
        e = r['proto'] / r['mass']; best, bs = None, self.t_merge
        for q2, r2 in self.rows.items():
            if q2 == q or r2['mass'] <= 0: continue
            if r['heard'] & (r2['seen'] | r2['heard']): continue                # heard while the other was there: two people
            c = self.cos(e, r2) + (1e-3 if r2['face'] else 0.0)                 # face rows preferred on a tie
            if c >= bs: best, bs = q2, c
        if best is None: return None
        r2 = self.rows[best]; r2['proto'] += r['proto']; r2['mass'] += r['mass']; r2['heard'] |= r['heard']
        if r2['az'] is None: r2['az'], r2['yaw'] = r['az'], r['yaw']
        del self.rows[q]; self.alias[q] = best; return best

    def resolve(self, q):
        while q in self.alias: q = self.alias[q]
        return q


def lat(az):
    """fold an azimuth onto the ear axis ([-90, 90]): two ears cannot tell front from back"""
    return float(np.sign(az) * (180 - abs(az))) if abs(az) > 90 else float(az)


def run_view(d, rows, a, cal=None, yaw=None):
    """-> P (predicted label set per window), G (gt), offpred (named off-screen person or None), tracks [[k, dets], ..]"""
    T = Table(d['spk'].shape[1], a.t_voice, a.t_merge, getattr(a, 'need_voice', 1)); t = a.t; turn = getattr(a, 'turn', 0)
    P, G, offpred, L = [], [], [], []
    run = dict(e=None, n=0, k=None, items=[])                                  # current run of named off-screen windows

    def close_run():
        """--turn 2: the whole run gets the name of its last window (= the match of the run's mean voice); not online"""
        if turn == 2 and run['items']:
            fin = run['items'][-1][1]
            for j, old in run['items']:
                if old == fin or old not in P[j]: continue
                P[j].discard(old); P[j].add(fin); offpred[j] = fin
                for x in L[j][1]:
                    if x[0] == str(old) and x[2] == 'off': x[0] = str(fin)
        run.update(e=None, n=0, k=None, items=[])
    for i in rows:
        k = int(d['k'][i]); e = d['spk'][i]; yn = yaw.get(k) if yaw else None
        cont = run['k'] is not None and k == run['k'] + 5
        em = (run['e'] + e) / (run['n'] + 1) if (turn and cont) else e          # --turn: name by the mean voice of the run so far
        gt = {int(q) for q in d['talk'][i] if q >= 0}
        vis = {}
        for s in range(K):
            q = int(d['cid'][i, s])
            if q < 0: continue
            r = T.row(q); r['seen'].add(k); vis[q] = s
            if cal is not None and yn is not None: r['az'], r['yaw'] = box_az(cal, d['box'][i, s]), yn
        pf, pw, poff, psp = d['pf'][i], float(d['pw'][i]), float(d['poff'][i]), float(d['psp'][i])
        pred, sr, spk = set(), {}, []                                           # spk: (label, weight)
        for q, s in vis.items():
            if pf[s] > t: pred.add(q); sr[q] = s; spk.append((q, float(pf[s])))
        if pw > t: pred.add('W'); spk.append(('W', pw))
        op = None
        claim = getattr(a, 'claim', 'off')
        name_by = getattr(a, 'name_by', 'voice')
        if poff > t and name_by == 'none':                                      # 12-27 ablation: no memory, one anonymous off-screen label
            op = -999; pred.add(op); sr[op] = -1
        elif poff > t and claim in ('off', 'invisible'):                        # op C (12-17 version): among people not visible now
            if name_by == 'direction':                                          # 12-27 ablation: the closest remembered direction, no voice
                best, bd = None, 1e9
                if d['gref'] is not None and np.isfinite(d['gref'][i]) and yn is not None:
                    la = lat(float(itd2deg(np.array([float(d['gref'][i])]))[0]))
                    for q in T.rows:
                        r = T.rows[q]
                        if q in vis or r['az'] is None or r['yaw'] is None: continue
                        dd = abs(la - lat(float(wrap(r['az'] - wrap(yn - r['yaw'])))))
                        if dd < bd: best, bd = q, dd
            else: best = T.match(em, [q for q in T.rows if q not in vis])
            if best is None and a.voice_rows: T.new_voice(); best = -1000 - T.nv
            op = best if best is not None else 'U'; pred.add(op); sr[op] = -1; spk.append((op, poff))
        elif poff > t or (a.fallback and psp > t and not pred):                  # 12-18 one rule: speech no face / wearer claimed
            # by voice among everyone who has not claimed this window (visible faces whose lips were silent included,
            # the wearer only when he has not claimed); a visible winner = that face speaks, else the winner is off-screen
            cands = [q for q in T.rows if q not in pred and (claim != 'invisible' or q not in vis)]   # invisible: the fallback never names a visible face or the wearer
            best = T.match(em, cands, wearer='W' not in pred and claim != 'invisible')
            if best is None and a.voice_rows: T.new_voice(); best = -1000 - T.nv
            if best is None: best = 'U'
            w8 = max(poff, psp)
            if best == 'W': pred.add('W'); spk.append(('W', w8))
            elif best in vis: pred.add(best); sr[best] = vis[best]; spk.append((best, w8))
            else: op = best; pred.add(best); sr[best] = -1; spk.append((best, w8))
        if (len(spk) == 1 or not a.solo):                                       # op B (voice)
            for q, wgt in spk:
                if q == 'U' or q == -999: continue
                T.add_voice(q, e, wgt, k)
                if a.merge and q != 'W' and not T.rows[q]['face']:
                    m = T.merge(q)
                    if m is not None and op == q: op = m; pred.discard(q); pred.add(m); sr[m] = sr.pop(q)
        dets = []
        if cal is not None:                                                     # op E
            for q, s in sr.items():
                if q == 'U': continue
                if s >= 0: dets.append([str(q), round(float(box_az(cal, d['box'][i, s])), 2), 'face']); continue
                r = T.rows.get(q) if q != -999 else None; az_m = az_a = None
                if r is not None and r['az'] is not None and r['yaw'] is not None and yn is not None: az_m = float(wrap(r['az'] - wrap(yn - r['yaw'])))
                if d['gref'] is not None and np.isfinite(d['gref'][i]): az_a = audio_az(cal, float(d['gref'][i]))
                if a.off_dir == 'audio': az = az_a
                elif a.off_dir == 'fuse' and az_m is not None and az_a is not None: az = az_m if abs(wrap(az_a - az_m)) > 30 else float(wrap(az_m + wrap(az_a - az_m) / 2))
                else: az = az_m if az_m is not None else az_a
                if az is not None: dets.append([str(q), round(az, 2), 'off'])
        L.append([k, dets]); P.append(pred); G.append(gt); offpred.append(op)
        if op is not None and op != 'U':
            if cont: run['e'] += e; run['n'] += 1
            else: close_run(); run.update(e=e.astype(np.float64).copy(), n=1)
            run['k'] = k; run['items'].append((len(P) - 1, op))
        else: close_run()
    close_run()
    if getattr(a, 'relabel', 0) and T.alias:                                   # offline only: windows of a merged row take the surviving row's id
        for j in range(len(P)):
            if any(x in T.alias for x in P[j]):
                P[j] = {T.resolve(x) if x in T.alias else x for x in P[j]}
                if offpred[j] in T.alias: offpred[j] = T.resolve(offpred[j])
                for x in L[j][1]:
                    try: q0 = int(x[0])
                    except ValueError: continue
                    if q0 in T.alias: x[0] = str(T.resolve(q0))
    nvoice = sum(1 for r in T.rows.values() if not r['face'])
    run_view.stats = [x + y for x, y in zip(getattr(run_view, 'stats', [0, 0, 0]), [len(T.rows), nvoice, T.nv])]
    run_view.nstats = [x + y for x, y in zip(getattr(run_view, 'nstats', [0, 0]), T.nm)]
    print(f'  rows {len(T.rows)} (voice-only left {nvoice}, created {T.nv}) off-dets {sum(1 for _, dd in L for x in dd if x[2] == "off")}', flush=True)
    return P, G, offpred, L


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--split', default='test')
    a.add_argument('--s1', required=True); a.add_argument('--idx', default=''); a.add_argument('--s2', default=''); a.add_argument('--win', default='')
    a.add_argument('--proj', default=f'{R}/ident/proj1/proj.pt'); a.add_argument('--link_suffix', default='')
    a.add_argument('--t', type=float, default=0.5); a.add_argument('--t_voice', type=float, default=-1.0, help='naming: min cosine to name a known person; -1 = always the most similar (EgoCom val 12-17: any threshold hurts)')
    a.add_argument('--t_merge', type=float, default=0.4, help='op D: min cosine to merge a voice-only row into another row')
    a.add_argument('--voice_rows', type=int, default=1); a.add_argument('--fallback', type=int, default=1); a.add_argument('--merge', type=int, default=1); a.add_argument('--solo', type=int, default=1)
    a.add_argument('--off_dir', default='memory', choices=['memory', 'audio', 'fuse'])
    a.add_argument('--name_by', default='voice', choices=['voice', 'direction', 'none'], help='12-27 ablation of op C: direction = the not-visible person whose remembered direction (head turn compensated) is closest to the GCC-PHAT peak on the ear axis; none = no memory: every off-screen window gets one anonymous label with the GCC-PHAT direction (use with --fallback 0)')
    a.add_argument('--turn', type=int, default=0, help='12-18 diag: 0 name every window by its own voice; 1 by the mean voice of the run so far (online); 2 whole run renamed at its end (offline)')
    a.add_argument('--need_voice', type=int, default=1, help='12-18: a row that was never heard is not a naming candidate (0 = old behaviour: could be picked with cosine -1)')
    a.add_argument('--claim', default='off', choices=['off', 'all', 'invisible'], help='12-18: invisible = the fallback names only people not visible (never a visible face or the wearer); off = op C names off-screen speech among people not visible (12-17 spec); all = one rule: unclaimed speech is given by voice to anyone who has not claimed the window, visible faces included')
    a.add_argument('--relabel', type=int, default=0, help='12-18, offline only: when a voice-only row is merged, its earlier windows take the surviving id (online version never rewrites the past)')
    a.add_argument('--save_tracks', default='', help='box2az calibration json -> <name>_<src>_tracks.json'); a.add_argument('--video_yaw', default='')
    a.add_argument('--view_names', default=''); a.add_argument('--save_pred', type=int, default=1)
    a.add_argument('--out', required=True); a.add_argument('--name', default='FULL')
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'; os.makedirs(a.out, exist_ok=True)
    for src in a.srcs.split(','):
        d = load(src, a.split, a.s1, idx, a.s2, a.proj, a.win, 'arc', a.link_suffix); d = extra_inputs(d, src, a.split, a.s1, a.win)
        cal = json.load(open(a.save_tracks)) if a.save_tracks else None; names = None; vyaw = {}
        if cal is not None:
            if a.view_names: names = json.load(open(a.view_names))
            else:
                from .ident_gt import base_of
                V = base_of(src, a.split).views; names = [os.path.basename(os.path.dirname(v.dir)) for v in V]
                if len(names) != len(set(names)): names = [os.path.basename(os.path.dirname(v.dir)) + '/' + os.path.basename(v.dir) for v in V]
            vyaw = json.load(open(a.video_yaw)) if a.video_yaw else {}
        tot, preds, tracks = {}, {}, {}
        for v in np.unique(d['vi']):
            rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]; yaw = None
            if cal is not None:
                if names[int(v)] not in vyaw: raise SystemExit(f'no video yaw for view {names[int(v)]} in {a.video_yaw}')
                yaw = {int(k2): float(v2) for k2, v2 in vyaw[names[int(v)]].items()}
            P, G, op, L = run_view(d, rows, a, cal, yaw); s = score_view(P, G, op, d, rows)
            for k2, v2 in s.items(): tot[k2] = tot.get(k2, 0) + v2
            if cal is not None: tracks[names[int(v)]] = L
            if a.save_pred: preds[int(v)] = [[int(d['k'][i]), sorted(str(x) for x in p)] for i, p in zip(rows, P)]
        m = dict(src=src, split=a.split, args=vars(a), counts=tot,
                 DER=round((tot['miss'] + tot['fa'] + tot['conf']) / max(tot['gt'], 1), 4),
                 miss=round(tot['miss'] / max(tot['gt'], 1), 4), fa=round(tot['fa'] / max(tot['gt'], 1), 4), conf=round(tot['conf'] / max(tot['gt'], 1), 4),
                 off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4), off_recall_known=round(tot['off_known_hit'] / max(tot['off_known'], 1), 4),
                 off_prec=round(tot['off_named_ok'] / max(tot['off_named'], 1), 4), off_named=tot['off_named'])
        json.dump(m, open(f'{a.out}/{a.name}_{src}.json', 'w'), indent=1)
        if a.save_pred: json.dump(preds, open(f'{a.out}/{a.name}_{src}_pred.json', 'w'))
        if cal is not None: json.dump(tracks, open(f'{a.out}/{a.name}_{src}_tracks.json', 'w'))
        m['rows_total'], m['rows_voice_left'], m['rows_voice_created'] = getattr(run_view, 'stats', [0, 0, 0]); run_view.stats = [0, 0, 0]
        m['namings'], m['namings_no_voice'] = getattr(run_view, 'nstats', [0, 0]); run_view.nstats = [0, 0]
        print('MEMORY', src, json.dumps({k2: m[k2] for k2 in ('DER', 'miss', 'fa', 'conf', 'off_recall', 'off_prec', 'off_named', 'rows_total', 'rows_voice_left', 'rows_voice_created', 'namings', 'namings_no_voice')}), flush=True)


if __name__ == '__main__':
    main()
