"""Stage 3 ground truth: WHO is speaking, on the stage-1 sample grid (11-30).

For every sample (view, frame k on the 0.2 s grid; order = avsl.s1_export / avsl.temporal.index_arrays) of one source
and split:
  pid  [N, K]   person id of the head in each face slot (-1 = empty slot, unknown identity or a reflection)
  wpid [N]      person id of the camera wearer of that view
  talk [N, 8]   person ids speaking at frame k by the dataset's own transcript / voice segments, -1 padded; the wearer
                is in it by their own id, people speaking without a visible head are in it too (off-screen speech)
Sources: EgoCom = labels_out/<conv>/frames_P<p>.csv (wearer_speaking, visible_speaking, offscreen_who; per-view clock)
+ meta.npz identity/note; EasyCom = META/timelines.json segments per participant id + meta.npz identity; Ego4D =
v2/annotations/av_{val,train}.json persons' voice_segments (clip seconds) + meta.npz ent '<person>:<track>'.
Also printed: how much off-screen speech there is and how much of it comes from a person who was SEEN speaking on screen
earlier in the same view (= what a voice memory built from on-screen evidence can name at all).
记什么: <idx>/<src>_<split>_ident.npz (pid, wpid, talk) + <idx>/<src>_<split>_ident.json (counts); Ego4D voice segments
        cached as <idx>/ego4d_voice_<json split>.json
怎么用: python -m avsl.ident_gt --srcs egocom,easycom9,ego4d --splits test [--idx $R/s1x/J4E9_W3_s1/idx]
"""
import argparse, csv, json, os
import numpy as np
import labels.common as LC
from . import zhao_data as ZD, train_zhao as T, joint_zhao as J
from .temporal import index_arrays, K

R = J.R
FPS, MAXS = 25, 8


def base_of(src, split):
    c = J.SRC[src]; LC.META, LC.EGO, T.META = c['meta'], c['root'], c['meta']
    return ZD.EgoComZhao(T.split(split), train=False, K=c['K'], cache=c['cache'])


def conv_cam(V):
    return os.path.basename(os.path.dirname(V.dir)), int(os.path.basename(V.dir)[1:])


def egocom_talk(V, out_root=f'{R}/labels_out'):
    conv, p = conv_cam(V); talk = {}
    for r in csv.DictReader(open(f'{out_root}/{conv}/frames_P{p}.csv')):
        s = {int(x) for x in r['offscreen_who'].split()} | {int(x) for x in r['visible_speaking'].split()}
        if r['wearer_speaking'] == '1': s.add(p)
        talk[int(r['frame'])] = s
    return talk, p


def seg_talk(seg, n):
    """{pid: [[s, e], ..]} seconds -> {frame: set(pid)} on the 25 fps clock (frame centre inside a segment)"""
    talk = {}
    for pid, ss in seg.items():
        for s, e in ss:
            for k in range(int(np.ceil(s * FPS - 0.5)), int(np.floor(e * FPS - 0.5)) + 1):
                if 0 <= k < n: talk.setdefault(k, set()).add(int(pid))
    return talk


def easycom_talk(V):
    conv, p = conv_cam(V); tl = json.load(open(os.path.join(LC.META, 'timelines.json')))[conv]
    return seg_talk(tl['segments'], V.n), p


_E4 = {}
def ego4d_voice(split, idx):
    """{clip: {'wearer': pid, 'seg': {pid: [[s, e], ..]}}} from the official json (val = our 'test'; train = train / val)"""
    js = 'val' if split == 'test' else 'train'
    if js in _E4: return _E4[js]
    p = f'{idx}/ego4d_voice_{js}.json'
    if os.path.exists(p): _E4[js] = json.load(open(p)); return _E4[js]
    a = json.load(open(f'{R}/ego4d/v2/annotations/av_{js}.json')); out = {}
    for v in a['videos']:
        for c in v['clips']:
            d = {'wearer': -1, 'seg': {}}
            for q in c['persons']:
                pid = int(q['person_id'])
                if q.get('camera_wearer'): d['wearer'] = pid
                d['seg'][str(pid)] = [[float(s['start_time']), float(s['end_time'])] for s in q['voice_segments']]
            out[c['clip_uid']] = d
    os.makedirs(idx, exist_ok=True); json.dump(out, open(p, 'w')); _E4[js] = out
    return out


def ego4d_talk(V, split, idx):
    conv, _ = conv_cam(V); d = ego4d_voice(split, idx)[conv]
    return seg_talk(d['seg'], V.n), d['wearer']


def run(src, split, idx):
    vi, kk, tid = index_arrays(src, split, idx); base = base_of(src, split); N = len(vi)
    pid = np.full((N, K), -1, np.int64); wpid = np.full(N, -1, np.int64); talk = np.full((N, MAXS), -1, np.int64)
    st = dict(views=len(base.views), windows=N, speech=0, wearer=0, visible_spk=0, offscreen=0, off_seen_before=0,
              off_seen_speaking_before=0, off_never_seen=0, multi=0, wearer_flag_mismatch=0, off_flag_mismatch=0, talk_overflow=0)
    for v in np.unique(vi):
        V = base.views[int(v)]; m = V.m
        if src == 'egocom': tk, w = egocom_talk(V)
        elif src.startswith('easycom'): tk, w = easycom_talk(V)
        elif src.startswith('ego4d'): tk, w = ego4d_talk(V, split, idx)
        else: raise SystemExit(src)
        if src.startswith('ego4d'): tp = np.array([int(e.split(':')[0]) for e in m['ent']], np.int64)      # ego4d_det: matched person or -1
        else: tp = np.where(m['note'] == 0, m['identity'], -1).astype(np.int64)
        rows = np.where(vi == v)[0]; rows = rows[np.argsort(kk[rows])]
        seen, seen_spk = set(), set()
        for i in rows:
            k = int(kk[i]); wpid[i] = w
            ts = tid[i]; ok = ts >= 0; pid[i, ok] = tp[ts[ok] % 1000000]
            s = sorted(tk.get(k, set()))
            if len(s) > MAXS: st['talk_overflow'] += 1; s = s[:MAXS]
            talk[i, :len(s)] = s
            vis = {int(q) for q in pid[i] if q >= 0}; S = set(s)
            st['speech'] += bool(S); st['wearer'] += w in S; st['multi'] += len(S) > 1
            st['visible_spk'] += bool(S & vis)
            off = S - vis - {w}
            st['offscreen'] += bool(off)
            for q in off:
                if q in seen_spk: st['off_seen_speaking_before'] += 1
                elif q in seen: st['off_seen_before'] += 1
                else: st['off_never_seen'] += 1
            st['wearer_flag_mismatch'] += int(m['wearer'][k] == 1) != (w in S)
            st['off_flag_mismatch'] += int(m['offscreen'][k] == 1) != bool(off)
            seen |= vis; seen_spk |= vis & S
    os.makedirs(idx, exist_ok=True)
    np.savez(f'{idx}/{src}_{split}_ident.npz', pid=pid, wpid=wpid, talk=talk)
    st['off_total_person_windows'] = st['off_seen_before'] + st['off_seen_speaking_before'] + st['off_never_seen']
    json.dump(st, open(f'{idx}/{src}_{split}_ident.json', 'w'), indent=1)
    print('IDENT', src, split, json.dumps(st), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--splits', default='test')
    a.add_argument('--idx', default=f'{R}/s1x/J4E9_W3_s1/idx')
    a = a.parse_args()
    for src in a.srcs.split(','):
        for sp in a.splits.split(','):
            run(src, sp, a.idx)
