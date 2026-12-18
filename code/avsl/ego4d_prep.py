"""Ego4D audio-visual benchmark (v2, AV subset) in the avsl cache format, like avsl.ava_prep (11-28).

Input: $E4D/v2/annotations/av_{train,val}.json, $E4D/v2/clips/<clip_uid>.mp4 (300 s, 30 fps, 1080p or 720p, 2-ch audio
from the camera's own mics: not an ear pair -> direction input off, as for AVA).
Labels follow the official Ego4D ASD code (EGO4D/audio-visual utils/ground_truth/extract_boxes_and_speakers.py and the
Ego4D TalkNet preprocessing): a head box of person p at clip frame f (the box's 'frame' field) is speaking when
start_frame <= f <= end_frame of one of p's voice_segments. Camera wearer: no boxes (his speech -> 'wearer');
'visual_anchor' tracks skipped (as the Ego4D TalkNet code does; train only, val has none).
Per clip:
  faces   every labelled head box, put on the 25 fps clock k = round(f / 30 * 25) (rows of one track that land on the
          same k keep the one closest in time; a gap > GAP frames starts a new track; shorter gaps are filled with an
          interpolated box, label -1 = unlabelled); entity = '<person>:<track_id>'
  kps     SCRFD 5 points on every 2nd labelled frame matched to the labelled box (IoU >= 0.3), as ava_prep
  samples train clips: labelled frames on the 5-frame grid; val clips: every labelled frame (dense, every box scored)
  wearer  1 where the camera wearer speaks; offscreen 1 where a non-wearer person speaks without a box at that frame
Splits (video_info.csv): 'test' = the 50 av_val clips (the benchmark's val, where results are reported), our 'val' =
every 10th av_train clip (sorted ids, epoch choice only), 'train' = the other av_train clips.
记什么: $AVSL_CACHE/<clip>/P1/{audio16k.npy, mouth.npy, meta.npz (+ samples), gt_rows.npz (per labelled box at 30 fps:
        frame, t, box (0..1), label, entity, track row)}, $EGO_ROOT/egocom_audio_only/<clip>.wav (16 kHz, 2 ch),
        $EGO_META/parts/<clip>.json (incl. box-scale check and channel similarity); --meta writes video_info.csv + timelines.json
怎么用: EGO_DEV=npu:0 python -m avsl.ego4d_prep --shard 0 --nshards 24 ;  python -m avsl.ego4d_prep --meta
        python -m avsl.ego4d_prep --check <clip_uid>   (labelled boxes + mouth crops to $E4D/check/ for eyeballing)
"""
import argparse, glob, json, os, subprocess, time
import numpy as np, cv2

E4D = os.environ.get('E4D', '/home/ma-user/modelarts/user-job-dir/ego_asd/ego4d')
CACHE = os.environ['AVSL_CACHE']; ROOT = os.environ['EGO_ROOT']; META = os.environ['EGO_META']
FPS, SR16, MS, P, SRC_FPS, DUR, GAP, STEP = 25, 16000, 96, 1, 30.0, 300.0, 5, 5


def clips():
    """[(clip_uid, 'train' | 'test', clip annotation)]: av_val clips first (= 'test'), then av_train"""
    out = []
    for f, s in (('val', 'test'), ('train', 'train')):
        D = json.load(open(f'{E4D}/v2/annotations/av_{f}.json'))
        out += sorted(((c['clip_uid'], s, c) for v in D['videos'] for c in v['clips']), key=lambda x: x[0])
    return out


def read_rows(c):
    """official labels: [(i, t_sec, frame30, (x1, y1, x2, y2) px, label, entity, person)], wearer frames, speech per person"""
    speech, wear, rows = {}, set(), []
    for p in c['persons']:
        fr = set()
        for v in p['voice_segments']:
            fr.update(range(max(0, v['start_frame']), v['end_frame'] + 1))
        if p.get('camera_wearer'): wear |= fr
        else: speech[str(p['person_id'])] = fr
    for p in c['persons']:
        if p.get('camera_wearer'): continue
        pid = str(p['person_id'])
        for tr in p['tracking_paths']:
            if 'visual_anchor' in tr['track_id']: continue
            for b in tr['track']:
                f = int(b['frame']); x, y = float(b['x']), float(b['y'])
                rows.append((len(rows), f / SRC_FPS, f, (x, y, x + float(b['width']), y + float(b['height'])),
                             int(f in speech[pid]), f'{pid}:{tr["track_id"]}', pid))
    return rows, wear, speech


def build_tracks(rows, n, W, H):
    """entity rows -> contiguous tracks on the 25 fps clock (as ava_prep.build_tracks, time origin 0)"""
    ents = {}
    for i, t, _, b, y, e, _ in rows:
        k = int(round(t * FPS))
        if 0 <= k < n:
            ents.setdefault(e, {}).setdefault(k, []).append((abs(t - k / FPS), i, b, y))
    T, row_of = [], {}
    for e in sorted(ents):
        ks = sorted(ents[e]); segs = [[ks[0]]]
        for k in ks[1:]:
            (segs[-1].append(k) if k - segs[-1][-1] <= GAP else segs.append([k]))
        for sg in segs:
            f0, ln = sg[0], sg[-1] - sg[0] + 1
            bx = np.full((ln, 4), np.nan, np.float32); y = np.full(ln, -1, np.int8); lab = np.zeros(ln, bool)
            for k in sg:
                c = min(ents[e][k])
                bx[k - f0] = c[2]; y[k - f0] = c[3]; lab[k - f0] = True
                for _, i, _, _ in ents[e][k]: row_of[i] = (len(T), k)
            ok = ~np.isnan(bx[:, 0]); idx = np.arange(ln)
            for j in range(4): bx[:, j] = np.interp(idx, idx[ok], bx[ok, j])
            T.append(dict(ent=e, person=e.split(':')[0], f0=f0, len=ln, boxes=bx, speaking=y, labelled=lab))
    return T, row_of


def run_clip(cid, s, c, check=False):
    from labels.faces import detect, frames25, iou_mat
    from .prep import fill_kps, mouth_crop
    t0 = time.time(); mp4 = f'{E4D}/v2/clips/{cid}.mp4'
    od = os.path.join(CACHE, cid, f'P{P}'); os.makedirs(od, exist_ok=True)
    cap = cv2.VideoCapture(mp4); W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nsrc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    n = int(DUR * FPS)
    rows, wear, speech = read_rows(c); T, row_of = build_tracks(rows, n, W, H)
    bxs = np.array([r[3] for r in rows], np.float32).reshape(-1, 4)
    scale = {'x2_max_over_W': round(float(bxs[:, 2].max() / W), 3) if len(bxs) else None,
             'y2_max_over_H': round(float(bxs[:, 3].max() / H), 3) if len(bxs) else None,
             'frac_outside': round(float(((bxs[:, 2] > W * 1.02) | (bxs[:, 3] > H * 1.02) | (bxs[:, :2] < -0.02 * min(W, H)).any(1)).mean()), 4) if len(bxs) else None}
    off = 0
    for t in T: t['off'] = off; off += t['len']
    M = off; by_k = {}
    for ti, t in enumerate(T):
        for j in range(t['len']): by_k.setdefault(t['f0'] + j, []).append(ti)
    lab_k = sorted({t['f0'] + j for t in T for j in np.where(t['labelled'])[0]})
    samples = lab_k if s == 'test' else [k for k in lab_k if k % STEP == 0]
    # wearer / off-screen speech on the 25 fps clock (a 25 fps frame takes the 30 fps frame nearest its time)
    f30 = np.minimum(np.round(np.arange(n) / FPS * SRC_FPS).astype(int), 8999)
    wearer = np.array([f in wear for f in f30], np.int8)
    vis = {}
    for t in T:
        for j in range(t['len']): vis.setdefault(t['f0'] + j, set()).add(t['person'])
    offscreen = np.array([any(f in fr and p not in vis.get(k, ()) for p, fr in speech.items()) for k, f in enumerate(f30)], np.int8)
    # audio: 16 kHz, 2 channels as recorded (+ how different the two channels are)
    wav = f'{ROOT}/egocom_audio_only/{cid}.wav'; os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, '-vn', '-ac', '2', '-ar', str(SR16), '-c:a', 'pcm_s16le', wav], check=True)
    import soundfile as sf
    x, sr = sf.read(wav, dtype='int16', always_2d=True); assert sr == SR16
    np.save(od + '/audio16k.npy', x[:, :2])
    xf = x[:, :2].astype(np.float64)
    ch = {'ch_corr': round(float(np.corrcoef(xf[:, 0], xf[:, 1])[0, 1]), 4) if xf[:, 0].std() > 0 and xf[:, 1].std() > 0 else None,
          'ch_identical': round(float((x[:, 0] == x[:, 1]).mean()), 4),
          'ch_level_db': round(float(10 * np.log10((xf[:, 0] ** 2).mean() + 1) - 10 * np.log10((xf[:, 1] ** 2).mean() + 1)), 2)}
    del xf
    # pass 1: SCRFD on every 2nd labelled frame, matched to the labelled boxes
    kps = [np.full((t['len'], 5, 2), np.nan, np.float32) for t in T]; rel = []; ndet = nmatch = 0
    det_k = {k for k in lab_k if k % 2 == 0} if not check else set(lab_k[:400:2])
    kmax = max(det_k) if det_k else -1
    for k, fr in frames25(mp4, n):
        if k > kmax: break
        if k not in det_k: continue
        B, S, K = detect(fr); ndet += 1
        if not len(B): continue
        tis = by_k[k]; gb = np.stack([T[ti]['boxes'][k - T[ti]['f0']] for ti in tis])
        iou = iou_mat(gb, B)
        for a in np.argsort(-iou.max(1)):
            b = int(iou[a].argmax())
            if iou[a, b] < 0.3: continue
            ti = tis[a]; kps[ti][k - T[ti]['f0']] = K[b]; iou[:, b] = 0; nmatch += 1
            g = gb[a]; rel.append((K[b] - g[:2]) / np.maximum(g[2:] - g[:2], 1))
    t_det = time.time() - t0
    lay = np.median(np.stack(rel), 0) if rel else \
        np.array([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]], np.float32) / 112
    nfall = 0
    for ti, t in enumerate(T):
        if np.isnan(kps[ti][:, 0, 0]).all():
            b = t['boxes']; kps[ti] = (b[:, None, :2] + lay[None] * (b[:, None, 2:] - b[:, None, :2])).astype(np.float32); nfall += 1
        else:
            kps[ti] = fill_kps(kps[ti])
    # pass 2: mouth crops on every track frame
    mouth = np.lib.format.open_memmap(od + '/mouth.npy', 'w+', np.uint8, (max(M, 1), MS, MS))
    kshow = lab_k[min(200, len(lab_k) - 1)] if lab_k else -1; kend = lab_k[min(400, len(lab_k) - 1)] if lab_k else -1
    for k, fr in frames25(mp4, n):
        if k in by_k:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            for ti in by_k[k]:
                t = T[ti]; mouth[t['off'] + k - t['f0']] = mouth_crop(gray, kps[ti][k - t['f0']])
            if check and k == kshow:
                im = fr.copy()
                for ti in by_k[k]:
                    t = T[ti]; j = k - t['f0']; b = t['boxes'][j].astype(int); col = (0, 0, 255) if t['speaking'][j] == 1 else (0, 255, 0)
                    cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), col, 3)
                    for q in kps[ti][j]: cv2.circle(im, tuple(q.astype(int)), 4, (255, 255, 0), -1)
                os.makedirs(f'{E4D}/check', exist_ok=True); cv2.imwrite(f'{E4D}/check/{cid}_k{k}.jpg', cv2.resize(im, (960, int(960 * H / W))))
        if check and k > kend: break
    mouth.flush()
    if check:
        early = [ti for ti in range(len(T)) if T[ti]['f0'] < kend][:6]
        idx = [T[ti]['off'] + j for ti in early for j in range(0, min(T[ti]['len'], 40), 8)][:30]
        if idx:
            m = np.concatenate([mouth[idx], np.zeros(((-len(idx)) % 5, MS, MS), np.uint8)])
            cv2.imwrite(f'{E4D}/check/{cid}_mouths.jpg', np.concatenate([np.concatenate(list(m[i:i + 5]), 1) for i in range(0, len(m), 5)], 0))
    boxes = np.concatenate([t['boxes'] for t in T]) if T else np.zeros((1, 4), np.float32)
    spk = np.concatenate([t['speaking'] for t in T]) if T else np.full(1, -1, np.int8)
    z = np.zeros(n, np.int8)
    np.savez(od + '/meta.npz', n=n, step=STEP, W=W, H=H, tid=np.array([f'P{P}_T{i:04d}' for i in range(len(T))]),
             f0=np.array([t['f0'] for t in T], np.int64), len=np.array([t['len'] for t in T], np.int64),
             off=np.array([t['off'] for t in T], np.int64), identity=np.full(len(T), -1, np.int64), note=np.zeros(len(T), np.int64),
             ent=np.array([t['ent'] for t in T]), boxes=boxes, speaking=spk, sound=spk, wearer=wearer, offscreen=offscreen, wsound=z,
             samples=np.array(samples, np.int64))
    # evaluation map: every labelled box (30 fps) -> the track row whose score it gets (-1 = outside the 25 fps clock)
    tr = np.array([T[row_of[r[0]][0]]['off'] + row_of[r[0]][1] - T[row_of[r[0]][0]]['f0'] if r[0] in row_of else -1 for r in rows], np.int64)
    np.savez(od + '/gt_rows.npz', frame=np.array([r[2] for r in rows], np.int64), t=np.array([r[1] for r in rows]),
             box=(bxs / [W, H, W, H]).astype(np.float32), label=np.array([r[4] for r in rows], np.int8),
             ent=np.array([r[5] for r in rows]), row=tr)
    nf = [len(by_k.get(k, [])) for k in samples]
    info = {'conv': cid, 'split': s, 'duration': n / FPS, 'W': W, 'H': H, 'src_frames': nsrc, 'rows': len(rows),
            'rows_outside': int((tr < 0).sum()), 'tracks': len(T), 'track_rows': M, 'samples': len(samples),
            'faces_at_samples': int(sum(nf)), 'max_faces': int(max(nf) if nf else 0), 'over_k8': int(sum(max(q - 8, 0) for q in nf)),
            'rows_pos': int(sum(r[4] for r in rows)), 'labelled_pos': int((spk == 1).sum()), 'labelled_neg': int((spk == 0).sum()),
            'wearer_frac': round(float(wearer.mean()), 4), 'offscreen_frac': round(float(offscreen.mean()), 4),
            'missing_voice_segments': c.get('missing_voice_segments'), **scale, **ch,
            'det_frames': ndet, 'kps_matched': nmatch, 'kps_fallback_tracks': nfall, 'seconds': round(time.time() - t0)}
    if not check:
        os.makedirs(f'{META}/parts', exist_ok=True); json.dump(info, open(f'{META}/parts/{cid}.json', 'w'))
    print(json.dumps(info), f'det {t_det:.0f}s', flush=True)


def write_meta():
    import csv
    Pp = [json.load(open(f)) for f in sorted(glob.glob(f'{META}/parts/*.json'))]
    tr = sorted(q['conv'] for q in Pp if q['split'] == 'train'); ours_val = set(tr[::10])
    cols = ['video_id', 'conversation_id', 'video_speaker_id', 'duration_seconds', 'video_name', 'train', 'val', 'test']
    with open(f'{META}/video_info.csv.tmp', 'w', newline='') as f:          # tmp + replace: readers never see a half file
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, q in enumerate(Pp):
            c = q['conv']; sp = 'test' if q['split'] == 'test' else 'val' if c in ours_val else 'train'
            w.writerow({'video_id': i, 'conversation_id': c, 'video_speaker_id': P, 'duration_seconds': int(np.ceil(q['duration'])),
                        'video_name': c, 'train': str(sp == 'train'), 'val': str(sp == 'val'), 'test': str(sp == 'test')})
    os.replace(f'{META}/video_info.csv.tmp', f'{META}/video_info.csv')
    json.dump({q['conv']: {'duration': q['duration'], 'camera_speaker_ids': [P], 'segments': {}} for q in Pp}, open(f'{META}/timelines.json.tmp', 'w'))
    os.replace(f'{META}/timelines.json.tmp', f'{META}/timelines.json')
    for sp in ('train', 'test'):
        Q = [q for q in Pp if q['split'] == sp]
        if not Q: continue
        s = lambda k: sum(q[k] for q in Q)
        print(f"{sp}: clips {len(Q)} rows {s('rows')} pos {s('rows_pos')} outside {s('rows_outside')} tracks {s('tracks')} "
              f"samples {s('samples')} faces {s('faces_at_samples')} over_k8 {s('over_k8')} kps fallback tracks {s('kps_fallback_tracks')} "
              f"max faces {max(q['max_faces'] for q in Q)} box x2/W max {max(q['x2_max_over_W'] or 0 for q in Q)} "
              f"y2/H max {max(q['y2_max_over_H'] or 0 for q in Q)} ch_corr median {np.median([q['ch_corr'] or 1 for q in Q]):.3f} "
              f"identical-channel clips {sum(q['ch_identical'] > 0.99 for q in Q)}")
    print('our val clips', len(ours_val))


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--meta', action='store_true'); g.add_argument('--check', default='')
    a = g.parse_args()
    if a.meta: write_meta()
    elif a.check:
        m = {cid: (s, c) for cid, s, c in clips()}; run_clip(a.check, *m[a.check], check=True)
    else:
        C = [m for i, m in enumerate(clips()) if i % a.nshards == a.shard]
        for cid, s, c in C:
            if os.path.exists(f'{META}/parts/{cid}.json'): continue
            run_clip(cid, s, c)
        print('SHARD_DONE', a.shard, len(C), flush=True)
