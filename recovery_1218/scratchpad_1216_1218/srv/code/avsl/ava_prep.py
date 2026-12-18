"""AVA-ActiveSpeaker (Roth et al. 2020) in the avsl cache format: train on AVA train, test on AVA val (the papers' setup).

Input: $AVA/clips/<id>.mp4 = movie seconds 895..1805 (clip time + 895 = AVA timestamp; ava_dl.sh), labels
$AVA/annotations/ava_activespeaker_{train,test}_v1.0/<id>-activespeaker.csv (the "test" folder holds the 33 val movies;
rows: id, t, x1, y1, x2, y2 (0..1), label, entity_id, about 30 rows per second per face).
Per movie:
  faces   the labelled face tracks themselves (entity_id; every method on AVA uses them), put on the 25 fps clock
          k = round((t - 895) * 25); rows of one entity that land on the same k keep the one closest in time; a gap
          > GAP frames starts a new track; shorter gaps are filled (box interpolated, label -1 = unlabelled)
  label   SPEAKING_AUDIBLE = 1, NOT_SPEAKING and SPEAKING_NOT_AUDIBLE = 0 (the official evaluation's positives)
  kps     SCRFD 5 points (labels/faces.py) on every 2nd labelled frame, matched to the labelled box (IoU >= 0.3);
          unmatched frames interpolated within the track (prep.fill_kps); a track with no match at all gets this
          movie's median point layout relative to the box
  samples train movies: labelled frames on the 5-frame grid (5 per second, as EgoCom); val movies: every labelled
          frame (dense, so every row of the official evaluation gets its own score)
  no frames.npy: the DOLPHIN models do not read the full image (zhao_data gives zeros)
Audio = the clip's own track (film mix, mono or stereo; never binaural -> direction input off for AVA).
Splits (video_info.csv): our 'val' = every 10th AVA train movie (sorted ids, 12 movies, epoch choice only), 'train' = the
other 108, 'test' = the 33 AVA val movies.
记什么: $AVSL_CACHE/<id>/P1/{audio16k.npy, mouth.npy, meta.npz (+ samples), gt_rows.npz (per CSV row: t, label, track
        row, csv line)}, $EGO_ROOT/egocom_audio_only/<id>.wav (16 kHz), $EGO_META/parts/<id>.json; --meta writes
        video_info.csv + timelines.json
怎么用: EGO_DEV=npu:4 python -m avsl.ava_prep --shard 0 --nshards 12 ;  python -m avsl.ava_prep --meta
        python -m avsl.ava_prep --check <id>   (draws labelled boxes + mouth crops to $AVA/check/ for eyeballing)
"""
import argparse, csv, glob, json, os, subprocess, time
import numpy as np, cv2

AVA = os.environ.get('AVA', '/home/ma-user/modelarts/user-job-dir/ego_asd/ava')
CACHE = os.environ['AVSL_CACHE']; ROOT = os.environ['EGO_ROOT']; META = os.environ['EGO_META']
FPS, SR16, MS, P, T0, DUR, GAP, STEP = 25, 16000, 96, 1, 895.0, 910.0, 5, 5
LAB = {'SPEAKING_AUDIBLE': 1, 'NOT_SPEAKING': 0, 'SPEAKING_NOT_AUDIBLE': 0}


def movies():
    """[(id, split_folder)] sorted; split_folder 'train' or 'test' (= AVA val)"""
    out = []
    for s in ('train', 'test'):
        for f in sorted(glob.glob(f'{AVA}/annotations/ava_activespeaker_{s}_v1.0/*-activespeaker.csv')):
            out.append((os.path.basename(f)[:-len('-activespeaker.csv')], s))
    return out


def read_rows(vid, s):
    rows = []
    with open(f'{AVA}/annotations/ava_activespeaker_{s}_v1.0/{vid}-activespeaker.csv') as f:
        for i, r in enumerate(csv.reader(f)):
            rows.append((i, float(r[1]), [float(x) for x in r[2:6]], LAB[r[6]], r[7], r[6]))
    return rows


def build_tracks(rows, n, W, H):
    """entity rows -> contiguous tracks on the 25 fps clock; returns T (list of dicts), row_of[(csv line)] = (ti, k)"""
    ents = {}
    for i, t, b, y, e, _ in rows:
        k = int(round((t - T0) * FPS))
        if 0 <= k < n:
            ents.setdefault(e, {}).setdefault(k, []).append((abs(t - T0 - k / FPS), i, b, y))
    T, row_of = [], {}
    for e in sorted(ents):
        ks = sorted(ents[e]); segs = [[ks[0]]]
        for k in ks[1:]:
            (segs[-1].append(k) if k - segs[-1][-1] <= GAP else segs.append([k]))
        for sg in segs:
            f0, ln = sg[0], sg[-1] - sg[0] + 1
            bx = np.full((ln, 4), np.nan, np.float32); y = np.full(ln, -1, np.int8); lab = np.zeros(ln, bool)
            for k in sg:
                c = min(ents[e][k])                                   # the row closest in time to frame k
                bx[k - f0] = np.array(c[2]) * [W, H, W, H]; y[k - f0] = c[3]; lab[k - f0] = True
                for _, i, _, _ in ents[e][k]: row_of[i] = (len(T), k)
            ok = ~np.isnan(bx[:, 0]); idx = np.arange(ln)
            for j in range(4): bx[:, j] = np.interp(idx, idx[ok], bx[ok, j])
            T.append(dict(ent=e, f0=f0, len=ln, boxes=bx, speaking=y, labelled=lab))
    return T, row_of


def run_movie(vid, s, check=False):
    from labels.faces import detect, frames25, iou_mat
    from .prep import fill_kps, mouth_crop
    t0 = time.time(); mp4 = f'{AVA}/clips/{vid}.mp4'
    od = os.path.join(CACHE, vid, f'P{P}'); os.makedirs(od, exist_ok=True)
    cap = cv2.VideoCapture(mp4); W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    n = int(DUR * FPS)
    rows = read_rows(vid, s); T, row_of = build_tracks(rows, n, W, H)
    off = 0
    for t in T: t['off'] = off; off += t['len']
    M = off; by_k = {}
    for ti, t in enumerate(T):
        for j in range(t['len']): by_k.setdefault(t['f0'] + j, []).append(ti)
    lab_k = sorted({t['f0'] + j for t in T for j in np.where(t['labelled'])[0]})
    samples = lab_k if s == 'test' else [k for k in lab_k if k % STEP == 0]
    # audio: 16 kHz, 2 channels (mono films duplicated)
    wav = f'{ROOT}/egocom_audio_only/{vid}.wav'; os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, '-vn', '-ac', '2', '-ar', str(SR16), '-c:a', 'pcm_s16le', wav], check=True)
    import soundfile as sf
    x, sr = sf.read(wav, dtype='int16', always_2d=True); assert sr == SR16
    np.save(od + '/audio16k.npy', x[:, :2])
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
    for k, fr in frames25(mp4, n):
        if k in by_k:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            for ti in by_k[k]:
                t = T[ti]; mouth[t['off'] + k - t['f0']] = mouth_crop(gray, kps[ti][k - t['f0']])
            if check and k == lab_k[min(200, len(lab_k) - 1)]:
                vis = fr.copy()
                for ti in by_k[k]:
                    t = T[ti]; j = k - t['f0']; b = t['boxes'][j].astype(int); c = (0, 0, 255) if t['speaking'][j] == 1 else (0, 255, 0)
                    cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), c, 3)
                    for p in kps[ti][j]: cv2.circle(vis, tuple(p.astype(int)), 4, (255, 255, 0), -1)
                os.makedirs(f'{AVA}/check', exist_ok=True); cv2.imwrite(f'{AVA}/check/{vid}_k{k}.jpg', cv2.resize(vis, (960, int(960 * H / W))))
        if check and k > lab_k[min(400, len(lab_k) - 1)]: break
    mouth.flush()
    if check:
        early = [ti for ti in range(len(T)) if T[ti]['f0'] < lab_k[min(400, len(lab_k) - 1)]][:6]
        idx = [T[ti]['off'] + j for ti in early for j in range(0, min(T[ti]['len'], 40), 8)][:30]
        if idx:
            m = np.concatenate([mouth[idx], np.zeros(((-len(idx)) % 5, MS, MS), np.uint8)])
            cv2.imwrite(f'{AVA}/check/{vid}_mouths.jpg', np.concatenate([np.concatenate(list(m[i:i + 5]), 1) for i in range(0, len(m), 5)], 0))
    boxes = np.concatenate([t['boxes'] for t in T]) if T else np.zeros((1, 4), np.float32)
    spk = np.concatenate([t['speaking'] for t in T]) if T else np.full(1, -1, np.int8)
    z = np.zeros(n, np.int8)
    np.savez(od + '/meta.npz', n=n, step=STEP, W=W, H=H, tid=np.array([f'P{P}_T{i:04d}' for i in range(len(T))]),
             f0=np.array([t['f0'] for t in T], np.int64), len=np.array([t['len'] for t in T], np.int64),
             off=np.array([t['off'] for t in T], np.int64), identity=np.full(len(T), -1, np.int64), note=np.zeros(len(T), np.int64),
             ent=np.array([t['ent'] for t in T]), boxes=boxes, speaking=spk, sound=spk, wearer=z, offscreen=z, wsound=z,
             samples=np.array(samples, np.int64))
    # official-evaluation map: every CSV row -> the track row whose score it gets (-1 = outside the clip)
    tr = np.array([T[row_of[i][0]]['off'] + row_of[i][1] - T[row_of[i][0]]['f0'] if i in row_of else -1 for i, *_ in rows], np.int64)
    np.savez(od + '/gt_rows.npz', line=np.array([r[0] for r in rows]), t=np.array([r[1] for r in rows]),
             label=np.array([r[5] for r in rows]), ent=np.array([r[4] for r in rows]), row=tr)
    nf = [len(by_k.get(k, [])) for k in samples]
    info = {'conv': vid, 'split': s, 'duration': n / FPS, 'W': W, 'H': H, 'rows': len(rows), 'rows_outside': int((tr < 0).sum()),
            'tracks': len(T), 'track_rows': M, 'samples': len(samples), 'faces_at_samples': int(sum(nf)),
            'max_faces': int(max(nf) if nf else 0), 'over_k8': int(sum(max(x - 8, 0) for x in nf)),
            'labelled_pos': int((spk == 1).sum()), 'labelled_neg': int((spk == 0).sum()),
            'det_frames': ndet, 'kps_matched': nmatch, 'kps_fallback_tracks': nfall, 'seconds': round(time.time() - t0)}
    if not check:
        os.makedirs(f'{META}/parts', exist_ok=True); json.dump(info, open(f'{META}/parts/{vid}.json', 'w'))
    print(json.dumps(info), f'det {t_det:.0f}s', flush=True)


def write_meta():
    Pp = [json.load(open(f)) for f in sorted(glob.glob(f'{META}/parts/*.json'))]
    tr = sorted(q['conv'] for q in Pp if q['split'] == 'train'); ours_val = set(tr[::10])
    cols = ['video_id', 'conversation_id', 'video_speaker_id', 'duration_seconds', 'video_name', 'train', 'val', 'test']
    with open(f'{META}/video_info.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, q in enumerate(Pp):
            c = q['conv']; sp = 'test' if q['split'] == 'test' else 'val' if c in ours_val else 'train'
            w.writerow({'video_id': i, 'conversation_id': c, 'video_speaker_id': P, 'duration_seconds': int(np.ceil(q['duration'])),
                        'video_name': c, 'train': str(sp == 'train'), 'val': str(sp == 'val'), 'test': str(sp == 'test')})
    json.dump({q['conv']: {'duration': q['duration'], 'camera_speaker_ids': [P], 'segments': {}} for q in Pp}, open(f'{META}/timelines.json', 'w'))
    for sp in ('train', 'test'):
        Q = [q for q in Pp if q['split'] == sp]; s = lambda k: sum(q[k] for q in Q)
        print(f"{sp}: movies {len(Q)} rows {s('rows')} outside {s('rows_outside')} tracks {s('tracks')} samples {s('samples')} "
              f"faces {s('faces_at_samples')} over_k8 {s('over_k8')} pos {s('labelled_pos')} neg {s('labelled_neg')} "
              f"kps fallback tracks {s('kps_fallback_tracks')} max faces {max(q['max_faces'] for q in Q)}")
    print('our val movies', len(ours_val))


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--meta', action='store_true'); g.add_argument('--check', default='')
    a = g.parse_args()
    if a.meta: write_meta()
    elif a.check:
        run_movie(a.check, dict(movies())[a.check], check=True)
    else:
        C = [m for i, m in enumerate(movies()) if i % a.nshards == a.shard]
        for vid, s in C:
            if os.path.exists(f'{META}/parts/{vid}.json'): continue
            run_movie(vid, s)
        print('SHARD_DONE', a.shard, len(C), flush=True)
