"""EasyCom (Donley et al. 2021) in the EgoCom avsl cache format, so the EgoCom models train and test on it unchanged.

One view = one run of consecutive one-minute segments of a Main session (redacted minutes split a session), id
EC_S<ss>_R<r>, camera person P<wearer id>. Everything is put on a 25 fps clock like EgoCom: 25 fps frame k shows the
20 fps video frame round(0.8 k); every 5th 25 fps frame (the training / test samples) is exactly the 20 fps frame 4 j,
so test samples are scored on EasyCom's own annotated frames and boxes.
Labels (no model involved): the human-annotated head boxes with participant IDs (Head_Bounding_Boxes, frame 0 = first
video frame) are the faces; a head is speaking when that participant's voice-activity segment of Speech_Transcriptions
(Start_Frame .. End_Frame, 20 fps) covers the frame; the wearer is the participant with a tracked pose but no close
microphone; offscreen = someone other than the wearer speaks and has no head box in the frame. Mouth crops: SCRFD is run
on every 2nd 20 fps frame, a detection is given to the head box that holds its centre, its 5 points are interpolated over
the track (heads never detected, e.g. seen from behind, get points from fixed head-box proportions).
Audio: channels 5 / 6 of the glasses array are the left / right in-ear binaural mics -> the 2-channel wav the GCC input
reads (48 kHz) and audio16k.npy (DOLPHIN / Whisper / AV-HuBERT). Every video has a participant-photo banner on the left (203-283 px; boxes
are given in banner + video pixels): the rightmost 1920 columns are kept and boxes shifted by the banner width.
记什么:
  $AVSL_CACHE/<view>/P<p>/  audio16k.npy frames.npy mouth.npy meta.npz mouth_check.jpg box_check.jpg (as avsl/prep.py)
  $EGO_ROOT/egocom_audio_only/<view>.wav       binaural 48 kHz float32 (left, right)
  $EGO_OUT/<view>/frames_P<p>.csv, $EGO_OUT/<view>/work/faces_P<p>.npz   (hard_eval inputs)
  $EGO_META/parts/<view>.json -> --meta writes video_info.csv + timelines.json (split = the ASL papers' protocol:
  test sessions 1-3 (Jiang et al. CVPR 2022, Zhao et al. 2023, MuST ECCV 2024); val 4, 12; train 5-11)
怎么用: EGO_DEV=npu:0 python -m avsl.easycom_prep --session 1      (one session, all its runs)
        python -m avsl.easycom_prep --meta
"""
import argparse, csv, glob, json, os, time
import numpy as np, cv2, soundfile as sf
from scipy import signal

EC = os.environ.get('EASYCOM', '/home/ma-user/modelarts/user-job-dir/ego_asd/easycom/data')
CACHE = os.environ['AVSL_CACHE']; ROOT = os.environ['EGO_ROOT']; META = os.environ['EGO_META']; OUT = os.environ['EGO_OUT']
FPS, SFPS, STEP, SR16, MS = 25, 20, 5, 16000, 96
SPLIT = {'test': (1, 2, 3), 'val': (4, 12), 'train': (5, 6, 7, 8, 9, 10, 11)}


def tcode(path):
    mm, ss, ms = os.path.basename(path)[:9].split('-'); return int(mm) * 60 + int(ss) + int(ms) / 1000


def session_runs(s):
    vids = sorted(glob.glob(f'{EC}/Main/Video_Compressed/Session_{s}/*.mp4'), key=tcode)
    runs = []
    for v in vids:
        c = cv2.VideoCapture(v); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); bw = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)) - 1920; c.release()
        if runs and abs(tcode(v) - (runs[-1][-1][1] + runs[-1][-1][2] / SFPS)) < 0.5:
            runs[-1].append((v, tcode(v), n, bw))
        else:
            runs.append([(v, tcode(v), n, bw)])
    return runs


def plist(fr):
    P = fr.get('Participants') or []                                 # a single participant is stored as a dict, not a list
    return [P] if isinstance(P, dict) else P


def ann(kind, s, v):
    f = f'{EC}/Main/{kind}/Session_{s}/{os.path.basename(v)[:-4]}.json'
    return json.loads(open(f, 'rb').read().decode('utf-8', errors='replace')) if os.path.exists(f) else []   # some files are latin-1


def people(s):
    """wearer id: tracked pose but no close microphone."""
    close = {int(f.split('_Participant_ID_')[1][:-4]) for f in glob.glob(f'{EC}/Main/Close_Microphone_Audio/Session_{s}/*.wav')}
    pose = set()
    for f in sorted(glob.glob(f'{EC}/Main/Tracked_Poses/Session_{s}/*.json'))[:2]:
        for fr in json.load(open(f))[:50]:
            pose |= {int(p['Participant_ID']) for p in plist(fr)}
    w = sorted(pose - close)
    assert len(w) == 1, (s, close, pose)
    return w[0], close


def template_kps(b):
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
    return np.array([[x1 + .35 * w, y1 + .45 * h], [x1 + .65 * w, y1 + .45 * h], [x1 + .5 * w, y1 + .6 * h],
                     [x1 + .38 * w, y1 + .75 * h], [x1 + .62 * w, y1 + .75 * h]], np.float32)


def run_view(s, r, segs, wearer, detect):
    from .prep import fill_kps, mouth_crop
    name = f'EC_S{s:02d}_R{r}'; p = wearer
    od = os.path.join(CACHE, name, f'P{p}'); os.makedirs(od, exist_ok=True)
    t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]
    n20 = fo[-1] + segs[-1][2]; dur = n20 / SFPS; n = int(dur * FPS)
    # ---- annotations on the run's 20 fps clock
    heads = {}                                                       # pid -> {i: box}
    vad = {}                                                         # pid -> [(start s, end s)]
    for (v, _, nf, bw), o in zip(segs, fo):                          # boxes are in banner + video pixels: shift by the banner
        for fr in ann('Head_Bounding_Boxes', s, v):
            i = o + int(fr['Frame_Number'])
            if not 0 <= i - o < nf: continue
            for q in plist(fr):
                b = np.array([q['x1'] - bw, q['y1'], q['x2'] - bw, q['y2']], np.float32)
                b[[0, 2]] = np.clip(b[[0, 2]], 0, 1919)
                if b[2] - b[0] >= 4: heads.setdefault(int(q['Participant_ID']), {})[i] = b
    for (v, _, nf, bw), o in zip(segs, fo):
        for u in ann('Speech_Transcriptions', s, v):
            vad.setdefault(int(u['Participant_ID']), []).append(((o + u['Start_Frame']) / SFPS, (o + u['End_Frame'] + 1) / SFPS))
    # ---- audio: in-ear binaural pair (ch 5 left, ch 6 right)
    sr = sf.info(segs[0][0].replace('Video_Compressed', 'Glasses_Microphone_Array_Audio')[:-4] + '.wav').samplerate
    aud = np.zeros((int(round(dur * sr)), 2), np.float32)
    for (v, _, _, _), o in zip(segs, fo):
        x = sf.read(v.replace('Video_Compressed', 'Glasses_Microphone_Array_Audio')[:-4] + '.wav', dtype='float32', always_2d=True)[0][:, 4:6]
        a = int(round(o / SFPS * sr)); m = min(len(x), len(aud) - a); aud[a:a + m] = x[:m]
    os.makedirs(f'{ROOT}/egocom_audio_only', exist_ok=True)
    sf.write(f'{ROOT}/egocom_audio_only/{name}.wav', aud, sr, subtype='FLOAT')
    g = np.gcd(sr, SR16); y = signal.resample_poly(aud, SR16 // g, sr // g, axis=0)
    np.save(od + '/audio16k.npy', np.clip(y * 32767, -32768, 32767).astype(np.int16))

    def frames20():
        for (v, _, nf, _), o in zip(segs, fo):
            cap = cv2.VideoCapture(v); j = 0
            while j < nf:
                ok, img = cap.read()
                if not ok: break
                img = img[:, img.shape[1] - 1920:]                  # drop the participant-photo banner on the left (all sessions)
                yield o + j, img; j += 1
            cap.release()
    # ---- pass 1: SCRFD on every 20 fps frame, detections given to head boxes
    det = {q: {} for q in heads}                                      # pid -> {i: (score, kps)}
    tt = time.time(); H = W = 0
    for i, img in frames20():
        H, W = img.shape[:2]
        hb = [(q, heads[q][i]) for q in heads if i in heads[q]]
        if not hb or i % 2: continue                                 # 10 Hz is enough (points are interpolated); test frames are even
        B, S, K = detect(img)
        for q, b in hb:
            best = None
            for bb, sc, kk in zip(B, S, K):
                cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                if b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and (best is None or sc > best[0]): best = (float(sc), kk)
            if best: det[q][i] = best
    t_det = time.time() - tt
    # ---- 25 fps tracks: frame k <-> 20 fps frame round(0.8 k); box linear between the two 20 fps neighbours
    T, off = [], 0
    for q in sorted(heads):
        if q == wearer: continue
        ks = [k for k in range(n) if int(round(0.8 * k)) in heads[q]]
        runs_k = np.split(np.array(ks, int), np.where(np.diff(ks) != 1)[0] + 1) if ks else []
        for rk in runs_k:
            if not len(rk): continue
            box, kps, dflag, score = [], [], [], []
            for k in rk:
                f = 0.8 * k; a, b2 = int(np.floor(f)), int(np.ceil(f)); i = int(round(f))
                if a in heads[q] and b2 in heads[q]: bx = heads[q][a] + (f - a) * (heads[q][b2] - heads[q][a])
                else: bx = heads[q][i]
                box.append(bx)
                if a in det[q] and b2 in det[q]: kp = det[q][a][1] + (f - a) * (det[q][b2][1] - det[q][a][1])
                elif i in det[q]: kp = det[q][i][1]
                else: kp = np.full((5, 2), np.nan, np.float32)
                kps.append(kp); dflag.append(i in det[q]); score.append(det[q][i][0] if i in det[q] else 0.0)
            kps = np.array(kps, np.float32)
            if np.isnan(kps[:, 0, 0]).all(): kps = np.stack([template_kps(b) for b in box]); nodet = True
            else: kps = fill_kps(kps); nodet = False
            T.append(dict(tid=f'P{p}_T{len(T):03d}', pid=q, f0=int(rk[0]), len=len(rk), off=off, frames=rk, boxes=np.array(box, np.float32),
                          kps=kps, det=np.array(dflag), score=np.array(score, np.float32), nodet=nodet))
            off += len(rk)
    M = off
    spk_at = lambda q, k: any(a <= k / FPS < b for a, b in vad.get(q, []))
    mouth = np.lib.format.open_memmap(od + '/mouth.npy', 'w+', np.uint8, (max(M, 1), MS, MS))
    boxes = np.zeros((max(M, 1), 4), np.float32); spk = np.zeros(max(M, 1), np.int8)
    by_k = {}
    for ti, t in enumerate(T):
        boxes[t['off']:t['off'] + t['len']] = t['boxes']
        for j, k in enumerate(t['frames']):
            spk[t['off'] + j] = int(spk_at(t['pid'], k)); by_k.setdefault(int(k), []).append(ti)
    S_ = (n + STEP - 1) // STEP
    frames = np.lib.format.open_memmap(od + '/frames.npy', 'w+', np.uint8, (S_, 224, 224, 3))
    k_of = {}
    for k in range(n): k_of.setdefault(int(round(0.8 * k)), []).append(k)
    # ---- pass 2: frames + mouth crops on the 25 fps clock
    for i, img in frames20():
        if i not in k_of: continue
        gray = None
        for k in k_of[i]:
            if k % STEP == 0:
                frames[k // STEP] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
            for ti in by_k.get(k, []):
                if gray is None: gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                t = T[ti]; j = k - t['f0']; mouth[t['off'] + j] = mouth_crop(gray, t['kps'][j])
    mouth.flush(); frames.flush()
    others = sorted(q for q in set(vad) | set(heads) if q != wearer)
    rows = []
    for k in range(n):
        vis = {T[ti]['pid'] for ti in by_k.get(k, [])}
        sp = {q for q in others if spk_at(q, k)}
        rows.append({'frame': k, 'wearer_speaking': int(spk_at(wearer, k)), 'offscreen_speaking': int(bool(sp - vis)),
                     'offscreen_who': ' '.join(map(str, sorted(sp - vis))), 'visible_speaking': ' '.join(map(str, sorted(sp & vis))),
                     'wearer_sound': int(spk_at(wearer, k))})
    np.savez(od + '/meta.npz', n=n, step=STEP, W=W, H=H, tid=np.array([t['tid'] for t in T]),
             f0=np.array([t['f0'] for t in T], np.int64), len=np.array([t['len'] for t in T], np.int64),
             off=np.array([t['off'] for t in T], np.int64), identity=np.array([t['pid'] for t in T], np.int64),
             note=np.zeros(len(T), np.int64), boxes=boxes[:M], speaking=spk[:M], sound=spk[:M],
             wearer=np.array([r['wearer_speaking'] for r in rows], np.int8),
             offscreen=np.array([r['offscreen_speaking'] for r in rows], np.int8), wsound=np.array([r['wearer_sound'] for r in rows], np.int8))
    os.makedirs(f'{OUT}/{name}/work', exist_ok=True)
    with open(f'{OUT}/{name}/frames_P{p}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez(f'{OUT}/{name}/work/faces_P{p}.npz', tracks=np.array([dict(frames=t['frames'], boxes=t['boxes'], kps=t['kps'], det=t['det'],
             score=t['score'], asd=np.full(t['len'], np.nan, np.float32)) for t in T], dtype=object))
    # eyeball sheets: mouth crops of the 8 longest detected tracks; one sample frame with boxes (red = speaking)
    big = sorted([t for t in T if not t['nodet']], key=lambda t: -t['len'])[:8]
    if big:
        cv2.imwrite(od + '/mouth_check.jpg', np.vstack([np.hstack([mouth[t['off'] + j] for j in np.linspace(0, t['len'] - 1, 8).astype(int)]) for t in big]))
    kk = max(by_k, key=lambda k: (len(by_k[k]), -k)) if by_k else 0
    img = cv2.cvtColor(frames[kk // STEP], cv2.COLOR_RGB2BGR) if kk % STEP == 0 else None
    for i, im in frames20():
        if i == int(round(0.8 * kk)):
            for ti in by_k.get(kk, []):
                t = T[ti]; j = kk - t['f0']; b = t['boxes'][j].astype(int); c = (0, 0, 255) if spk[t['off'] + j] else (0, 255, 0)
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), c, 3); cv2.putText(im, str(t['pid']), (b[0], b[1] - 8), 0, 1.2, c, 3)
                for x, y2 in t['kps'][j]: cv2.circle(im, (int(x), int(y2)), 4, (255, 0, 0), -1)
            cv2.imwrite(od + '/box_check.jpg', cv2.resize(im, (960, 540))); break
    os.makedirs(f'{META}/parts', exist_ok=True)
    dir_rows(name, p, s, segs, fo, n, wearer, vad, by_k, T)
    split = [k for k, v in SPLIT.items() if s in v][0]
    json.dump({'conv': name, 'p': p, 'n': n, 'duration': dur, 'split': split, 'segments': {str(q): sorted(v) for q, v in vad.items()},
               'minutes': [os.path.basename(v) for v, _, _, _ in segs], 'tracks': len(T), 'face_frames': M, 'det_s': round(t_det)},
              open(f'{META}/parts/{name}.json', 'w'), indent=0)
    print(f'{name}: {n20} frames20 tracks {len(T)} face-frames {M} detected {np.mean([t["det"].mean() for t in T]) if T else 0:.2f} '
          f'det {t_det:.0f}s total {time.time() - tt:.0f}s', flush=True)


def dir_rows(name, p, s, segs, fo, n, wearer, vad, by_k, T):
    """Direction labels for the --aux 2 head, from the OptiTrack poses (EgoCom's came from the other wearers' mics):
    every 12th 25 fps frame where exactly one person other than the wearer speaks and the wearer is silent, the
    speaker's azimuth in the wearer's head frame (+x left, +z forward; pose quaternion = head -> world) is turned into
    a Woodworth ITD (head radius 8.75 cm, front/back folded). Sign is irrelevant (class label learnt from the same
    GCC input). Check printed: Spearman of azimuth vs the speaker's head-box x centre when visible (should be ~ +-1)."""
    from scipy.spatial.transform import Rotation
    from scipy.stats import spearmanr
    pose = {}                                                        # (pid, i20) -> (pos, quat)
    for (v, _, nf, _), o in zip(segs, fo):
        for fr in ann('Tracked_Poses', s, v):
            i = o + int(fr['Frame_Number']) - 1
            for q in plist(fr):
                if not q.get('isUpSideDown'):
                    pose[(int(q['Participant_ID']), i)] = (np.array([q['Position_X'], q['Position_Y'], q['Position_Z']]),
                                                           [q['Quaternion_X'], q['Quaternion_Y'], q['Quaternion_Z'], q['Quaternion_W']])
    spk_at = lambda q, k: any(a <= k / FPS < b for a, b in vad.get(q, []))
    rows, chk = [], []
    for k in range(6, n - 6, 12):
        if spk_at(wearer, k): continue
        sp = [q for q in vad if q != wearer and spk_at(q, k)]
        if len(sp) != 1: continue
        i = int(round(0.8 * k)); a, b = pose.get((wearer, i)), pose.get((sp[0], i))
        if a is None or b is None: continue
        h = Rotation.from_quat(a[1]).inv().apply(b[0] - a[0])
        az = np.arctan2(h[0], h[2]); fold = np.sign(az) * (np.pi - abs(az)) if abs(az) > np.pi / 2 else az
        itd = 0.0875 / 343 * (fold + np.sin(fold)) * 1000
        vis = None
        for ti in by_k.get(k, []):
            if T[ti]['pid'] == sp[0]: vis = T[ti]['boxes'][k - T[ti]['f0']]
        rows.append((name, p, k, itd, int(vis is not None)))
        if vis is not None: chk.append((az, (vis[0] + vis[2]) / 2))
    np.savez(f'{META}/parts/{name}_dir.npz', conv=np.array([r[0] for r in rows]), L=np.array([r[1] for r in rows], int),
             frame=np.array([r[2] for r in rows], int), itd_ms=np.array([r[3] for r in rows], float), visible=np.array([r[4] for r in rows], int))
    rho = spearmanr(*zip(*chk))[0] if len(chk) > 10 else float('nan')
    print(f'{name}: direction rows {len(rows)} visible {len(chk)} spearman(azimuth, box x) {rho:.3f}', flush=True)


def write_array(out):
    """all 6 glasses mics (4 frame-array + 2 in-ear) per view, same clock as the binaural wav -> zhao_data AVSL_ARRAY"""
    os.makedirs(out, exist_ok=True)
    for s in range(1, 13):
        for r, segs in enumerate(session_runs(s)):
            name = f'EC_S{s:02d}_R{r}'; t0 = segs[0][1]; fo = [int(round((t - t0) * SFPS)) for _, t, _, _ in segs]
            dur = (fo[-1] + segs[-1][2]) / SFPS
            wv = lambda v: v.replace('Video_Compressed', 'Glasses_Microphone_Array_Audio')[:-4] + '.wav'
            sr = sf.info(wv(segs[0][0])).samplerate; aud = np.zeros((int(round(dur * sr)), 6), np.float32)
            for (v, _, _, _), o in zip(segs, fo):
                x = sf.read(wv(v), dtype='float32', always_2d=True)[0][:, :6]
                a = int(round(o / SFPS * sr)); m = min(len(x), len(aud) - a); aud[a:a + m] = x[:m]
            sf.write(f'{out}/{name}.wav', aud, sr, subtype='FLOAT')
            b = sf.read(f'{ROOT}/egocom_audio_only/{name}.wav', dtype='float32', always_2d=True)[0]
            print(name, sr, aud.shape, 'binaural match', bool(len(b) == len(aud) and np.array_equal(b, aud[:, 4:6])), flush=True)


def write_meta():
    D = [np.load(f) for f in sorted(glob.glob(f'{META}/parts/*_dir.npz'))]
    np.savez(f'{META}/dircheck.npz', **{c: np.concatenate([d[c] for d in D]) for c in ('conv', 'L', 'frame', 'itd_ms', 'visible')})
    P = [json.load(open(f)) for f in sorted(glob.glob(f'{META}/parts/*.json'))]
    cols = ['video_id', 'conversation_id', 'video_speaker_id', 'duration_seconds', 'video_name', 'train', 'val', 'test']
    with open(f'{META}/video_info.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, q in enumerate(P):
            w.writerow({'video_id': i, 'conversation_id': q['conv'], 'video_speaker_id': q['p'], 'duration_seconds': int(q['duration']),
                        'video_name': q['conv'], **{s: str(q['split'] == s) for s in ('train', 'val', 'test')}})
    json.dump({q['conv']: {'duration': q['duration'], 'camera_speaker_ids': [q['p']], 'segments': q['segments']} for q in P},
              open(f'{META}/timelines.json', 'w'))
    for s in ('train', 'val', 'test'):
        sel = [q for q in P if q['split'] == s]
        print(s, len(sel), 'views', round(sum(q['duration'] for q in sel) / 60, 1), 'min', sum(q['face_frames'] for q in sel), 'face-frames')


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--session', type=int, default=0); g.add_argument('--meta', action='store_true')
    g.add_argument('--minutes', type=int, default=0)                    # smoke test: first N minutes of the first run only
    g.add_argument('--array', default='')                               # write the 6-mic wavs into this dir
    a = g.parse_args()
    if a.array: write_array(a.array)
    elif a.meta: write_meta()
    else:
        from labels.faces import detect
        wearer, _ = people(a.session)
        for r, segs in enumerate(session_runs(a.session)):
            if a.minutes and r: break
            run_view(a.session, r, segs[:a.minutes or None], wearer, detect)
        print('SESSION_DONE', a.session, flush=True)
