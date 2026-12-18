"""Ego4D test clips with faces found by OUR detector + tracker (12-01): the input condition of the Ego4D audio-visual
diarization benchmark (raw video, no annotated boxes), so DER can be put next to published systems (Ego4D baseline,
Intel 2022, STHG), which run their own trackers. Source name 'ego4d_det' in avsl.joint_zhao.
Per test clip (the 50 av_val clips = our 'test' of avsl.ego4d_prep):
  faces      SCRFD (labels.faces.detect) on every 25 fps frame, IoU tracking (labels.faces.track), the same detector and
             tracker as EgoCom's labels (labels.faces.run_view)
  identity   ArcFace vector per track from its <= 8 best detected frames (as labels.faces.run_view) -> arc.npz in the
             avsl.arc_feats layout (avsl.ident_link reads it)
  mouths     96 x 96 crops on every track frame (avsl.prep.mouth_crop on SCRFD points, gaps interpolated by fill_kps)
  samples    zhao_data's default grid (every 5th frame = 0.2 s over the whole clip; no 'samples' key)
  labels (SCORING ONLY, never a model input): a detected face frame takes the speaking label of the annotated head box
             covering it (intersection >= 0.6 of the face box, the largest such box), the track takes the majority
             person id of its matched frames (ent '<person>:<track>', -1 if never matched); unmatched frames label -1
  wearer / offscreen   per-frame flags copied from the annotated cache (official voice segments; 'offscreen' there
             means "no annotated box", only an approximation for detected faces)
Audio: audio16k.npy linked from the annotated cache, wav = the same $EGO_ROOT file (avsl.ego4d_prep).
记什么: $R/ego4d/avsl_cache_det/<clip>/P1/{meta.npz, mouth.npy, audio16k.npy, arc.npz, det.json};
        --meta: $R/ego4d/meta_det/{video_info.csv (the 50 clips, test), timelines.json}
怎么用: . $R/ego4d/env.sh; EGO_DEV=cpu python -m avsl.ego4d_det --shard 0 --nshards 25 ;  python -m avsl.ego4d_det --meta
"""
import argparse, csv, glob, json, os, time
import numpy as np, cv2

R = os.environ.get('EGO_R', '/home/ma-user/modelarts/user-job-dir/ego_asd'); E = f'{R}/ego4d'
SRC_CACHE, CACHE, SRC_META, META = f'{E}/avsl_cache', f'{E}/avsl_cache_det', f'{E}/meta', f'{E}/meta_det'
FPS, STEP, COVER = 25, 5, 0.6


def test_clips():
    return sorted(r['conversation_id'] for r in csv.DictReader(open(f'{SRC_META}/video_info.csv')) if r['test'] == 'True')


def ann_by_frame(A):
    """annotated head boxes of the annotated cache -> {k: [(box px, label, person)]}"""
    out = {}
    for ti in range(len(A['tid'])):
        f0, ln, off = int(A['f0'][ti]), int(A['len'][ti]), int(A['off'][ti]); per = int(str(A['ent'][ti]).split(':')[0])
        for j in range(ln): out.setdefault(f0 + j, []).append((A['boxes'][off + j], int(A['speaking'][off + j]), per))
    return out


def match(fb, cands):
    """face box -> (label, person) of the annotated box holding >= COVER of it (largest share), else (-1, -1)"""
    area = max((fb[2] - fb[0]) * (fb[3] - fb[1]), 1.0); best, bl = COVER, (-1, -1)
    for hb, y, p in cands:
        iw = min(fb[2], hb[2]) - max(fb[0], hb[0]); ih = min(fb[3], hb[3]) - max(fb[1], hb[1])
        if iw > 0 and ih > 0 and iw * ih / area >= best: best, bl = iw * ih / area, (y, p)
    return bl


def run_clip(cid):
    from labels.faces import detect, frames25, track, arc_crop, embed
    from .prep import fill_kps, mouth_crop
    t0 = time.time(); mp4 = f'{E}/v2/clips/{cid}.mp4'; src, od = f'{SRC_CACHE}/{cid}/P1', f'{CACHE}/{cid}/P1'; os.makedirs(od, exist_ok=True)
    A = np.load(src + '/meta.npz'); n, W, H = int(A['n']), int(A['W']), int(A['H'])
    dets = {k: detect(fr) for k, fr in frames25(mp4, n)}; t_det = time.time() - t0
    T = track(dets); ann = ann_by_frame(A); off = 0; by_k = {}
    for ti, t in enumerate(T):
        t['off'] = off; off += len(t['frames']); t['kpf'] = fill_kps(t['kps'])
        lab = np.full(len(t['frames']), -1, np.int8); per = []
        for j, k in enumerate(t['frames']):
            by_k.setdefault(int(k), []).append((ti, j))
            y, p = match(t['boxes'][j], ann.get(int(k), []))
            lab[j] = y
            if p >= 0: per.append(p)
        t['label'] = lab; t['person'] = int(np.bincount(per).argmax()) if per else -1; t['matched'] = len(per)
        best = np.argsort(-t['score'])[:8]; t['arc_idx'] = {int(i) for i in best if t['det'][i]}; t['arc'] = []
    M = max(off, 1); mouth = np.lib.format.open_memmap(od + '/mouth.npy', 'w+', np.uint8, (M, 96, 96))
    for k, fr in frames25(mp4, n):
        if k not in by_k: continue
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        for ti, j in by_k[k]:
            t = T[ti]; mouth[t['off'] + j] = mouth_crop(gray, t['kpf'][j])
            if j in t['arc_idx']: t['arc'].append(arc_crop(fr, t['kps'][j]))
    mouth.flush()
    emb = np.zeros((len(T), 512), np.float32); nfr = np.zeros(len(T), np.int64)
    for ti, t in enumerate(T):
        if t['arc']: e = embed(t['arc']).mean(0); emb[ti] = e / (np.linalg.norm(e) + 1e-9); nfr[ti] = len(t['arc'])
    tid = np.array([f'P1_T{i:04d}' for i in range(len(T))])
    boxes = np.concatenate([t['boxes'] for t in T]).astype(np.float32) if T else np.zeros((1, 4), np.float32)
    spk = np.concatenate([t['label'] for t in T]) if T else np.full(1, -1, np.int8)
    np.savez(od + '/meta.npz', n=n, step=STEP, W=W, H=H, tid=tid, f0=np.array([int(t['frames'][0]) for t in T], np.int64),
             len=np.array([len(t['frames']) for t in T], np.int64), off=np.array([t['off'] for t in T], np.int64),
             identity=np.full(len(T), -1, np.int64), note=np.zeros(len(T), np.int64), ent=np.array([f"{t['person']}:{i}" for i, t in enumerate(T)]),
             boxes=boxes, speaking=spk, sound=spk, wearer=A['wearer'], offscreen=A['offscreen'], wsound=np.zeros(n, np.int8))
    np.savez(od + '/arc.npz', tid=tid, emb=emb, nfr=nfr, ndet=nfr, femb=np.zeros((0, 512), np.float32), ftrack=np.zeros(0, np.int64),
             fframe=np.zeros(0, np.int64), fdet=np.zeros(0, bool))
    if not os.path.exists(od + '/audio16k.npy'): os.symlink(src + '/audio16k.npy', od + '/audio16k.npy')
    ann_rows = sum(len(v) for v in ann.values())
    info = dict(clip=cid, tracks=len(T), track_frames=int(off), dets=int(sum(len(d[0]) for d in dets.values())),
                tracks_matched=int(sum(t['person'] >= 0 for t in T)), face_frames_labelled=int((spk >= 0).sum()),
                annotated_head_frames=ann_rows, annotated_persons=len({int(str(e).split(':')[0]) for e in A['ent']}),
                tracks_without_vector=int((nfr == 0).sum()), sec_det=round(t_det), sec=round(time.time() - t0))
    json.dump(info, open(od + '/det.json', 'w')); print('DET', json.dumps(info), flush=True)


def write_meta():
    os.makedirs(META, exist_ok=True); cl = [c for c in test_clips() if os.path.exists(f'{CACHE}/{c}/P1/det.json')]
    cols = ['video_id', 'conversation_id', 'video_speaker_id', 'duration_seconds', 'video_name', 'train', 'val', 'test']
    src = {r['conversation_id']: r for r in csv.DictReader(open(f'{SRC_META}/video_info.csv'))}
    with open(f'{META}/video_info.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, c in enumerate(cl): w.writerow({**{k: src[c][k] for k in cols}, 'video_id': i, 'train': 'False', 'val': 'False', 'test': 'True'})
    tl = json.load(open(f'{SRC_META}/timelines.json')); json.dump({c: tl[c] for c in cl}, open(f'{META}/timelines.json', 'w'))
    I = [json.load(open(f'{CACHE}/{c}/P1/det.json')) for c in cl]; s = lambda k: sum(q[k] for q in I)
    print('META_DET', json.dumps(dict(clips=len(cl), tracks=s('tracks'), tracks_matched=s('tracks_matched'), track_frames=s('track_frames'),
                                      face_frames_labelled=s('face_frames_labelled'), annotated_head_frames=s('annotated_head_frames'),
                                      tracks_without_vector=s('tracks_without_vector'))), flush=True)


if __name__ == '__main__':
    g = argparse.ArgumentParser(); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--meta', action='store_true'); g.add_argument('--limit', type=int, default=0); g.add_argument('--redo', type=int, default=0)
    a = g.parse_args()
    if a.meta: write_meta()
    else:
        cl = test_clips()[a.shard::a.nshards][:a.limit or None]
        for c in cl:
            if os.path.exists(f'{CACHE}/{c}/P1/det.json') and not a.redo: continue
            run_clip(c)
        print(f'DET_DONE shard {a.shard}/{a.nshards} clips {len(cl)}', flush=True)
