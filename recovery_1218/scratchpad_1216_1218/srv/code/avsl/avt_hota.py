"""AVTrack HOTA for face-level ASD scores (ours / TalkNet / Light-ASD / face-label oracle), with AVTrack's own metric code.

Face scores become AVTrack's mask tracks: at every labelled frame each face scored as speaking (fixed threshold, prob 0.5 /
logit 0, never tuned on AVTrack) gets the SAM3 person mask (avt_sam3.py) that covers most of its face box (the box itself
if no person mask covers >= 30 % of it; a person mask goes to at most one face per frame, highest score first); identity =
the face track. This measures the face-first route (detector + ASD + person masks, a chain of separate parts) as a
reference, it is not our end-to-end method. 'oracle' = the face labels: the ceiling of this route (missed faces, broken
tracks, mask errors). 'gt' = ground truth split into its own instances: must score 100 (checks this runner).
Metric = AVTrack src/evaluation/metrics.py (copied to $R/third_party/avtrack_eval): merge per-instance masks, trackeval
DAVIS HOTA/DetA/AssA/IDF1/MOTA per clip, clamped at 0, mean over the clips of avtrack_meta.json; no prediction -> 0.
记什么: $OUT/pred/<method>/<clip>/<track>/frame_XXXX.png, $OUT/hota_<method>.json (mean, per category, per clip)
--rates 0.1,0.2: rate-matched variant (calibration-free, same for every method): threshold = the score above which that
fraction of all labelled faces lies (unscored faces count as below); method name gets '@r10' etc. Off-domain our probs
sit far below 0.5 (G3 99.9th pct 0.41 -> zero predictions at the fixed threshold), so fixed-threshold HOTA mostly measures
calibration; the rate sweep compares ranking + tracking at equal positive rates.
怎么用: PYTHONPATH=$R/pylib/trackeval python -m avsl.avt_hota --out $V/hota --methods gt,oracle,run:ours_w3:W3_s1,asd:talknet_ava
"""
import argparse, csv, glob, importlib.util, json, os, shutil
from multiprocessing import Pool
import numpy as np, cv2

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'
AVT = os.environ.get('AVTRACK', f'{R}/avtrack'); V = os.environ.get('V', f'{R}/avt')
CACHE = os.environ['AVSL_CACHE']; ASD = os.environ['ASD_CACHE']; GTD = f'{AVT}/Instance_Masks_merged'
FPS, COVER = 25, 0.3
G = {}


def align():
    al = {}
    for r in csv.DictReader(open(f'{AVT}/high_fps/frame_alignment.csv')):
        al.setdefault(r['clip_id'], []).append((int(r['reference_filename'][6:11]), float(r['mp4_timestamp_seconds'])))
    return al


def ours_scores(run):
    """per clip: score per meta row from <run>/per_sample_test.npz (rebuilt slot order, checked against the labels)"""
    from .zhao_data import EgoComZhao
    from .train_zhao import split
    z = np.load(f'{V}/runs/{run}/per_sample_test.npz'); fs, fy, fi = z['face_score'], z['face_label'], z['face_sample']
    d = EgoComZhao(split('test'), train=False); out = {}; pos = 0; bad = 0
    for i, (vi, k) in enumerate(d.index):
        Vw = d.views[vi]; m = Vw.m; c = os.path.basename(os.path.dirname(os.path.dirname(Vw.frames.filename)))
        sc = out.setdefault(c, np.full(len(m['speaking']), np.nan, np.float32))
        for ti in sorted(Vw.at.get(k, []), key=lambda t: (m['note'][t] == 2, t))[:d.K]:
            r = m['off'][ti] + k - m['f0'][ti]
            if m['speaking'][r] < 0: continue
            bad += int(fi[pos] != i or fy[pos] != m['speaking'][r]); sc[r] = fs[pos]; pos += 1
    assert pos == len(fs) and bad == 0, (run, pos, len(fs), bad)
    return out


def build(job):
    meth, c, thr = job
    out = f"{G['out']}/pred/{meth}/{c}"; shutil.rmtree(out, ignore_errors=True)
    if meth == 'gt':
        for f in sorted(glob.glob(f'{GTD}/{c}/frame_*.png')):
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            for u in np.unique(g):
                if u:
                    os.makedirs(f'{out}/{u:03d}', exist_ok=True); cv2.imwrite(f'{out}/{u:03d}/frame_{int(os.path.basename(f)[6:11]):04d}.png', (g == u).astype(np.uint8) * 255)
        return c, -1
    m = np.load(f'{CACHE}/{c}/P1/meta.npz'); n, W, H = int(m['n']), int(m['W']), int(m['H'])
    if meth == 'oracle': sc = m['speaking'].astype(np.float32)
    elif meth.startswith('asd:'): sc = np.load(f"{ASD}/{c}/P1/score_{meth[4:].split('@')[0]}.npy")
    else: sc = G['ours'][meth].get(c)
    sam = np.load(f"{V}/sam3/{c}.npz"); lab = dict(zip([int(x[6:11]) for x in sam['names']], sam['lab']))
    by_k = {}
    for ti, (f0, ln, off) in enumerate(zip(m['f0'], m['len'], m['off'])):
        for j in range(ln): by_k.setdefault(int(f0) + j, []).append((ti, int(off) + j))
    npred = 0
    for idx, t in G['al'][c]:
        k = min(max(int(round(t * FPS)), 0), n - 1); L = lab[idx]; Hg, Wg = L.shape; used = set()
        faces = sorted([(float(sc[r]), ti, r) for ti, r in by_k.get(k, []) if sc is not None and np.isfinite(sc[r]) and sc[r] > thr], reverse=True)
        for s, ti, r in faces:
            b = m['boxes'][r] * [Wg / W, Hg / H, Wg / W, Hg / H]
            x1, y1 = max(int(b[0]), 0), max(int(b[1]), 0); x2, y2 = min(int(np.ceil(b[2])), Wg), min(int(np.ceil(b[3])), Hg)
            if x2 <= x1 or y2 <= y1: continue
            cnt = np.bincount(L[y1:y2, x1:x2].ravel(), minlength=256).astype(float); cnt[0] = 0; cnt[list(used)] = 0
            u = int(cnt.argmax())
            if cnt[u] >= COVER * (x2 - x1) * (y2 - y1): mk = L == u; used.add(u)
            else: mk = np.zeros((Hg, Wg), bool); mk[y1:y2, x1:x2] = True
            os.makedirs(f'{out}/{ti:04d}', exist_ok=True); cv2.imwrite(f'{out}/{ti:04d}/frame_{idx:04d}.png', mk.astype(np.uint8) * 255); npred += 1
    return c, npred


def evaluate(job):
    meth, c = job
    spec = importlib.util.spec_from_file_location('avt_metrics', f'{R}/third_party/avtrack_eval/metrics.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    pred, gt, mg = f"{G['out']}/pred/{meth}/{c}", f'{GTD}/{c}', f"{G['out']}/merged/{meth}/{c}"
    empty = {'HOTA': 0.0, 'DetA': 0.0, 'AssA': 0.0, 'IDF1': 0.0, 'MOTA': 0.0}
    if not os.path.exists(gt): return c, None
    if not os.path.exists(pred): return c, empty
    try:
        shutil.rmtree(mg, ignore_errors=True); M.merge_per_instance_mask(pred, gt, mg); res = M.get_track_metrics(mg, gt)
    except Exception as e:
        print('ERR', meth, c, repr(e)[:200], flush=True); res = dict(empty)
    return c, {k: max(v, 0.0) for k, v in res.items()}


def main():
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--methods', required=True)
    g.add_argument('--procs', type=int, default=64); g.add_argument('--rates', default=''); a = g.parse_args()
    G['out'] = a.out; G['al'] = {c: sorted(v) for c, v in align().items()}; G['ours'] = {}
    vids = [v['file_names'][0].split('/')[0] for v in json.load(open(f'{AVT}/avtrack_meta.json'))['videos']]
    cat = {os.path.basename(f)[:-5]: json.load(open(f))['category'] for f in glob.glob(f"{os.environ['EGO_META']}/parts/*.json")}
    jobs = []
    for spec in a.methods.split(','):
        if spec.startswith('run:'):
            _, name, run = spec.split(':'); G['ours'][name] = ours_scores(run); meth, thr = name, 0.5
        elif spec.startswith('asd:'): meth, thr = spec, 0.0
        else: meth, thr = spec, 0.5
        if not a.rates or meth in ('gt', 'oracle'): jobs.append((meth, meth, thr)); continue
        allsc = []
        for c in vids:
            if c not in G['al']: continue
            sp = np.load(f'{CACHE}/{c}/P1/meta.npz')['speaking']
            sc = np.load(f"{ASD}/{c}/P1/score_{meth[4:]}.npy") if meth.startswith('asd:') else G['ours'][meth].get(c)
            sc = np.full(len(sp), np.nan) if sc is None else np.asarray(sc, float)
            allsc.append(np.where(np.isfinite(sc), sc, -np.inf)[sp >= 0])
        allsc = np.sort(np.concatenate(allsc))[::-1]
        for rt in map(float, a.rates.split(',')):
            t = float(allsc[int(rt * len(allsc))]); assert np.isfinite(t), (meth, rt)
            jobs.append((meth, f'{meth}@r{round(rt * 100)}', t)); print('RATE', meth, rt, 'thr', round(t, 4), flush=True)
    for meth, tag, thr in jobs:
        if meth != tag: G['ours'][tag] = G['ours'].get(meth); meth = tag
        with Pool(a.procs) as p:
            npred = dict(p.map(build, [(meth, c, thr) for c in vids if c in G['al']]))
            res = dict(p.map(evaluate, [(meth, c) for c in vids]))
        res = {c: r for c, r in res.items() if r is not None}
        mean = {k: round(float(np.mean([r[k] for r in res.values()])), 2) for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA')}
        bycat = {}
        for c, r in res.items(): bycat.setdefault(cat.get(c, '?'), []).append(r['HOTA'])
        json.dump({'method': meth, 'clips': len(res), 'mean': mean, 'pred_masks': int(sum(max(v, 0) for v in npred.values())),
                   'by_category_HOTA': {k: round(float(np.mean(v)), 2) for k, v in sorted(bycat.items())}, 'per_clip': res},
                  open(f"{a.out}/hota_{meth.replace(':', '_')}.json", 'w'), indent=1)
        print('HOTA', meth, len(res), mean, flush=True)


if __name__ == '__main__':
    main()
