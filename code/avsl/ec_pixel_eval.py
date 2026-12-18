"""Pixel-level tracking metrics on the EasyCom test views with AVTrack's own metric code (12-16): HOTA / DetA / AssA /
IDF1 / MOTA / J&F over mask PNGs, in-frame speakers only (the protocol has no pixels for off-screen people), at AVTracker's
1 fps (frame j = window k = 25 j). Ground truth = every visible speaking non-wearer participant of the window
(avsl.ec_track_gt), drawn with the head box the pipeline holds for that participant (s1 export box of the slot whose pid
matches; checked: every visible gt pid has a slot). Predictions:
  run:<name>:<tracks.json>  'face' entries of an avsl.track_eval tracks file (ours, ASD baselines): azimuth -> the slot whose
                            box gives that azimuth (avsl.ident formula, tolerance 0.1 deg) -> that box; identity = track id
  avtracker:<name>:<dir>    AVTracker's own person masks (<dir>/<view>/<person_id>/frame_XXXX.png, 1920 x 1080, j = second)
  gt                        the ground truth as a prediction: must score 100 (checks the runner)
--mode box   every instance = its head box filled; AVTracker = the tight box of the top 25 % of its body mask (the part
             avsl.avtracker_to_tracks also takes as the head). An approximation while no frames exist for masks.
--mode mask  every box -> the SAM3 'person' label (--sam3 <dir>/<view>/frame_%05d.png from avsl.ec_sam3) that covers
             >= 30 % of the box (else the box itself; a label goes to one instance per frame, first come), AVTracker masks
             as they are: AVTrack's protocol as in avsl.avt_hota.
Metric = AVTrack src/evaluation/metrics.py ($R/third_party/avtrack_eval): merge per-instance masks, trackeval DAVIS
HOTA/DetA/AssA/IDF1/MOTA + J&F per view, clamped at 0, mean over the 5 views (AVTrack averages over clips).
记什么: $OUT/gt/<mode>/<view>/frame_%05d.png, $OUT/pred/<mode>/<method>/<view>/<id>/frame_%04d.png,
        $OUT/<mode>_<method>.json (per view + mean + instance counts) and a printed table
怎么用: . $R/zhao_env.sh; MPLBACKEND=Agg PYTHONPATH=$R/pylib/trackeval python -m avsl.ec_pixel_eval --mode box --out $R/ec/pixeleval \
          --methods gt,run:ours:$R/ident/v1206/FULL_easycom9_tracks.json,avtracker:avtracker:$R/avtracker/out_ec
"""
import argparse, glob, importlib.util, json, os, shutil
from multiprocessing import Pool
import numpy as np, cv2

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'
W, H, FPS, COVER, TOP = 1920, 1080, 25, 0.3, 0.25
KEYS = ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'J-Mean', 'F-Mean', 'J&F-Mean')
G = {}


def az_of(b):
    cal = G['cal']; px = float(b[0] + b[2]) / 2 * cal['width']
    return cal['a'] * np.degrees(np.arctan((px - cal['cx']) / cal['f'])) + cal['b']


def pix(b):
    return [max(int(b[0] * W), 0), max(int(b[1] * H), 0), min(int(np.ceil(b[2] * W)), W), min(int(np.ceil(b[3] * H)), H)]


def frames_of(view):
    """[(j, k, export row)] for the 1 fps frames of this view"""
    vid = G['views'].index(view); out = []
    for k, _ in G['gt'][view]:
        if k % FPS: continue
        i = G['row'].get((vid, k))
        if i is not None: out.append((k // FPS, k, i))
    return out


def box_mask(b, j, view, used):
    """mask for a normalised box: the box filled, or in mask mode the SAM3 person label that covers most of it"""
    x1, y1, x2, y2 = pix(b)
    if x2 <= x1 or y2 <= y1: return None
    if G['mode'] == 'mask':
        L = G['lab'].get((view, j))
        if L is None:
            f = f"{G['sam3']}/{view}/frame_{j:05d}.png"; L = cv2.imread(f, cv2.IMREAD_GRAYSCALE) if os.path.exists(f) else None
            if L is None: raise FileNotFoundError(f)
            G['lab'] = {(view, j): L}                                   # one frame cached at a time
        cnt = np.bincount(L[y1:y2, x1:x2].ravel(), minlength=256).astype(float); cnt[0] = 0; cnt[list(used)] = 0
        u = int(cnt.argmax())
        if cnt[u] >= COVER * (x2 - x1) * (y2 - y1): used.add(u); return (L == u).astype(np.uint8) * 255
    m = np.zeros((H, W), np.uint8); m[y1:y2, x1:x2] = 255; return m


def head_box(m):
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return None
    y0, y1 = ys.min(), ys.max(); cut = y0 + TOP * (y1 - y0); sel = ys <= cut
    out = np.zeros_like(m); out[y0:int(cut) + 1, xs[sel].min():xs[sel].max() + 1] = 255; return out


def gt_instances(view, k, i, used):
    """[(pid, mask)] of the visible speaking participants of window k"""
    out = []
    for p, az, el, vis in G['gtk'][view].get(k, []):
        if vis != 1: continue
        s = [s for s in range(G['pid'].shape[1]) if G['pid'][i, s] == p]
        if not s: print('NOSLOT', view, k, p, flush=True); continue
        out.append((int(p), box_mask(G['box'][i, s[0]], k // FPS, view, used)))
    return out


def merge(pred, gt, mg):
    """per-instance dirs -> one label png per gt frame, instance i -> value i (1..N, DAVIS style). AVTrack's own
    merge_per_instance_mask gives instance i the value i * (255 // N), so the last instance is 255 whenever N divides 255
    (N = 1, 3, 5, 15, 17, ...), and trackeval's DAVIS loader treats 255 as the void label and drops it: the gt self-check
    fell to 65-71 in three views and a one-person AVTracker view lost its only track. Same semantics otherwise."""
    dirs = sorted(d for d in os.listdir(pred) if os.path.isdir(f'{pred}/{d}')); os.makedirs(mg, exist_ok=True)
    for f in sorted(glob.glob(f'{gt}/frame_*.png')):
        j = int(os.path.basename(f)[6:11]); m = np.zeros(cv2.imread(f, cv2.IMREAD_GRAYSCALE).shape, np.uint8)
        for n, d in enumerate(dirs, 1):
            p = f'{pred}/{d}/frame_{j:04d}.png'
            if os.path.exists(p): m[cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0] = min(n, 254)
        cv2.imwrite(f'{mg}/frame_{j:05d}.png', m)


def build_gt(view):
    od = f"{G['out']}/gt/{G['mode']}/{view}"; shutil.rmtree(od, ignore_errors=True); os.makedirs(od)
    pids = sorted({int(p) for _, d in G['gt'][view] for p, az, el, vis in d if vis == 1})
    col = {p: min(n + 1, 254) for n, p in enumerate(pids)}; n_inst = 0                       # never 255: void in DAVIS
    for j, k, i in frames_of(view):
        m = np.zeros((H, W), np.uint8)
        for p, mk in gt_instances(view, k, i, set()):
            if mk is not None: m[mk > 0] = col[p]; n_inst += 1
        cv2.imwrite(f'{od}/frame_{j:05d}.png', m)
    return view, n_inst


def build_pred(job):
    meth, view = job; spec = G['spec'][meth]
    od = f"{G['out']}/pred/{G['mode']}/{meth}/{view}"; shutil.rmtree(od, ignore_errors=True); os.makedirs(od); n = 0; nomatch = 0
    for j, k, i in frames_of(view):
        used = set(); inst = []
        if spec[0] == 'gt':
            inst = [(str(p), mk) for p, mk in gt_instances(view, k, i, used)]
        elif spec[0] == 'run':
            box = G['box'][i]; slots = [(s, az_of(box[s])) for s in range(box.shape[0]) if box[s].sum() > 0]; taken = set()
            for tid, az, kind in G['tracks'][meth][view].get(k, []):
                if kind != 'face': continue
                cand = [(abs(a - az), s) for s, a in slots if s not in taken]
                if not cand or min(cand)[0] > 0.1: nomatch += 1; continue
                s = min(cand)[1]; taken.add(s); inst.append((str(tid), box_mask(box[s], j, view, used)))
        elif spec[0] == 'avtracker':
            for pd in sorted(glob.glob(f'{spec[1]}/{view}/*/')):
                f = f'{pd}frame_{j:04d}.png'
                if not os.path.exists(f): continue
                m = (cv2.imread(f, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
                inst.append((os.path.basename(pd.rstrip('/')), head_box(m) if G['mode'] == 'box' else m))
        for tid, m in inst:
            if m is None: continue
            os.makedirs(f'{od}/{tid}', exist_ok=True); cv2.imwrite(f'{od}/{tid}/frame_{j:04d}.png', m); n += 1
    if nomatch: print('NOMATCH', meth, view, nomatch, flush=True)
    return job, n


def evaluate(job):
    meth, view = job
    spec = importlib.util.spec_from_file_location('avt_metrics', f'{R}/third_party/avtrack_eval/metrics.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    pred, gt, mg = f"{G['out']}/pred/{G['mode']}/{meth}/{view}", f"{G['out']}/gt/{G['mode']}/{view}", f"{G['out']}/merged/{G['mode']}/{meth}/{view}"
    empty = {k: 0.0 for k in KEYS}
    if not os.listdir(pred): return job, empty
    try:
        shutil.rmtree(mg, ignore_errors=True); merge(pred, gt, mg); res = M.get_track_metrics(mg, gt, with_jf=True)
    except Exception as e:
        print('ERR', meth, view, repr(e)[:300], flush=True); res = dict(empty)
    return job, {k: max(float(res.get(k, 0.0)), 0.0) for k in KEYS}


def main():
    a = argparse.ArgumentParser(); a.add_argument('--mode', default='box', choices=['box', 'mask']); a.add_argument('--out', required=True)
    a.add_argument('--methods', required=True); a.add_argument('--sam3', default=f'{R}/ec/sam3'); a.add_argument('--procs', type=int, default=30)
    a.add_argument('--gt', default=f'{R}/ec/trackgt/easycom9_test_gt.json'); a.add_argument('--cal', default=f'{R}/ec/trackgt/box2az.json')
    a.add_argument('--s1', default=f'{R}/s1x/P7_s1'); a.add_argument('--idx', default='')
    a = a.parse_args(); idx = a.idx or f'{a.s1}/idx'
    G.update(mode=a.mode, out=a.out, sam3=a.sam3, lab={}, cal=json.load(open(a.cal)), gt=json.load(open(a.gt)))
    G['views'] = list(G['gt']); G['gtk'] = {v: {k: d for k, d in L} for v, L in G['gt'].items()}
    vi = np.load(f'{idx}/easycom9_test_vi.npy'); kk = np.load(f'{idx}/easycom9_test_k.npy')
    G['row'] = {(int(v), int(k)): i for i, (v, k) in enumerate(zip(vi, kk))}
    G['pid'] = np.load(f'{idx}/easycom9_test_ident.npz')['pid']; G['box'] = np.load(f'{a.s1}/easycom9_test_box.npy')
    G['spec'] = {}; G['tracks'] = {}
    for sp in a.methods.split(','):
        p = sp.split(':')
        if p[0] == 'gt': G['spec']['gt'] = ('gt',)
        elif p[0] == 'run':
            t = json.load(open(p[2])); G['spec'][p[1]] = ('run',); G['tracks'][p[1]] = {v: {k: d for k, d in L} for v, L in t.items()}
        elif p[0] == 'avtracker': G['spec'][p[1]] = ('avtracker', p[2])
        else: raise SystemExit(f'bad method spec {sp}')
    with Pool(min(a.procs, len(G['views']))) as p: ngt = dict(p.map(build_gt, G['views']))
    print('GT instances per view', ngt, 'frames', {v: len(frames_of(v)) for v in G['views']}, flush=True)
    jobs = [(m, v) for m in G['spec'] for v in G['views']]
    with Pool(min(a.procs, len(jobs))) as p: npred = dict(p.map(build_pred, jobs))
    with Pool(min(a.procs, len(jobs))) as p: res = dict(p.map(evaluate, jobs))
    print(f"{'method':14s} " + ' '.join(f'{k:>8s}' for k in KEYS) + '   inst')
    for m in G['spec']:
        per = {v: res[(m, v)] for v in G['views']}; mean = {k: round(float(np.mean([per[v][k] for v in per])), 2) for k in KEYS}
        ninst = {v: npred[(m, v)] for v in G['views']}
        json.dump(dict(mode=a.mode, method=m, mean=mean, per_view={v: {k: round(x, 2) for k, x in per[v].items()} for v in per}, pred_instances=ninst,
                       gt_instances=ngt), open(f'{a.out}/{a.mode}_{m}.json', 'w'), indent=1)
        print(f'{m:14s} ' + ' '.join(f'{mean[k]:8.2f}' for k in KEYS) + f'   {sum(ninst.values())}', flush=True)
        for v in per: print(f'   {v:12s} ' + ' '.join(f'{per[v][k]:8.2f}' for k in KEYS) + f'   {ninst[v]}', flush=True)
    print('EC_PIXEL_EVAL_DONE', a.mode, flush=True)


if __name__ == '__main__':
    main()
