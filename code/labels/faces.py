"""Face stage (per camera view): detect -> track -> crops -> ArcFace embeddings -> Light-ASD scores.

记什么 (WORK/<conv>/faces_P<p>.npz): tracks with per-frame boxes (25 fps grid), detection flags,
5-point landmarks, a 512-d identity embedding per track, and a Light-ASD speaking score per frame.
Runs the three networks on EGO_DEV: 'cuda' = Kunlun XPU through xpytorch (default), 'npu:<i>' = Ascend through torch_npu.
怎么用: python -m labels.faces <conversation_id> [person ...]
"""
import glob, os, sys, time
import numpy as np, cv2, torch, onnx
from scipy import signal
from scipy.optimize import linear_sum_assignment
from .common import FPS, SR, MODELS, conv_info, workdir
from .audio import load16k

DEV = os.environ.get('EGO_DEV', 'cuda')
NPU = DEV.startswith('npu')
if NPU:
    import torch_npu  # noqa: F401  (registers the 'npu' device)
    torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False   # full fp32, like the XPU run
DET_SIZE = 640
ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
_nets = {}


def _onnx(name):
    from onnx2torch import convert
    if name not in _nets:
        _nets[name] = convert(onnx.load(os.path.join(MODELS, name))).eval().to(DEV)
    return _nets[name]


# ---------------- SCRFD-10G (InsightFace buffalo_l) ----------------
def _anchors(stride):
    n = DET_SIZE // stride
    yy, xx = np.mgrid[:n, :n]
    c = (np.stack([xx, yy], -1).reshape(-1, 2) * stride).astype(np.float32)
    return np.repeat(c, 2, 0)                      # 2 anchors per location


ANCH = {s: _anchors(s) for s in (8, 16, 32)}


def nms(b, s, thr=0.4):
    order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(b[i, 0], b[order[1:], 0]); yy1 = np.maximum(b[i, 1], b[order[1:], 1])
        xx2 = np.minimum(b[i, 2], b[order[1:], 2]); yy2 = np.minimum(b[i, 3], b[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda k: (b[k, 2] - b[k, 0]) * (b[k, 3] - b[k, 1])
        iou = inter / (area(i) + area(order[1:]) - inter + 1e-9)
        order = order[1:][iou < thr]
    return keep


@torch.no_grad()
def detect(img, thr=0.5):
    """img BGR HxW -> boxes [n,4] (x1,y1,x2,y2 px), scores [n], kps [n,5,2]."""
    h, w = img.shape[:2]
    sc = DET_SIZE / max(h, w)
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), np.uint8)
    canvas[: int(h * sc), : int(w * sc)] = cv2.resize(img, (int(w * sc), int(h * sc)))
    x = (canvas[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
    x = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(DEV)
    outs = [o.float().cpu().numpy().reshape(-1, o.shape[-1]) for o in _onnx('det_10g.onnx')(x)]
    by = {}
    for o in outs:                                  # group outputs by (rows, cols) -> stride, kind
        stride = {12800: 8, 3200: 16, 800: 32}[o.shape[0]]
        kind = {1: 'score', 4: 'box', 10: 'kps'}[o.shape[1]]
        by[(stride, kind)] = o
    B, S, K = [], [], []
    for st in (8, 16, 32):
        s = by[(st, 'score')][:, 0]; idx = np.where(s >= thr)[0]
        if not len(idx): continue
        a = ANCH[st][idx]; d = by[(st, 'box')][idx] * st; k = by[(st, 'kps')][idx].reshape(-1, 5, 2) * st
        B.append(np.stack([a[:, 0] - d[:, 0], a[:, 1] - d[:, 1], a[:, 0] + d[:, 2], a[:, 1] + d[:, 3]], 1))
        K.append(k + a[:, None, :]); S.append(s[idx])
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
    B, S, K = np.concatenate(B) / sc, np.concatenate(S), np.concatenate(K) / sc
    keep = nms(B, S)
    return B[keep], S[keep], K[keep]


def iou_mat(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def frames25(mp4, n):
    """yield (k, BGR frame) for k = 0..n-1 sampled at 25 fps from the (30 fps) video."""
    cap = cv2.VideoCapture(mp4); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want = {int(round(k / FPS * fps)): k for k in range(n)}
    i = 0; last = -1
    while True:
        ok, fr = cap.read()
        if not ok: break
        k = want.get(i)
        if k is not None:
            yield k, fr; last = k
            if k >= n - 1: break
        i += 1
    cap.release()


def track(dets, iou_thr=0.3, max_gap=10, min_len=10):
    """greedy-Hungarian IoU tracking on the 25 fps grid; returns list of dict(frames, boxes, det, kps, score)."""
    active, done = [], []
    for k in sorted(dets):
        B, S, K = dets[k]
        active = [t for t in active if k - t['f'][-1] <= max_gap or done.append(t)]
        if len(B) and active:
            last = np.array([t['b'][-1] for t in active])
            m = iou_mat(last, B); r, c = linear_sum_assignment(-m)
            used = set()
            for i, j in zip(r, c):
                if m[i, j] >= iou_thr:
                    t = active[i]; t['f'].append(k); t['b'].append(B[j]); t['k'].append(K[j]); t['s'].append(S[j]); used.add(j)
            new = [j for j in range(len(B)) if j not in used]
        else:
            new = range(len(B))
        for j in new:
            active.append({'f': [k], 'b': [B[j]], 'k': [K[j]], 's': [S[j]]})
    done += active
    out = []
    for t in done:
        if t['f'][-1] - t['f'][0] + 1 < min_len or len(t['f']) < min_len // 2:
            continue
        f = np.array(t['f']); full = np.arange(f[0], f[-1] + 1)
        b = np.stack([np.interp(full, f, np.array(t['b'])[:, j]) for j in range(4)], 1)
        det = np.isin(full, f)
        kps = np.full((len(full), 5, 2), np.nan, np.float32); kps[f - f[0]] = np.array(t['k'])
        sc = np.zeros(len(full), np.float32); sc[f - f[0]] = t['s']
        out.append({'frames': full, 'boxes': b.astype(np.float32), 'det': det, 'kps': kps, 'score': sc})
    return out


def asd_crop(fr, box_s, cs=0.40):
    """Light-ASD crop: square around smoothed centre (x, y, s), gray 224 -> centre 112."""
    x, y, s = box_s
    bsi = int(s * (1 + 2 * cs))
    pad = cv2.copyMakeBorder(fr, bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=(110, 110, 110))
    my, mx = y + bsi, x + bsi
    face = pad[int(my - s): int(my + s * (1 + 2 * cs)), int(mx - s * (1 + cs)): int(mx + s * (1 + cs))]
    if face.size == 0:
        return np.full((112, 112), 110, np.uint8)
    g = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (224, 224))
    return g[56:168, 56:168]


def arc_crop(fr, kps):
    M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARC_DST, method=cv2.LMEDS)
    return cv2.warpAffine(fr, M, (112, 112), borderValue=0.0)


@torch.no_grad()
def embed(crops):
    x = (np.stack(crops)[:, :, :, ::-1].astype(np.float32) - 127.5) / 127.5
    x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(DEV)
    e = torch.cat([_onnx('w600k_r50.onnx')(x[i:i + 64]) for i in range(0, len(x), 64)]).float().cpu().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


# ---------------- Light-ASD ----------------
_asd = {}


def asd_model():
    if 'm' in _asd:
        return _asd['m'], _asd['fc']
    sys.path.insert(0, glob.glob(os.path.join(MODELS, 'Light-ASD*'))[0])
    from model.Model import ASD_Model
    m = ASD_Model().eval()
    sd = torch.load(glob.glob(os.path.join(MODELS, 'Light-ASD*', 'weight', 'finetuning_TalkSet.model'))[0], map_location='cpu')
    m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('model.')})
    for b in ('pool1', 'pool2'):   # Kunlun max_pool3d bug on unbatched 4D input: identical MaxPool2d
        setattr(m.audioEncoder, b, torch.nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1)))
    fc = torch.nn.Linear(128, 2); fc.weight.data = sd['lossAV.FC.weight']; fc.bias.data = sd['lossAV.FC.bias']
    _asd['m'], _asd['fc'] = m.to(DEV), fc.to(DEV)
    if NPU:   # Ascend cannot build the GRU op (DynamicGRUV2): the small GRU + fc run on CPU (checked: relerr 1e-6)
        m.GRU.cpu(); fc.cpu(); _asd['fc'] = fc
    return _asd['m'], _asd['fc']


@torch.no_grad()
def asd_scores(gray, mfcc):
    """gray [T,112,112] uint8, mfcc [4T,13] -> per-frame logit (class 'speaking'), multi-duration average."""
    m, fc = asd_model(); T = len(gray); res = []
    for dur in (1, 2, 4, 6):
        sc = []
        for i in range(0, T, dur * FPS):
            v = torch.from_numpy(gray[i:i + dur * FPS].astype(np.float32))[None].to(DEV)
            a = torch.from_numpy(mfcc[4 * i: 4 * (i + len(v[0]))].astype(np.float32))[None].to(DEV)
            if a.shape[1] < 4 * v.shape[1]:
                a = torch.nn.functional.pad(a, (0, 0, 0, 4 * v.shape[1] - a.shape[1]))
            fa, fv = m.forward_audio_frontend(a), m.forward_visual_frontend(v)
            if NPU:
                fa, fv = fa.float().cpu(), fv.float().cpu()
            out = m.forward_audio_visual_backend(fa, fv)
            sc.append(fc(out)[:, 1].float().cpu().numpy())
        res.append(np.concatenate(sc)[:T])
    return np.mean(res, 0)


def run_view(ci, p):
    import python_speech_features as psf
    v = ci['videos'][p]; n = int(v['duration'] * FPS); t0 = time.time()
    dets = {}
    for k, fr in frames25(v['mp4'], n):
        dets[k] = detect(fr)
    t_det = time.time() - t0
    tracks = track(dets)
    # second pass: crops for ASD (all frames) and ArcFace (up to 8 best detected frames per track)
    need = {}
    for ti, t in enumerate(tracks):
        s = np.maximum(t['boxes'][:, 2] - t['boxes'][:, 0], t['boxes'][:, 3] - t['boxes'][:, 1]) / 2
        cx = (t['boxes'][:, 0] + t['boxes'][:, 2]) / 2; cy = (t['boxes'][:, 1] + t['boxes'][:, 3]) / 2
        ks = min(13, len(s) // 2 * 2 - 1) if len(s) > 2 else 1
        t['xys'] = np.stack([signal.medfilt(cx, ks), signal.medfilt(cy, ks), signal.medfilt(s, ks)], 1)
        best = np.argsort(-t['score'])[:8]
        t['arc_idx'] = set(int(i) for i in best if t['det'][i])
        t['gray'] = np.zeros((len(t['frames']), 112, 112), np.uint8); t['arc'] = []
        for i, k in enumerate(t['frames']):
            need.setdefault(int(k), []).append((ti, i))
    for k, fr in frames25(v['mp4'], n):
        for ti, i in need.get(k, []):
            t = tracks[ti]
            t['gray'][i] = asd_crop(fr, t['xys'][i])
            if i in t['arc_idx']:
                t['arc'].append(arc_crop(fr, t['kps'][i]))
    t_crop = time.time() - t0 - t_det
    audio = load16k(v['wav'])
    mf = psf.mfcc(audio, SR, numcep=13, winlen=0.025, winstep=0.010)
    for t in tracks:
        t['emb'] = embed(t['arc']).mean(0) if t['arc'] else np.zeros(512, np.float32)
        t['emb'] /= (np.linalg.norm(t['emb']) + 1e-9)
        f0 = int(t['frames'][0])
        t['asd'] = asd_scores(t['gray'], mf[4 * f0: 4 * (f0 + len(t['frames']))])
    t_all = time.time() - t0
    np.savez_compressed(workdir(ci['conv']) + f'/faces_P{p}.npz',
                        n=n, tracks=np.array([{k: t[k] for k in ('frames', 'boxes', 'det', 'kps', 'score', 'emb', 'asd')} for t in tracks], dtype=object),
                        gray_sample=np.array([t['gray'][len(t['gray']) // 2] for t in tracks]) if tracks else np.zeros((0, 112, 112), np.uint8))
    print(f'P{p}: frames {n}  dets {sum(len(d[0]) for d in dets.values())}  tracks {len(tracks)}  '
          f'face-frames {sum(len(t["frames"]) for t in tracks)}  time det {t_det:.0f}s crop {t_crop:.0f}s total {t_all:.0f}s', flush=True)


def view_done(conv, p):
    """faces_P<p>.npz is there and readable (a run killed while saving leaves a broken file)."""
    f = workdir(conv) + f'/faces_P{p}.npz'
    try:
        with np.load(f, allow_pickle=True) as z:
            return int(z['n']) > 0 and len(z['tracks']) >= 0
    except Exception:
        return False


if __name__ == '__main__':
    # 12-19: views of one conversation run as parallel processes (FACES_PAR=1, the batch sets it) and a view whose
    # npz is already complete is skipped (FACES_REDO=1 forces a redo). Per-view results are unchanged.
    ci = conv_info(sys.argv[1]); conv = sys.argv[1]
    ps = [int(x) for x in sys.argv[2:]] or ci['cams']
    if os.environ.get('FACES_REDO') != '1':
        skip = [p for p in ps if view_done(conv, p)]
        if skip:
            print(f'skip finished views {skip}', flush=True)
        ps = [p for p in ps if p not in skip]
    if os.environ.get('FACES_PAR') == '1' and len(sys.argv) == 2 and len(ps) > 1:
        import subprocess
        procs = [subprocess.Popen([sys.executable, '-m', 'labels.faces', conv, str(p)]) for p in ps]
        sys.exit(max(pr.wait() for pr in procs))
    for p in ps:
        run_view(ci, p)
