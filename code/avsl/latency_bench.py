"""12-25 compute time of ONE online step (one view, one 0.2 s step, batch 1) of every part of the system, on one card.

The online system emits a result every 0.2 s (5 frames at 25 fps). Per step it must run, in order:
  scrfd   face detection on the 5 new frames (SCRFD-10G, 640 px; labels.faces.detect)          -> x5 per step
  arc     ArcFace on the new face crops (<= K faces, upper bound: all K every step; labels.faces.embed)
  orb     wearer head yaw from the new 5 fps frame vs the previous one (ORB + match, avsl.video_yaw, CPU)
  dolphin lip + audio-visual features of the K faces (1.28 s audio, 32 mouth frames; avsl.dolphin_feats.feats)
  whisper speech features, causal window = past 6 s + 0.64 s (avsl.whisper_feats.causal_bins, fp16)
  wavlm   voice embedding of the 2 s window ending 0.64 s ahead (WavLM-base-plus-sv)
  gcc     binaural GCC-PHAT input of the window (zhao_data audio(), CPU)
  c2l     the causal model on the past 6 s (31 windows, as trained; no key/value cache)
  memory  identity memory + linking + tracks (avsl.memory, CPU): whole-test wall time / number of windows (--memory 1)
Timing: median and 90th percentile over --n runs after --warm runs; NPU synchronised after every run.
Random tensors where content does not change the work (network inputs of fixed size), real data where it does
(SCRFD on a real frame -> NMS, ORB on real frames, real audio for log-mel / GCC).
记什么: prints LAT <part> median_ms p90_ms per_step_ms and LAT_TOTAL; --out <json> keeps the table
怎么用: . $R/zhao_env.sh; cd $R/code; export AVSL_CACHE=$R/avsl_cache EGO_META=$R/meta EGO_ROOT=$R/egocom EGO_OUT=$R/labels_out AVSL_K=4 \
        EGO_MODELS=$R/models EGO_DEV=npu:0 DOLPHIN_DIR=$R/third_party/dolphin AVSL_LAGS=66 AVSL_NP=30 HF_HOME=$R/hf HF_HUB_OFFLINE=1; ASCEND_RT_VISIBLE_DEVICES=6 \
        python -m avsl.latency_bench --ck $R/percep/C2L/ckpt/best_ep17.pt --out $R/work/latency_1225.json
"""
import argparse, glob, json, os, time
import numpy as np, torch

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'


def timeit(fn, n, warm, sync):
    for _ in range(warm): fn()
    sync(); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000), float(np.percentile(ts, 90) * 1000)


def real_frames(detect, n=2):
    """two consecutive 5 fps frames (BGR) of a real EgoCom 720p video, the first with >= 1 detected face"""
    import cv2
    vids = sorted(p for p in glob.glob(f'{R}/egocom/egocom720p/**/*', recursive=True) if p.lower().endswith('.mp4'))
    for vi in range(len(vids)):
        vid = vids[(len(vids) // 2 + vi) % len(vids)]; cap = cv2.VideoCapture(vid)
        for t in range(60, 600, 30):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30 * t); ok, fr = cap.read()
            if not ok: break
            if len(detect(fr)[0]):
                for _ in range(5): cap.read()
                ok, fr2 = cap.read()
                if ok: return [fr, fr2], f'{vid} t={t}s'
    raise RuntimeError('no frame with a face')


def main():
    g = argparse.ArgumentParser()
    g.add_argument('--ck', required=True); g.add_argument('--device', default='npu:0'); g.add_argument('--n', type=int, default=50)
    g.add_argument('--warm', type=int, default=10); g.add_argument('--out', default=''); g.add_argument('--memory', type=int, default=1)
    a = g.parse_args(); dev = a.device
    import torch_npu  # noqa: F401
    torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    sync = lambda: torch.npu.synchronize()
    K = int(os.environ.get('AVSL_K', 4)); res = {}

    def rec(name, ms, per_step_mult=1.0, note=''):
        res[name] = {'median_ms': round(ms[0], 2), 'p90_ms': round(ms[1], 2), 'per_step_ms': round(ms[0] * per_step_mult, 2), 'note': note}
        print('LAT', name, res[name], flush=True)

    # ---- faces: SCRFD + ArcFace (labels.faces, the face stage of the pipeline) ----
    from labels import faces as LF
    frs, vid = real_frames(LF.detect); print('VIDEO', vid, frs[0].shape, flush=True)
    boxes, scores, kps = LF.detect(frs[0]); print('FACES_IN_FRAME', len(boxes), flush=True)
    rec('scrfd', timeit(lambda: LF.detect(frs[0]), a.n, a.warm, sync), 5, 'per frame incl. pre/post-processing; detection at 25 fps -> 5 frames per step')
    try:                                                       # the 5 frames of a step in one forward (network only)
        net = LF._onnx('det_10g.onnx'); x5 = torch.randn(5, 3, LF.DET_SIZE, LF.DET_SIZE, device=dev)
        with torch.no_grad():
            m1 = timeit(lambda: net(x5[:1]), a.n, a.warm, sync); m5 = timeit(lambda: net(x5), a.n, a.warm, sync)
        print('LAT_INFO scrfd_net batch1 %.2f ms batch5 %.2f ms' % (m1[0], m5[0]), flush=True)
    except Exception as e:
        print('LAT_INFO scrfd batch5 failed', repr(e)[:200], flush=True)
    crops = [LF.arc_crop(frs[0], kps[i % max(len(kps), 1)]) if len(kps) else np.zeros((112, 112, 3), np.uint8) for i in range(K)]
    rec('arc', timeit(lambda: LF.embed(crops), a.n, a.warm, sync), 1, f'{K} crops per step (upper bound)')

    # ---- head yaw: ORB on two consecutive 5 fps frames (CPU) ----
    import cv2
    from .video_yaw import make_orb_matcher, W
    orb, bf = make_orb_matcher()
    def yaw():
        ga, gb = [cv2.cvtColor(cv2.resize(f, (W, int(f.shape[0] * W / f.shape[1]))), cv2.COLOR_BGR2GRAY) for f in frs]
        ka, da = orb.detectAndCompute(ga, None); kb, db = orb.detectAndCompute(gb, None)
        return bf.match(da, db) if da is not None and db is not None else []
    rec('orb', timeit(yaw, a.n, a.warm, lambda: None), 1, 'CPU, one new frame per step (both frames recomputed: upper bound)')

    # ---- DOLPHIN lips + AV fusion for K faces ----
    from .dolphin_feats import build_dolphin, feats, WIN
    dm = build_dolphin('pre', os.environ.get('DOLPHIN_DIR', f'{R}/third_party/dolphin')).eval().to(dev)
    mouth = torch.randn(1, K, 1, 32, 88, 88, device=dev); fval = torch.ones(1, K, dtype=torch.bool, device=dev)
    wav = torch.randn(1, WIN, device=dev) * 0.05
    with torch.no_grad():
        rec('dolphin', timeit(lambda: feats(dm, mouth, fval, wav, False), a.n, a.warm, sync), 1, f'{K} faces, 1.28 s audio')
    del dm; torch.npu.empty_cache()

    # ---- Whisper (GateFusion encoder), causal window, fp16 ----
    base_dir = sorted(glob.glob(f"{os.environ['AVSL_CACHE']}/*/P1"))[0]
    aud = np.load(f'{base_dir}/audio16k.npy', mmap_mode='r'); wv = aud[:16000 * 120].astype(np.float32).mean(1) / 32768.0
    from .whisper_feats import load_encoder, half_enc, causal_bins
    enc = half_enc(load_encoder(dev)); k0 = 25 * 60
    with torch.no_grad():
        rec('whisper', timeit(lambda: causal_bins(enc, wv, [k0], 6.0, dev, 1, bs=1), a.n, a.warm, sync), 1, 'past 6 s + 0.64 s, fp16, incl. log-mel on CPU')
    del enc; torch.npu.empty_cache()

    # ---- WavLM-SV voice embedding, 2 s ----
    from .spk_feats import load_model, SR
    sm, fe = load_model(dev); x2 = wv[16000 * 58:16000 * 60]
    def spk():
        inp = fe([x2], sampling_rate=SR, return_tensors='pt', padding=False)
        return sm(inp['input_values'].to(dev)).embeddings
    with torch.no_grad():
        rec('wavlm', timeit(spk, a.n, a.warm, sync), 1, '2 s window')
    del sm; torch.npu.empty_cache()

    # ---- the causal model + binaural GCC (real EgoCom test chunk) ----
    from .stream import Chunks, make, NP, KEYS
    from . import train_zhao as T
    ch = Chunks('egocom', 'test', False, True); base = ch.base
    V = base.views[0]; kk = int(ch.kk[200])
    if getattr(V, 'gcc', None) is not None: V.gcc = None
    rec('gcc', timeit(lambda: base.audio(V, kk), a.n, a.warm, lambda: None), 1, 'binaural, CPU')
    ns = argparse.Namespace(speech=1, device=dev, lage=1, nlayer=2)
    model = make(ns, a.ck).eval(); b = ch[1]; Tn = NP + 1
    bb = {k2: (v[None, :Tn] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(b['valid']) else v[None] if torch.is_tensor(v) else v) for k2, v in b.items()}
    bb = T.to(bb, dev); print('C2L_INPUT', {k2: tuple(v.shape) for k2, v in bb.items() if torch.is_tensor(v)}, flush=True)
    with torch.no_grad():
        rec('c2l', timeit(lambda: model(bb), a.n, a.warm, sync), 1, f'{Tn} windows (6 s past + now), fp32, batch 1, no KV cache')
    nparam = sum(p.numel() for p in model.parameters()); print('C2L_PARAMS', nparam, flush=True)

    # ---- memory (CPU): whole EgoCom test wall time / windows ----
    if a.memory:
        import subprocess
        S = f'{R}/s1x/C2L_s1'; O = f'{R}/work/lat_tmp'; os.makedirs(O, exist_ok=True)
        cmd = ['python3', '-m', 'avsl.memory', '--srcs', 'egocom', '--s1', S, '--idx', f'{S}/idx', '--proj', f'{R}/ident/proj1/proj.pt',
               '--link_suffix', '_on', '--save_tracks', f'{R}/ec/trackgt/egocom_box2az_v2.json', '--video_yaw', f'{R}/ec/meta9/video_yaw_v2.json',
               '--out', O, '--name', 'LAT']
        env = dict(os.environ, AVSL_CACHE=f'{R}/ec/avsl_cache', EGO_ROOT=f'{R}/ec/root', EGO_META=f'{R}/ec/meta9')
        t = time.perf_counter(); p = subprocess.run(cmd, env=env, capture_output=True, text=True); wall = time.perf_counter() - t
        nwin = len(ch.kk); print('MEMORY_RUN rc', p.returncode, 'wall_s', round(wall, 1), 'windows', nwin, (p.stdout + p.stderr)[-300:], flush=True)
        ms = wall * 1000 / nwin; rec('memory', (ms, ms), 1, f'CPU, EgoCom test wall {wall:.0f} s incl. loading / {nwin} windows (upper bound)')

    tot = sum(v['per_step_ms'] for v in res.values())
    res['_total'] = {'per_step_ms': round(tot, 1), 'step_ms': 200, 'realtime_factor': round(tot / 200, 3),
                     'lookahead_ms': 640, 'latency_ms': round(640 + tot, 1), 'device': 'Ascend 910B2 (one card) + server CPU'}
    print('LAT_TOTAL', res['_total'], flush=True)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
