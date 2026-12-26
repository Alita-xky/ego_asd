"""12-26 compute time of ONE online update of each baseline, same protocol as avsl.latency_bench (one view, batch 1,
K faces, --warm runs then the median of --n runs, NPU synchronised after every run, one Ascend 910B2 + server CPU).

  asd   TalkNet / Light-ASD (fine-tuned weights). The official demo scores each face track on clips of 1, 2, 4 and 6 s
        and averages; an update re-runs the four clips ending now. Main number: the K faces batched per clip length
        (favourable to the baseline); LAT_INFO also gives the as-run loop (one face at a time). Light-ASD runs its GRU
        and classifier on the CPU, as in our runs (Ascend cannot build the GRU op). mfcc = 13 MFCC of the 6 s audio (CPU).
  dz    online DiariZen, one 0.4 s update: segmentation model on the past 8 s + speaker embeddings of the up to 4 local
        speakers (upper bound) + 11-frame median filter + one diart-style clustering step (CPU, real cached windows).
Shared parts (SCRFD, ArcFace, GCC-PHAT) are not re-timed here: they come from latency_bench (latency_1225.json).
记什么: LAT <part> {median_ms, p90_ms} lines; --out <json>
怎么用: . $R/zhao_env.sh; export EGO_MODELS=$R/models AVSL_K=4; ASCEND_RT_VISIBLE_DEVICES=0 python -m avsl.latency_base --part asd --out $R/work/latency_base_asd.json
        (dz: also HF_HOME=$R/audio_only/hf HF_HUB_OFFLINE=1; DiariZen + its pure-python deps are appended to sys.path)
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'
A = f'{R}/audio_only'


def timeit(fn, n, warm, sync):
    for _ in range(warm): fn()
    sync(); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000), float(np.percentile(ts, 90) * 1000)


def part_asd(a, dev, sync, K, rec):
    import python_speech_features as psf
    from . import asd_infer as AI
    wav = (np.random.randn(16000 * 6) * 3000).astype(np.int16)
    rec('mfcc', timeit(lambda: psf.mfcc(wav, 16000, numcep=13, winlen=0.025, winstep=0.010), a.n, a.warm, lambda: None), 'CPU, 6 s audio')
    mf = psf.mfcc(wav, 16000, numcep=13, winlen=0.025, winstep=0.010).astype(np.float32)
    gray = (np.random.rand(K, 150, 112, 112) * 255).astype(np.float32)
    for arch, w in (('talknet', f'{R}/base/runs/talknet_ft_m3/best.model'), ('lightasd', f'{R}/base/runs/lightasd_ft_m3/best.model')):
        m, fc = (AI.talknet if arch == 'talknet' else AI.light_asd)(w, dev)

        def clip(v, au):                                       # one clip, exactly the asd_infer.score_track forward
            fa, fv = m.forward_audio_frontend(au.to(dev)), m.forward_visual_frontend(v.to(dev))
            if arch == 'talknet':
                fa, fv = m.forward_cross_attention(fa, fv)
                return fc(m.forward_audio_visual_backend(fa, fv)).float().cpu().numpy()
            return fc(m.forward_audio_visual_backend(fa.float().cpu(), fv.float().cpu())).numpy()

        def batched():                                         # K faces in one forward per clip length
            for d in AI.DURS:
                T = 25 * d; v = torch.from_numpy(gray[:, -T:]); au = torch.from_numpy(mf[-4 * T:])[None].expand(K, -1, -1).contiguous()
                clip(v, au)

        def loop():                                            # as run: one face at a time
            for k in range(K):
                for d in AI.DURS:
                    T = 25 * d; clip(torch.from_numpy(gray[k:k + 1, -T:]), torch.from_numpy(mf[-4 * T:])[None])
        with torch.no_grad():
            rec(arch, timeit(batched, a.n, a.warm, sync), f'{K} faces batched, clips 1+2+4+6 s ending now')
            ml = timeit(loop, a.n, a.warm, sync)
        print('LAT_INFO', arch, 'as-run loop (one face at a time) median %.2f p90 %.2f ms' % ml, flush=True)
        res_info[arch + '_loop'] = {'median_ms': round(ml[0], 2), 'p90_ms': round(ml[1], 2)}
        print('PARAMS', arch, sum(p.numel() for p in m.parameters()), flush=True)
        del m, fc; torch.npu.empty_cache()


def part_dz(a, dev, sync, rec):
    sys.path.insert(0, f'{R}/code/audio_only')
    for p in (f'{A}/DiariZen', f'{A}/DiariZen/pyannote-audio', f'{A}/venv/lib/python3.11/site-packages'):
        sys.path.append(p)                                     # after the main env: its torch / numpy / scipy win
    import pyannote                                            # namespace package: add DiariZen's pyannote.audio + pipeline
    for p in (f'{A}/DiariZen/pyannote-audio/pyannote', f'{A}/venv/lib/python3.11/site-packages/pyannote'):
        pyannote.__path__.append(p)
    import torchaudio                                          # torchaudio 2.10 dropped these; pyannote 3.1 only names them
    for n, v in (('AudioMetaData', type('AudioMetaData', (), {})), ('list_audio_backends', lambda: ['soundfile'])):
        if not hasattr(torchaudio, n): setattr(torchaudio, n, v)
    import diarizen_online as DO
    from scipy.ndimage import median_filter
    from diarizen.pipelines.inference import DiariZenPipeline
    pipe = DiariZenPipeline.from_pretrained('BUT-FIT/diarizen-wavlm-large-s80-md-v2')
    seg = pipe._segmentation.model.eval().to(dev); emb = pipe._embedding
    print('TYPES', type(seg).__name__, type(emb).__name__, flush=True)
    emb.to(torch.device(dev))
    N = int(DO.W * DO.SR); x = torch.randn(1, 1, N) * 0.05
    with torch.no_grad():
        rec('dz_seg', timeit(lambda: seg(x.to(dev)).float().cpu(), a.n, a.warm, sync), 'segmentation, past 8 s, incl. host copies')
        F = seg(x.to(dev)).shape[1]; print('SEG_FRAMES', F, flush=True)
        wb = (torch.randn(4, 1, N) * 0.05); mb = torch.ones(4, F)
        rec('dz_emb', timeit(lambda: emb(wb, masks=mb), a.n, a.warm, sync), '4 local speakers (upper bound), 8 s masked')
    d = (np.random.rand(1, F, 4) > 0.7).astype(np.uint8)
    rec('dz_filter', timeit(lambda: median_filter(d, size=(1, 11, 1), mode='reflect'), a.n, a.warm, lambda: None), 'CPU, one update')
    f = sorted(glob.glob(f'{A}/online/test/easycom9/*.npz'))[0]; z = dict(np.load(f)); C = z['seg'].shape[0]
    t = time.perf_counter(); DO.cluster(z, 0.7); ms = (time.perf_counter() - t) * 1000 / C
    rec('dz_cluster', (ms, ms), f'CPU, whole-file clustering / {C} updates ({os.path.basename(f)})')


res_info = {}


def main():
    g = argparse.ArgumentParser()
    g.add_argument('--part', required=True, choices=['asd', 'dz']); g.add_argument('--device', default='npu:0')
    g.add_argument('--n', type=int, default=50); g.add_argument('--warm', type=int, default=10); g.add_argument('--out', default='')
    a = g.parse_args(); dev = a.device
    import torch_npu  # noqa: F401
    torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    sync = lambda: torch.npu.synchronize()
    K = int(os.environ.get('AVSL_K', 4)); res = {}

    def rec(name, ms, note=''):
        res[name] = {'median_ms': round(ms[0], 2), 'p90_ms': round(ms[1], 2), 'note': note}
        print('LAT', name, res[name], flush=True)
    part_asd(a, dev, sync, K, rec) if a.part == 'asd' else part_dz(a, dev, sync, rec)
    res['_info'] = res_info
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
