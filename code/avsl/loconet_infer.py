"""LoCoNet (CVPR'24, AVA weights) on the EgoCom asd_cache: one speaking score per face-frame, like asd_infer.py.

Follows LoCoNet's own evaluation (dataLoader_multiperson val set + loconet.evaluate_network): the target face plus up to
2 context faces that are on screen at the centre frame (shuffled; padded with repeats when fewer), each as 112 x 112
gray box crops (face112box.npy, zeros where a context face is absent), audio = VGGish log-mel (64 bands, 25 ms / 10 ms)
of the int16-scale 16 kHz mono waveform, score = AV head of the target row. One change: LoCoNet scores a whole AVA track
at once; our tracks can last minutes, so tracks are cut into equal windows of at most 500 frames (20 s).
记什么: $ASD_CACHE/<conv>/P<p>/score_<name>.npy  float32 [M] (logit difference speaking - not speaking)
怎么用: python -m avsl.loconet_infer --weights <...>/weights/loconet_ava.model --device npu:0 [--part i --nparts n]
"""
import argparse, math, os, random, sys, time, types
from types import SimpleNamespace
import numpy as np, torch
from .asd_crops import ASD_CACHE, CACHE, split
from labels.common import FPS, MODELS, conv_info

WMAX, S = 500, 3


def build(weights, dev):
    sys.modules.setdefault('resampy', types.ModuleType('resampy'))      # only used for non-16 kHz input
    root = os.path.join(MODELS, 'LoCoNet_ASD'); sys.path.insert(0, root)
    from torchvggish import vggish as VG
    d = list(VG.VGGish.__init__.__defaults__); d[1] = False                # pretrained=False: weights come from the ckpt
    VG.VGGish.__init__.__defaults__ = tuple(d)
    from model.loconet_encoder import locoencoder
    cfg = SimpleNamespace(MODEL=SimpleNamespace(NUM_SPEAKERS=S, CLIP_LENGTH=200, AV='speaker_temporal', AV_layers=3,
                                                ADJUST_ATTENTION=0))
    m = locoencoder(cfg); sd = torch.load(weights, map_location='cpu')
    strip = lambda k: k[len('model.module.'):] if k.startswith('model.module.') else k[7:] if k.startswith('module.') else k
    sd = {strip(k): v for k, v in sd.items()}            # released ckpt: 'model.module.model.*', 'model.module.lossAV.*'
    miss = m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('model.')}, strict=True)
    fc = torch.nn.Linear(256, 2); fc.weight.data = sd['lossAV.FC.weight']; fc.bias.data = sd['lossAV.FC.bias']
    m.audioEncoder.device = torch.device(dev)
    from torchvggish import vggish_input
    return m.eval().to(dev), fc.eval().to(dev), vggish_input


def logmel(vi, wav, k0, T):
    """[4T, 64] VGGish log-mel of frames k0..k0+T (LoCoNet's load_single_audio, fps 25)."""
    a = wav[int(k0 * 640): int((k0 + T) * 640)].astype(np.float64)
    return vi.waveform_to_examples(a, 16000, T, 25.0, return_tensor=False)


@torch.no_grad()
def score_view(m, fc, vi, dev, face, wav, meta, rng):
    off, f0s, lens = (meta[k].astype(int) for k in ('off', 'f0', 'len'))
    sc = np.full(len(face), np.nan, np.float32)
    for ti in range(len(off)):
        nw = math.ceil(lens[ti] / WMAX); edges = np.linspace(0, lens[ti], nw + 1).astype(int)
        for w in range(nw):
            j0, j1 = edges[w], edges[w + 1]; T = j1 - j0; k0 = f0s[ti] + j0; kc = k0 + T // 2
            others = [u for u in range(len(off)) if u != ti and f0s[u] <= kc < f0s[u] + lens[u]]
            rng.shuffle(others)
            ctx = [ti] + others[:S - 1]
            while len(ctx) < S:
                ctx.append(ti if len(ctx) == 1 and not others else rng.choice(ctx[1:]))
            v = np.zeros((S, T, 112, 112), np.float32)
            for si, u in enumerate(ctx):
                a0, a1 = max(k0, f0s[u]), min(k0 + T, f0s[u] + lens[u])
                if a1 > a0:
                    r0 = off[u] + a0 - f0s[u]
                    v[si, a0 - k0:a1 - k0] = face[r0:r0 + (a1 - a0)]
            au = torch.from_numpy(logmel(vi, wav, k0, T).astype(np.float32))[None, None].to(dev)   # [1, 1, 4T, 64]
            vf = torch.from_numpy(v).to(dev)                                                    # [S, T, 112, 112]
            ea = m.forward_audio_frontend(au); ev = m.forward_visual_frontend(vf)
            ea = ea.repeat(S, 1, 1); ea, ev = m.forward_cross_attention(ea, ev)
            o = fc(m.forward_audio_visual_backend(ea, ev, 1, S)).view(1, S, T, 2)[0, 0].float().cpu().numpy()
            sc[off[ti] + j0: off[ti] + j1] = o[:, 1] - o[:, 0]
    return sc


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--name', default='loconet_ava'); a.add_argument('--weights', required=True)
    a.add_argument('--device', default='npu:0'); a.add_argument('--split', default='test')
    a.add_argument('--part', type=int, default=0); a.add_argument('--nparts', type=int, default=1); a = a.parse_args()
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    m, fc, vi = build(a.weights, a.device); rng = random.Random(0)
    views = [(c, p) for c in split(a.split) for p in conv_info(c)['cams']
             if os.path.exists(os.path.join(ASD_CACHE, c, f'P{p}', 'DONE_box'))][a.part::a.nparts]
    for c, p in views:
        d = os.path.join(ASD_CACHE, c, f'P{p}'); out = d + f'/score_{a.name}.npy'
        if os.path.exists(out): continue
        t0 = time.time(); meta = np.load(os.path.join(CACHE, c, f'P{p}', 'meta.npz'))
        face = np.load(d + '/face112box.npy', mmap_mode='r')
        wav = np.load(os.path.join(CACHE, c, f'P{p}', 'audio16k.npy'), mmap_mode='r').astype(np.float32).mean(1)
        sc = score_view(m, fc, vi, a.device, face, wav, meta, rng)
        np.save(out + '.tmp.npy', sc); os.replace(out + '.tmp.npy', out)
        print(f'{c} P{p} rows {len(sc)} {time.time() - t0:.0f}s', flush=True)
    print('INFER_DONE', a.name, len(views), flush=True)


if __name__ == '__main__':
    main()
