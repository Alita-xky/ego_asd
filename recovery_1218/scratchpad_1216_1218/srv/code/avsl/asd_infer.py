"""Run an off-the-shelf ASD model (Light-ASD) on the asd_cache crops: one speaking score per face-frame.

记什么 ($ASD_CACHE/<conv>/P<p>/score_<name>.npy): float32 [M] logit of class 'speaking', row-aligned with face112.npy
(NaN where not computed). Scoring = the Light-ASD / TalkNet Columbia demo: each track is cut into windows of 1, 2, 4
and 6 s, every window scored on its own, the four per-frame results averaged.
怎么用: python -m avsl.asd_infer --name lightasd_ava --weights <...>/pretrain_AVA_CVPR.model --device npu:0
        python -m avsl.asd_infer --arch talknet --name talknet_ava --weights <...>/weights/talknet_ava.model
        [--split test] [--part 0 --nparts 1]
"""
import argparse, glob, os, sys, time
import numpy as np, torch
from .asd_crops import ASD_CACHE, CACHE, split
from labels.common import FPS, MODELS, conv_info

DURS = (1, 2, 4, 6)


def light_asd(weights, dev):
    sys.path.insert(0, glob.glob(os.path.join(MODELS, 'Light-ASD*'))[0])
    from model.Model import ASD_Model
    m = ASD_Model().eval(); sd = torch.load(weights, map_location='cpu')
    if 'model' in sd and isinstance(sd['model'], dict):       # our fine-tuned checkpoints
        sd = sd['model']
    m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('model.')})
    fc = torch.nn.Linear(128, 2); fc.weight.data = sd['lossAV.FC.weight'].cpu(); fc.bias.data = sd['lossAV.FC.bias'].cpu()
    m.to(dev)
    if dev.startswith('npu'):      # Ascend cannot build the GRU op: GRU + fc on CPU (labels/faces.py, relerr 1e-6)
        m.GRU.cpu()
    return m, fc.eval()


def talknet(weights, dev):
    sys.path.insert(0, os.path.join(MODELS, 'TalkNet-ASD'))
    from model.talkNetModel import talkNetModel
    m = talkNetModel().eval(); sd = torch.load(weights, map_location='cpu')
    m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('model.')})
    fc = torch.nn.Linear(256, 2); fc.weight.data = sd['lossAV.FC.weight'].cpu(); fc.bias.data = sd['lossAV.FC.bias'].cpu()
    return m.to(dev), fc.eval().to(dev)


ARCH = 'lightasd'; DIFF = False


@torch.no_grad()
def score_track(m, fc, dev, gray, mfcc):
    T = len(gray); res = []
    for dur in DURS:
        sc = []
        for i in range(0, T, dur * FPS):
            v = torch.from_numpy(gray[i:i + dur * FPS].astype(np.float32))[None].to(dev)
            a = torch.from_numpy(mfcc[4 * i: 4 * (i + v.shape[1])].astype(np.float32))[None]
            if a.shape[1] < 4 * v.shape[1]:
                a = torch.nn.functional.pad(a, (0, 0, 0, 4 * v.shape[1] - a.shape[1]))
            fa, fv = m.forward_audio_frontend(a.to(dev)), m.forward_visual_frontend(v)
            if ARCH == 'talknet':
                fa, fv = m.forward_cross_attention(fa, fv)
                lg = fc(m.forward_audio_visual_backend(fa, fv)).float().cpu().numpy()
            else:
                out = m.forward_audio_visual_backend(fa.float().cpu(), fv.float().cpu())
                lg = fc(out).numpy()
            sc.append(lg[:, 1] - lg[:, 0] if DIFF else lg[:, 1])     # 12-04 --diff: logit difference = the model's own decision rule at 0
        res.append(np.concatenate(sc)[:T])
    return np.mean(res, 0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--name', required=True); a.add_argument('--weights', required=True)
    a.add_argument('--device', default='npu:0'); a.add_argument('--split', default='test')
    a.add_argument('--part', type=int, default=0); a.add_argument('--nparts', type=int, default=1)
    a.add_argument('--arch', default='lightasd', choices=['lightasd', 'talknet'])
    a.add_argument('--crops', default='face112', choices=['face112', 'face112ava']); a.add_argument('--diff', type=int, default=0, help='save speaking - not-speaking logit (threshold 0 = p 0.5) instead of the speaking logit')
    a = a.parse_args(); global DIFF; DIFF = bool(a.diff)
    global ARCH; ARCH = a.arch
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    m, fc = (talknet if a.arch == 'talknet' else light_asd)(a.weights, a.device)
    views = [(c, p) for c in split(a.split) for p in conv_info(c)['cams']
             if os.path.exists(os.path.join(ASD_CACHE, c, f'P{p}', 'DONE' if a.crops == 'face112' else 'DONE_ava'))]
    views = views[a.part::a.nparts]
    for c, p in views:
        d = os.path.join(ASD_CACHE, c, f'P{p}'); out = d + f'/score_{a.name}.npy'
        if os.path.exists(out):
            continue
        t0 = time.time(); meta = np.load(os.path.join(CACHE, c, f'P{p}', 'meta.npz'))
        face = np.load(d + f'/{a.crops}.npy', mmap_mode='r'); mf = np.load(d + '/mfcc.npy')
        sc = np.full(len(face), np.nan, np.float32)
        for o, f0, ln in zip(meta['off'], meta['f0'], meta['len']):
            o, f0, ln = int(o), int(f0), int(ln)
            sc[o:o + ln] = score_track(m, fc, a.device, np.asarray(face[o:o + ln]), mf[4 * f0: 4 * (f0 + ln)])
        np.save(out + '.tmp.npy', sc); os.replace(out + '.tmp.npy', out)
        print(f'{c} P{p} rows {len(sc)} {time.time() - t0:.0f}s', flush=True)
    print('INFER_DONE', a.name, len(views), flush=True)


if __name__ == '__main__':
    main()
