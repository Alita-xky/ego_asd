"""Stage-1 export: the trained per-window model (joint_zhao W3) run over a source's splits, keeping per sample the
fused tokens the temporal / identity-memory stage (avsl.temporal) builds on. Row i = EgoComZhao(split)[i] of that
source (same order as dolphin / whisper / spk feature rows), face slots padded to 8 as in joint_zhao.Pad.
记什么: <out>/<src>_<split>_{f [N,8,192] face-token outputs, a [N,192] audio CLS out, s [N,192] speech-token out,
        fl [N,8] face logits, st [N,4] state logits, dr [N,8] direction logits, fvalid [N,8], flabel [N,8], box [N,8,4],
        state [N], wearer [N], off [N]}.npy  + <src>_<split>_done.txt
怎么用: python -m avsl.s1_export --ck <best.pt> --src ego4d --splits train,val,test --out $R/s1x/J4E9_W3_s1 --device npu:0
"""
import argparse, os, time
import numpy as np, torch
from torch.utils.data import DataLoader
from . import joint_zhao as J, train_zhao as T
from .zhao_dolphin import ZhaoDolphin
from .zhao_data import NPAIR

K, D = 8, 192


def main():
    g = argparse.ArgumentParser(); g.add_argument('--ck', required=True); g.add_argument('--src', required=True)
    g.add_argument('--splits', default='train,val,test'); g.add_argument('--out', required=True)
    g.add_argument('--device', default='npu:0'); g.add_argument('--bs', type=int, default=256); g.add_argument('--workers', type=int, default=8)
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    T.ARGS = argparse.Namespace(model='dolphin', face=1, lam=0.1, lam_face=1.0, aux=2)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    sd = torch.load(a.ck, map_location='cpu'); ncfg = 4 if (sd.get('args') or {}).get('cfg') else 0
    model = ZhaoDolphin(1536, aux=2, face=1, speech=2560, avh=0, in_ch=NPAIR, ncfg=ncfg).to(a.device)
    model.load_state_dict(sd['model']); model.eval(); model.keep_tokens = True
    for split in a.splits.split(','):
        if os.path.exists(f'{a.out}/{a.src}_{split}_done.txt'): continue
        ds = J.build(a.src, split, False, 1); N = len(ds); t0 = time.time()
        mm = lambda name, shape, dt: np.lib.format.open_memmap(f'{a.out}/{a.src}_{split}_{name}.npy', 'w+', dt, shape)
        A = {'f': mm('f', (N, K, D), np.float16), 'a': mm('a', (N, D), np.float16), 's': mm('s', (N, D), np.float16),
             'fl': mm('fl', (N, K), np.float32), 'st': mm('st', (N, 4), np.float32), 'dr': mm('dr', (N, K), np.float32),
             'fvalid': mm('fvalid', (N, K), bool), 'flabel': mm('flabel', (N, K), np.int8), 'box': mm('box', (N, K, 4), np.float16),
             'state': mm('state', (N,), np.int8), 'wearer': mm('wearer', (N,), np.int8), 'off': mm('off', (N,), np.int8)}
        i0 = 0
        with torch.no_grad():
            for b in DataLoader(ds, a.bs, num_workers=a.workers):
                n = len(b['gt']); bd = T.to(b, a.device); _, aux = T.run(model, bd); tk = model.last; sl = slice(i0, i0 + n)
                A['f'][sl] = tk['f'].half().cpu().numpy(); A['a'][sl] = tk['a'].half().cpu().numpy(); A['s'][sl] = tk['s'].half().cpu().numpy()
                A['fl'][sl] = aux['face'].float().cpu().numpy(); A['st'][sl] = aux['state'].float().cpu().numpy(); A['dr'][sl] = aux['dir'].float().cpu().numpy()
                A['fvalid'][sl] = b['fvalid'].numpy(); A['flabel'][sl] = b['flabel'].numpy().astype(np.int8); A['box'][sl] = b['box'].numpy().astype(np.float16)
                A['state'][sl] = b['state'].numpy().astype(np.int8); A['wearer'][sl] = b['wearer'].numpy().astype(np.int8); A['off'][sl] = b['off'].numpy().astype(np.int8)
                i0 += n
                if (i0 // a.bs) % 200 == 0: print(f'{a.src} {split} {i0}/{N} {time.time() - t0:.0f}s', flush=True)
        assert i0 == N, (i0, N)
        for v in A.values(): v.flush()
        open(f'{a.out}/{a.src}_{split}_done.txt', 'w').write(f'{N} rows {time.time() - t0:.0f}s ck {a.ck}\n')
        print('EXPORT_DONE', a.src, split, N, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
