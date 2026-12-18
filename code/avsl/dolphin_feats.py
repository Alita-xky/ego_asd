"""Frozen DOLPHIN features for every (sample, face) of the Zhao-format EgoCom samples (runs B, C, D).

Samples and face slots are exactly those of avsl.zhao_data.EgoComZhao (same index order, same <= 4 faces per sample,
same order of faces), so feature row i belongs to EgoComZhao(split)[i].
Per face (float16), from DOLPHIN (JusperLee/Dolphin) on the ear-mix 16 kHz waveform (1.28 s centred on the frame)
and the face's 32 mouth frames (88x88 centre crop, DOLPHIN normalisation):
  [0:1024)    AV fusion output (modalfuse: audio features conditioned on this face's lips), 128 ch x 8 time bins
  [1024:1536) lip features (video_blocks output), 64 ch x 8 time bins
  --sep only:
  [1536:2560) separator output (last stage), 128 ch x 8 time bins
  [2560:2568) level of the separated "this face's voice" relative to the mixture, dB, 8 time bins
--mode pre = released DOLPHIN weights; --mode rand = same architecture, random init (seed 0), for the control run C.
记什么: <out>/<split>_feats.npy [N, 4, D] float16, <split>_fvalid.npy [N, 4] bool, <split>_done_<shard>.txt
怎么用: python -m avsl.dolphin_feats --split train --mode pre --sep --shard 0 --nshards 7 --device npu:1 --out <dir>
        (first call with --init creates the arrays for all splits)
"""
import argparse, inspect, json, os, sys, glob, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from .zhao_data import EgoComZhao, VT, FPS

SR, WIN, MEAN, STD = 16000, 20480, 0.421, 0.165
CH = int(os.environ.get('DOLPHIN_CHUNK', 32))       # faces per DOLPHIN forward
K = int(os.environ.get('AVSL_K', 4))                  # faces per sample (EasyCom: 6)


def split_convs(name):
    import csv
    rows = list(csv.DictReader(open(os.path.join(os.environ.get('EGO_META', '/scratch/ego_label/meta'), 'video_info.csv'))))
    return sorted({r['conversation_id'] for r in rows if r[name] == 'True'})


class FaceInputs(Dataset):
    """mouth clips + ear-mix waveform for samples [lo, hi) of EgoComZhao(split)."""
    def __init__(self, base, lo, hi):
        self.b, self.lo, self.hi = base, lo, hi
        self.cache = os.environ.get('AVSL_CACHE')
        self.paths = [V.dir for V in base.views]
        self._mm = {}

    def __len__(self):
        return self.hi - self.lo

    def arr(self, vi, name):
        key = (vi, name)
        if key not in self._mm:
            self._mm[key] = np.load(os.path.join(self.paths[vi], name), mmap_mode='r')
        return self._mm[key]

    def __getitem__(self, j):
        i = self.lo + j; vi, k = self.b.index[i]; V = self.b.views[vi]; m = V.m
        mouth_all, aud = self.arr(vi, 'mouth.npy'), self.arr(vi, 'audio16k.npy')
        tis = sorted(V.at.get(k, []), key=lambda ti: (m['note'][ti] == 2, ti))[:K]
        mouth = np.zeros((K, 1, VT, 88, 88), np.float32); fvalid = np.zeros(K, bool)
        for s, ti in enumerate(tis):
            f0, ln, off = m['f0'][ti], m['len'][ti], m['off'][ti]; fvalid[s] = True
            for t in range(VT):
                kk = k - VT // 2 + t
                if f0 <= kk < f0 + ln:
                    mouth[s, 0, t] = (mouth_all[off + kk - f0, 4:92, 4:92] / 255.0 - MEAN) / STD
        c = int(round(k / FPS * SR)) - WIN // 2; wav = np.zeros(WIN, np.float32)
        a, b = max(c, 0), min(c + WIN, len(aud))
        if b > a:
            wav[a - c:b - c] = aud[a:b].astype(np.float32).mean(1) / 32768.0
        return i, torch.from_numpy(mouth), torch.from_numpy(fvalid), torch.from_numpy(wav)


def build_dolphin(mode, dolphin_dir, ckpt=None):
    sys.path.insert(0, dolphin_dir)
    from look2hear.models.dolphin import Dolphin
    if mode == 'pre' and not ckpt:
        return Dolphin.from_pretrained('JusperLee/Dolphin')
    if ckpt:
        import yaml
        cfg_path = os.path.join(dolphin_dir, 'configs', 'dolphin.yml')
        with open(cfg_path) as f:
            yml = yaml.safe_load(f)
        ac = yml['audionet']['audionet_config']
        keep = set(inspect.signature(Dolphin.__init__).parameters) - {'self', 'is_train', 'video_encoder_pretrained_hf'}
        dm = Dolphin(**{k: v for k, v in ac.items() if k in keep})
        sd = torch.load(ckpt, map_location='cpu')
        dm.load_state_dict(sd, strict=False)
        return dm
    from huggingface_hub import hf_hub_download
    cfg = json.load(open(hf_hub_download('JusperLee/Dolphin', 'config.json')))
    keep = set(inspect.signature(Dolphin.__init__).parameters) - {'self', 'is_train', 'video_encoder_pretrained_hf'}
    torch.manual_seed(0)
    return Dolphin(**{k: v for k, v in cfg.items() if k in keep})


@torch.no_grad()
def feats(dm, mouth, fvalid, wav, sep):
    """faces go through DOLPHIN in chunks of CH (AVA 11-27: up to 16 x 8 faces in one batch ran the NPU out of memory);
    every face is independent (eval mode), so chunking does not change any output"""
    bi, ki = fvalid.nonzero(as_tuple=True)
    if len(bi) == 0:
        return None, bi, ki
    enc = dm.audio_encoder(wav)                                          # [B, 256, T]
    proj = dm.feature_projector(enc)                                     # [B, 128, T]
    res = []
    for c in range(0, len(bi), CH):
        b, kk = bi[c:c + CH], ki[c:c + CH]
        v = dm.video_encoder(mouth[b, kk]).permute(0, 2, 1).contiguous()
        v = dm.video_blocks(dm.pre_v1(v))                                # [F, 64, 32]
        fused = dm.modalfuse(proj[b], v)                                 # [F, 128, T]
        out = [F.adaptive_avg_pool1d(fused, 8).flatten(1), F.adaptive_avg_pool1d(v, 8).flatten(1)]
        if sep:
            last, _ = dm.separator(fused)
            est = dm.audio_decoder(dm.out_layer(last, enc[b]))           # [F, S']
            est = est.reshape(est.shape[0], -1)[:, :WIN]; mix = wav[b][:, :est.shape[1]]
            e_est = F.adaptive_avg_pool1d((est ** 2)[:, None], 8)[:, 0]; e_mix = F.adaptive_avg_pool1d((mix ** 2)[:, None], 8)[:, 0]
            out += [F.adaptive_avg_pool1d(last, 8).flatten(1), 10 * torch.log10((e_est + 1e-8) / (e_mix + 1e-8))]
        res.append(torch.cat(out, 1))
    return torch.cat(res), bi, ki


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--split', default='train'); a.add_argument('--mode', default='pre'); a.add_argument('--sep', action='store_true')
    a.add_argument('--shard', type=int, default=0); a.add_argument('--nshards', type=int, default=1)
    a.add_argument('--device', default='npu:1'); a.add_argument('--out', required=True); a.add_argument('--bs', type=int, default=32)
    a.add_argument('--workers', type=int, default=8); a.add_argument('--init', action='store_true'); a.add_argument('--init_splits', default='train,val,test'); a.add_argument('--limit', type=int, default=0)
    a.add_argument('--dolphin_dir', default=os.environ.get('DOLPHIN_DIR', '/scratch/ego_label/dolphin'))
    a.add_argument('--weights', default='', help='12-03: fine-tuned DOLPHIN state dict (avsl.dolphin_ft best_dm.pt) instead of the released weights')
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = 2568 if a.sep else 1536
    if a.init:
        for s in a.init_splits.split(','):              # Ego4D 11-28: test first, train/val later
            n = len(EgoComZhao(split_convs(s), train=False))
            np.lib.format.open_memmap(f'{a.out}/{s}_feats.npy', 'w+', np.float16, (n, K, D)).flush()
            np.lib.format.open_memmap(f'{a.out}/{s}_fvalid.npy', 'w+', np.bool_, (n, K)).flush()
            print('INIT', s, n, D, flush=True)
        return
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    base = EgoComZhao(split_convs(a.split), train=False); N = len(base)
    lo, hi = N * a.shard // a.nshards, N * (a.shard + 1) // a.nshards
    if a.limit: hi = min(hi, lo + a.limit)
    fe = np.load(f'{a.out}/{a.split}_feats.npy', mmap_mode='r+'); fv = np.load(f'{a.out}/{a.split}_fvalid.npy', mmap_mode='r+')
    assert fe.shape == (N, K, D), (fe.shape, N)
    dm = build_dolphin(a.mode, a.dolphin_dir).eval()
    if a.weights: print('WEIGHTS', a.weights, dm.load_state_dict(torch.load(a.weights, map_location='cpu'), strict=True), flush=True)
    dm = dm.to(a.device)
    dl = DataLoader(FaceInputs(base, lo, hi), a.bs, num_workers=a.workers)
    t0 = time.time(); nf = 0
    for bn, (idx, mouth, fvalid, wav) in enumerate(dl):
        f, bi, ki = feats(dm, mouth.to(a.device), fvalid.to(a.device), wav.to(a.device), a.sep)
        idx = idx.numpy(); fv[idx] = fvalid.numpy()
        if f is not None:
            f = f.float().cpu().numpy().astype(np.float16); bi, ki = bi.cpu().numpy(), ki.cpu().numpy()
            blk = np.zeros((len(idx), K, D), np.float16); blk[bi, ki] = f; fe[idx] = blk; nf += len(f)
        if bn % 200 == 0:
            print(f'{a.split} shard {a.shard} {idx[-1] + 1 - lo}/{hi - lo} faces {nf} {time.time() - t0:.0f}s', flush=True)
    fe.flush(); fv.flush()
    open(f'{a.out}/{a.split}_done_{a.shard}.txt', 'w').write(f'{lo} {hi} faces {nf} seconds {time.time() - t0:.0f}\n')
    print('SHARD_DONE', a.split, a.shard, lo, hi, nf, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
