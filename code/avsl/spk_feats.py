"""Frozen speaker-identity (voice) embeddings for every Zhao-format sample, for the identity-memory model (11-29 plan).

Model: WavLM-base-plus-sv (microsoft, transformers WavLMForXVector, x-vector head, 512-d; the server has no
speechbrain, HF cache $HF_HOME offline). Per view, the ear-mix 16 kHz waveform (mean of the two channels of
audio16k.npy) is embedded on a grid: one 2.0 s window every 0.2 s (= the 5-frame training grid), zero-padded at the
ends -> <view dir>/spk_grid.npy [n_grid, 512] float16. A sample at frame k gets the grid embedding whose centre is
nearest to the frame's time, so feature row i belongs to EgoComZhao(split)[i] (same order as dolphin_feats / whisper_feats).
Raw embeddings are stored (the model normalises them; cosine similarity is what the x-vector head was trained for).
记什么: <out>/<split>_spk.npy [N, 512] float16;  <view dir>/spk_grid.npy
怎么用: python -m avsl.spk_feats --init --out $R/sfeat          (once per dataset: creates the arrays)
        python -m avsl.spk_feats --split train --shard 0 --nshards 4 --device npu:0 --out $R/sfeat
"""
import argparse, os, time
import numpy as np, torch
from .zhao_data import EgoComZhao, FPS
from .dolphin_feats import split_convs

SR, WIN_S, HOP_S, D, MODEL = 16000, 2.0, 0.2, 512, 'microsoft/wavlm-base-plus-sv'


def load_model(dev):
    import transformers.utils.import_utils as iu
    iu._peft_available = False                  # the server's peft is newer than transformers 4.46 and fails to import
    from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL); m = WavLMForXVector.from_pretrained(MODEL).eval().to(dev)
    return m, fe


@torch.no_grad()
def view_grid(model, fe, wav, dev, bs=64):
    """wav [L] float32 in [-1, 1] -> [ceil(L / SR / HOP_S), D] float16; row j = window centred at j * HOP_S."""
    n = int(np.ceil(len(wav) / SR / HOP_S)); W = int(WIN_S * SR); out = np.zeros((n, D), np.float16)
    for b0 in range(0, n, bs):
        js = range(b0, min(b0 + bs, n)); x = np.zeros((len(js), W), np.float32)
        for i, j in enumerate(js):
            s = int(round(j * HOP_S * SR)) - W // 2; a0, a1 = max(s, 0), min(s + W, len(wav))
            if a1 > a0: x[i, a0 - s:a1 - s] = wav[a0:a1]
        inp = fe(list(x), sampling_rate=SR, return_tensors='pt', padding=False)
        e = model(inp['input_values'].to(dev)).embeddings
        out[b0:b0 + len(js)] = e.float().cpu().numpy().astype(np.float16)
    return out


def sample_row(grid, k):
    j = int(round((k + 0.5) / FPS / HOP_S)); return grid[min(max(j, 0), len(grid) - 1)]


def main():
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--split', default='train')
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--device', default='npu:0'); g.add_argument('--init', action='store_true'); g.add_argument('--init_splits', default='train,val,test'); g.add_argument('--limit', type=int, default=0)
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.init:
        for s in a.init_splits.split(','):
            n = len(EgoComZhao(split_convs(s), train=False))
            np.lib.format.open_memmap(f'{a.out}/{s}_spk.npy', 'w+', np.float16, (n, D)).flush(); print(s, n, flush=True)
        return
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    base = EgoComZhao(split_convs(a.split), train=False)
    arr = np.lib.format.open_memmap(f'{a.out}/{a.split}_spk.npy', 'r+')
    assert arr.shape[0] == len(base), (arr.shape, len(base))
    rows = {}
    for i, (vi, k) in enumerate(base.index): rows.setdefault(vi, []).append((i, k))
    model, fe = load_model(a.device); t0 = time.time(); done = 0
    mine = [vi for vi in sorted(rows) if vi % a.nshards == a.shard][:a.limit or None]
    for vi in mine:
        V = base.views[vi]; d = V.dir; gp = os.path.join(d, 'spk_grid.npy')
        if os.path.exists(gp): grid = np.load(gp)
        else:
            wav = np.load(os.path.join(d, 'audio16k.npy'), mmap_mode='r').astype(np.float32).mean(1) / 32768.0
            grid = view_grid(model, fe, wav, a.device); np.save(gp + '.tmp.npy', grid); os.replace(gp + '.tmp.npy', gp)
        idx = np.array([i for i, _ in rows[vi]]); arr[idx] = np.stack([sample_row(grid, k) for _, k in rows[vi]])
        done += 1; print(f'{a.split} shard {a.shard} view {done}/{len(mine)} samples {len(idx)} grid {len(grid)} '
                         f'{time.time() - t0:.0f}s', flush=True)
    arr.flush()
    if not a.limit:
        open(f'{a.out}/{a.split}_done_{a.shard}.txt', 'w').write(f'views {len(mine)} seconds {time.time() - t0:.0f}\n')
    print('SHARD_DONE', a.split, a.shard, len(mine), round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
