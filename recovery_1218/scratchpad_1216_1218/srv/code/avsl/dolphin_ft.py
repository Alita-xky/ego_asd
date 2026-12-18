"""Fine-tune DOLPHIN's lip stack on our speaking labels (12-03, user: 唇读模型的微调 做一下).
Trainable: video_encoder (DP-LipCoder), pre_v1, video_blocks, modalfuse, plus a small speaking head on the same 1536-d
per-face feature avsl.dolphin_feats exports (fused 128 x 8 + lips 64 x 8). Audio encoder / projector / separator stay
frozen and the whole model stays in eval mode (BN statistics, dropout fixed; only gradients are switched on), so the
released weights are nudged, not retrained. Train windows = every --stride-th sample of each train split (0.2 s grid;
at 5 the windows are 1 s apart, neighbouring 32-frame clips overlap by 80 % otherwise), labelled faces only
(reflections and speaking -1 skipped). Selection: mean face AP over the EgoCom and Ego4D val subsets (every
--val_stride-th sample), every --val_every steps and at the end.
记什么: <out>/log.jsonl, best_dm.pt (full DOLPHIN state dict -> dolphin_feats --weights), best.json, smoke.json
怎么用: ASCEND_RT_VISIBLE_DEVICES=5 python -m avsl.dolphin_ft --out $R/dft/smoke --device npu:0 --smoke 30
        ASCEND_RT_VISIBLE_DEVICES=5 python -m avsl.dolphin_ft --out $R/dft/F1 --device npu:0 > $R/dft/F1/train.log
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from . import joint_zhao as J, train_zhao as T
from .ident_gt import base_of
from .dolphin_feats import build_dolphin, SR, WIN, MEAN, STD
from .zhao_data import VT, FPS

R = J.R; KMAX = 8
CH = int(os.environ.get('DOLPHIN_CHUNK', 32))


class FTSet(Dataset):
    """every stride-th sample of one source split: mouth clips [KMAX, 1, VT, 88, 88], label per slot (-1 = none), ear-mix wav"""
    def __init__(self, src, split, stride, offset=0):
        self.src = src; self.base = base_of(src, split); self.K = J.SRC[src]['K']
        self.idx = list(range(offset, len(self.base), stride)); self.paths = [V.dir for V in self.base.views]; self._mm = {}

    def __len__(self):
        return len(self.idx)

    def arr(self, vi, name):
        key = (vi, name)
        if key not in self._mm: self._mm[key] = np.load(os.path.join(self.paths[vi], name), mmap_mode='r')
        return self._mm[key]

    def __getitem__(self, j):
        i = self.idx[j]; vi, k = self.base.index[i]; V = self.base.views[vi]; m = V.m
        mouth_all, aud = self.arr(vi, 'mouth.npy'), self.arr(vi, 'audio16k.npy')
        tis = sorted(V.at.get(k, []), key=lambda ti: (m['note'][ti] == 2, ti))[:self.K]
        mouth = np.zeros((KMAX, 1, VT, 88, 88), np.float32); y = np.full(KMAX, -1, np.int64)
        for s, ti in enumerate(tis):
            f0, ln, off = int(m['f0'][ti]), int(m['len'][ti]), int(m['off'][ti])
            if m['note'][ti] == 2 or not (f0 <= k < f0 + ln): continue
            lab = int(m['speaking'][off + k - f0])
            if lab < 0: continue
            y[s] = lab
            for t in range(VT):
                kk = k - VT // 2 + t
                if f0 <= kk < f0 + ln: mouth[s, 0, t] = (mouth_all[off + kk - f0, 4:92, 4:92] / 255.0 - MEAN) / STD
        c = int(round(k / FPS * SR)) - WIN // 2; wav = np.zeros(WIN, np.float32); a, b = max(c, 0), min(c + WIN, len(aud))
        if b > a: wav[a - c:b - c] = aud[a:b].astype(np.float32).mean(1) / 32768.0
        return torch.from_numpy(mouth), torch.from_numpy(y), torch.from_numpy(wav)


class FT(nn.Module):
    def __init__(self, dm):
        super().__init__(); self.dm = dm
        self.head = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, mouth, wav, bi):
        """mouth [F, 1, VT, 88, 88], wav [B, WIN], bi [F] window of each face -> logit [F], feature [F, 1536]"""
        dm = self.dm
        with torch.no_grad(): proj = dm.feature_projector(dm.audio_encoder(wav))
        v = dm.video_encoder(mouth).permute(0, 2, 1).contiguous(); v = dm.video_blocks(dm.pre_v1(v))
        fused = dm.modalfuse(proj[bi], v)
        feat = torch.cat([F.adaptive_avg_pool1d(fused, 8).flatten(1), F.adaptive_avg_pool1d(v, 8).flatten(1)], 1)
        return self.head(feat)[:, 0], feat


def set_trainable(dm):
    for p in dm.parameters(): p.requires_grad = False
    for mod in (dm.video_encoder, dm.pre_v1, dm.video_blocks, dm.modalfuse):
        for p in mod.parameters(): p.requires_grad = True


def select(mouth, y):
    bi, ki = (y >= 0).nonzero(as_tuple=True)
    return bi, mouth[bi, ki], y[bi, ki].float()


@torch.no_grad()
def evaluate(model, loaders, dev):
    out = {}
    for src, dl in loaders.items():
        sc, ys = [], []
        for mouth, y, wav in dl:
            bi, ms, yy = select(mouth, y)
            if len(bi) == 0: continue
            wav = wav.to(dev)
            for c in range(0, len(bi), CH):
                lg, _ = model(ms[c:c + CH].to(dev), wav, bi[c:c + CH].to(dev)); sc.append(lg.float().cpu().numpy())
            ys.append(yy.numpy())
        sc, ys = np.concatenate(sc), np.concatenate(ys); out[src] = dict(face_AP=round(T.ap(sc, ys), 4), faces=len(ys), pos=int(ys.sum()))
    out['mean_AP'] = round(float(np.mean([v['face_AP'] for k, v in out.items() if k != 'mean_AP'])), 4)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--val_srcs', default='egocom,ego4d')
    a.add_argument('--stride', type=int, default=5); a.add_argument('--val_stride', type=int, default=20)
    a.add_argument('--bs', type=int, default=8); a.add_argument('--workers', type=int, default=8); a.add_argument('--epochs', type=int, default=1)
    a.add_argument('--lr_enc', type=float, default=1e-5); a.add_argument('--lr_mid', type=float, default=5e-5); a.add_argument('--lr_head', type=float, default=5e-4)
    a.add_argument('--wd', type=float, default=1e-4); a.add_argument('--val_every', type=int, default=1500); a.add_argument('--max_steps', type=int, default=0)
    a.add_argument('--seed', type=int, default=1234); a.add_argument('--device', default='npu:0'); a.add_argument('--out', required=True)
    a.add_argument('--smoke', type=int, default=0, help='run this many steps, report s/step, faces/step, memory, estimated hours')
    a.add_argument('--dolphin_dir', default=os.environ.get('DOLPHIN_DIR', f'{R}/third_party/dolphin'))
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = a.device
    if dev.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    srcs = a.srcs.split(','); tr = ConcatDataset([FTSet(s, 'train', a.stride, offset=a.seed % a.stride) for s in srcs])
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = {s: DataLoader(FTSet(s, 'val', a.val_stride), a.bs, num_workers=max(a.workers // 2, 1)) for s in a.val_srcs.split(',') if s}
    dm = build_dolphin('pre', a.dolphin_dir).eval(); set_trainable(dm); model = FT(dm).to(dev); model.dm.eval()
    groups = [dict(params=list(dm.video_encoder.parameters()), lr=a.lr_enc),
              dict(params=[p for mod in (dm.pre_v1, dm.video_blocks, dm.modalfuse) for p in mod.parameters()], lr=a.lr_mid),
              dict(params=list(model.head.parameters()), lr=a.lr_head)]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    ntr = sum(p.numel() for g in groups for p in g['params']); ntot = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(train_windows=len(tr), steps_per_epoch=len(dl), val_windows={s: len(d.dataset) for s, d in va.items()},
                          params_M=round(ntot / 1e6, 2), trainable_M=round(ntr / 1e6, 2), args=vars(a))), flush=True)
    log = open(f'{a.out}/log.jsonl', 'a'); best = -1; step = 0; t0 = time.time(); ts = []; nfaces = []; run_loss = []

    def do_val(tag):
        nonlocal best
        model.eval(); res = evaluate(model, va, dev); res.update(step=step, tag=tag, sec=round(time.time() - t0)); print('VAL', json.dumps(res), flush=True)
        log.write(json.dumps(res) + '\n'); log.flush()
        if res['mean_AP'] > best:
            best = res['mean_AP']; torch.save({k: v.detach().cpu() for k, v in dm.state_dict().items()}, f'{a.out}/best_dm.pt')
            torch.save(model.head.state_dict(), f'{a.out}/best_head.pt'); json.dump(res, open(f'{a.out}/best.json', 'w'), indent=1)
        model.dm.eval()   # stays in eval mode throughout (frozen BN / dropout)

    for ep in range(a.epochs):
        for mouth, y, wav in dl:
            t1 = time.time(); bi, ms, yy = select(mouth, y)
            if len(bi) == 0: continue
            wav = wav.to(dev); yy = yy.to(dev); opt.zero_grad(); tot = 0.0
            for c in range(0, len(bi), CH):
                lg, _ = model(ms[c:c + CH].to(dev), wav, bi[c:c + CH].to(dev))
                loss = F.binary_cross_entropy_with_logits(lg.float(), yy[c:c + CH]) * (len(lg) / len(bi)); loss.backward(); tot += float(loss)
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0); opt.step(); step += 1
            ts.append(time.time() - t1); nfaces.append(len(bi)); run_loss.append(tot)
            if step % 100 == 0 or a.smoke:
                print(f'ep {ep} step {step}/{len(dl)} loss {np.mean(run_loss[-100:]):.4f} faces/step {np.mean(nfaces[-100:]):.1f} '
                      f's/step {np.median(ts[-100:]):.3f} {time.time() - t0:.0f}s', flush=True)
            if a.smoke and step >= a.smoke:
                mem = torch.npu.max_memory_allocated() / 2 ** 30 if dev.startswith('npu') else 0
                rep = dict(sec_per_step=round(float(np.median(ts[3:])), 3), faces_per_step=round(float(np.mean(nfaces)), 1), steps_per_epoch=len(dl),
                           est_h_per_epoch=round(len(dl) * float(np.median(ts[3:])) / 3600, 2), peak_mem_GB=round(mem, 1), train_windows=len(tr), loss=run_loss)
                json.dump(rep, open(f'{a.out}/smoke.json', 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True); return
            if a.val_every and step % a.val_every == 0: do_val(f'ep{ep}_step{step}')
            if a.max_steps and step >= a.max_steps: break
        if a.max_steps and step >= a.max_steps: break
    do_val('end'); print('FT_DONE best mean_AP', best, flush=True)


if __name__ == '__main__':
    main()
