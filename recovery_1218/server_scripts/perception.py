"""Perception block (12-01, the clean version): one network per 0.2 s window with egocentric candidates.

Inputs (frozen front-ends, cached): the GCC-PHAT ear-time-difference map (Zhao's audio ViT), Whisper speech features
(one token), DOLPHIN mouth features of every visible face (+ its box) -> one attention over [audio, speech, faces].
Outputs: face [B, K] logit "this face speaks"; cand [B, 2] logits "the wearer speaks" / "someone off-screen speaks";
dir: --dir_mode bins = [B, 8] direction bins over +-0.4 ms of interaural time difference; --dir_mode reg (12-01) = [B, 1]
ITD / ITD_MAX, the full +-90 deg range of the Woodworth head model, reported in degrees too (binaural sources only, labels
from dircheck; EasyCom's come from motion capture). No heatmap head, no 4-way state.
Loss = BCE(face over labelled visible faces) + lam_cand * BCE(cand) + lam_dir * (CE | Huber)(dir over labelled windows).
Selection: mean over the val sources of (face BCE + cand BCE). Test per source: face_AP, wearer_AP, off_AP, the
direction block of train_zhao (bin / +-1 / MAE / left-right, with the GCC-peak reference), --test_degraded 1: binaural
sources read with the ear mics removed -> test_<src>_nodir.json. --chdrop p: a random share p of the binaural samples
of each batch is seen a second time with the direction input removed (supervised too).
12-17 clean version: --dir_mode none (no direction head), --lage 0 (no per-face lag evidence), --spk_head 1 (+ "anyone speaks" logit,
exported as sp [N]); export also writes gref [N] = raw GCC-PHAT peak ITD (ms) of the ear pair for the memory block.
--mode export: per-window outputs and fused tokens for the context stage (avsl.temporal), s1_export's layout with
st [N, 2] = cand logits (temporal.state_probs reads both layouts), plus <out>/test_<src>/per_sample_test.npz in
avsl.analyze's layout for avsl.ego4d_eval / hard_eval.
记什么: <out>/ckpt/best_ep*.pt + last.pt, log.jsonl, test_<src>.json, test_<src>_nodir.json, test.json (ckpt)
        export: <out>/<src>_<split>_{f,a,s,fl,st,dr,fvalid,flabel,box,state,wearer,off}.npy, <src>_<split>_done.txt, test_<src>/per_sample_test.npz
怎么用: python -m avsl.perception --out $R/percep/P1 --srcs egocom,easycom9,ego4d --test_degraded 1 --device npu:0
        python -m avsl.perception --mode export --ck $R/percep/P1/ckpt/best_epXX.pt --srcs egocom,easycom9,ego4d --out $R/s1x/P1_s1 --device npu:0
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from . import joint_zhao as J, train_zhao as T
from .zhao_data import NPAIR, DIRK, DIRMAX, ITD_MAX, LAGS, NB, itd2deg
from .zhao_model import AudioVisualTransformerAttention, _encode
from .zhao_ref import MultiHeadAttention

R = J.R; SRC = J.SRC
K, D = 8, 192


class Perception(nn.Module):
    def __init__(self, fdim=1536, d_model=D, nhead=4, in_ch=1, ndir=DIRK, speech=2560, nbin=8, ncfg=0, lage=1, nspk=0):
        super().__init__()                                                    # 12-17 clean version: ndir 0 = no direction head, lage 0 = no per-face lag evidence, nspk 1 = "anyone speaks" head
        z = AudioVisualTransformerAttention(d_model, nhead, in_ch)          # Zhao's audio branch, as in avsl.zhao_dolphin
        self.position_enc, self.audio_split, self.audio_model = z.position_enc, z.audio_split, z.audio_model
        self.audio_cls_token, self.dropout = z.audio_cls_token, z.dropout
        self.face = nn.Sequential(nn.LayerNorm(fdim), nn.Linear(fdim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.boxe = nn.Linear(4, d_model)
        self.attention = MultiHeadAttention(n_head=nhead, d_model=d_model, d_k=d_model, d_v=d_model)
        self.speech_on = speech
        if speech:
            self.sp_bin = nn.Sequential(nn.LayerNorm(speech), nn.Linear(speech, 64), nn.GELU())
            self.sp_tok = nn.Sequential(nn.Linear(64 * nbin, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.face_head = nn.Sequential(nn.Linear(d_model * (3 if speech else 2), d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.cand_head = nn.Linear(d_model * 2, 2)                            # wearer speaks / someone off-screen speaks
        self.dir_head = nn.Linear(d_model * 2, ndir) if ndir else None
        self.spk_head = nn.Linear(d_model * 2, 1) if nspk else None           # 12-17: anyone speaks in this window (faces, wearer or off-screen)
        self.lage = nn.Linear(4, d_model) if lage else None; self.use_lage = bool(lage)   # 12-04 per-face direction evidence (GCC energy at the face's lag)
        self.cfg_emb = nn.Embedding(ncfg, d_model) if ncfg else None
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)
        if ncfg: nn.init.normal_(self.cfg_emb.weight, std=0.02)
        self.keep_tokens = False

    def forward(self, gcc, faces, fvalid, box, speech=None, cfg=None, flag=None):
        a = self.audio_split(gcc)
        a = a.reshape(a.shape[0], a.shape[1], a.shape[2] * a.shape[3]).permute(0, 2, 1)
        cls = self.audio_cls_token.expand(gcc.shape[0], -1, -1)
        if self.cfg_emb is not None: cls = cls + self.cfg_emb(cfg)[:, None]
        a = torch.cat((cls, a), dim=1)
        a = self.audio_model.layernorm(_encode(self.audio_model, self.dropout(self.position_enc(a))))
        ft = self.face(faces.float()) + self.boxe(box)                        # [B, K, d]
        if flag is not None and self.use_lage:                                # 12-04: GCC-PHAT energy around the lag this face's position implies
            prof = gcc[:, 0].float().mean(1); prof = prof / (prof.abs().amax(-1, keepdim=True) + 1e-6)          # [B, LAGS]
            ok = (flag >= 0).float()[..., None]; idx = flag.round().long().clamp(0, prof.shape[1] - 1)
            g = torch.stack([prof.gather(1, (idx + o).clamp(0, prof.shape[1] - 1)) for o in (-1, 0, 1)], -1)  # [B, K, 3]
            ft = ft + self.lage(torch.cat([g * ok, ok], -1).to(ft.dtype))
        ns = 1 if self.speech_on else 0
        pre = [a[:, :1]] + ([self.sp_tok(self.sp_bin(speech.float()).flatten(1))[:, None]] if ns else [])
        seq = torch.cat(pre + [ft], 1)
        valid = torch.cat((torch.ones_like(fvalid[:, :1 + ns]), fvalid), 1).float()
        out = self.attention(seq, seq, seq, valid[:, None, :].expand(-1, seq.shape[1], -1))
        fo = out[:, 1 + ns:]
        if self.keep_tokens: self.last = {'a': out[:, 0], 's': out[:, 1] if ns else None, 'f': fo}
        fv = fvalid.float()[..., None]
        pooled = (fo * fv).sum(1) / fv.sum(1).clamp(min=1)
        o = torch.cat((out[:, 0], pooled), -1)                                # [B, 2d]: audio + mean face
        ctx = [out[:, :1].expand(-1, fo.shape[1], -1)] + ([out[:, 1:2].expand(-1, fo.shape[1], -1)] if ns else [])
        return {'face': self.face_head(torch.cat([fo] + ctx, -1))[..., 0], 'cand': self.cand_head(o),
                'dir': self.dir_head(o) if self.dir_head is not None else None,
                'spk': self.spk_head(o)[:, 0] if self.spk_head is not None else None}


def speech_label(b):
    """12-17: 1 if anyone speaks in the window (a labelled visible face, the wearer or someone off-screen)"""
    return ((b['wearer'] == 1) | (b['off'] == 1) | (b['fvalid'] & (b['flabel'] == 1)).any(1)).float()


def run(model, b):
    return model(b['gcc'], b['faces'], b['fvalid'], b['box'], b.get('speech'), b.get('cfg'), b.get('flag'))


def losses(out, b, a):
    yc = torch.stack([b['wearer'], b['off']], 1).float(); w = b.get('w')
    if getattr(a, 'src_w', ''): assert w is not None, '--src_w given but the batch carries no per-sample weight'
    if w is None or bool((w == 1).all()):
        lf = T.face_bce(out['face'], b)
        lc = F.binary_cross_entropy_with_logits(out['cand'].float(), yc)
    else:                                                               # 12-02 --src_w: per-sample weight on the face and candidate terms
        w = w.float(); k = b['fvalid'] & (b['flabel'] >= 0)
        if bool(k.any()):
            wf = w[:, None].expand_as(out['face'])[k]
            lf = (F.binary_cross_entropy_with_logits(out['face'][k].float(), b['flabel'][k].float(), reduction='none') * wf).sum() / wf.sum()
        else: lf = out['face'].sum() * 0
        lc = (F.binary_cross_entropy_with_logits(out['cand'].float(), yc, reduction='none').mean(1) * w).sum() / w.sum()
    ls = out['face'].sum() * 0
    if out.get('spk') is not None:                                          # 12-17 "anyone speaks" head
        ys = speech_label(b)
        if w is None or bool((w == 1).all()): ls = F.binary_cross_entropy_with_logits(out['spk'].float(), ys)
        else: ls = (F.binary_cross_entropy_with_logits(out['spk'].float(), ys, reduction='none') * w).sum() / w.sum()
    m = (b['dir'] >= 0).float()
    if out['dir'] is None:                                                   # 12-17 --dir_mode none: no direction head
        ld = out['face'].sum() * 0
    elif out['dir'].shape[1] == NB and 'dgrid' in b:                     # --dir_mode grid (12-04): multi-label ITD bins, complete windows only
        dm = b['dmask'].float()
        ld = (F.binary_cross_entropy_with_logits(out['dir'].float(), b['dgrid'].float(), reduction='none').mean(1) * dm).sum() / dm.sum().clamp(min=1)
    elif out['dir'].shape[1] == 1:                                      # --dir_mode reg: ITD / ITD_MAX, Huber on labelled windows
        y = (b['itd'].float().nan_to_num(0.0) / ITD_MAX).clamp(-1, 1)
        ld = (F.smooth_l1_loss(out['dir'][:, 0].float(), y, reduction='none', beta=0.1) * m).sum() / m.sum().clamp(min=1)
    else: ld = (F.cross_entropy(out['dir'].float(), b['dir'].clamp(min=0), reduction='none') * m).sum() / m.sum().clamp(min=1)
    return lf + a.lam_cand * lc + a.lam_dir * ld + getattr(a, 'lam_spk', 1.0) * ls, {'face': float(lf), 'cand': float(lc), 'dir': float(ld), 'spk': float(ls)}


def step(model, b, a):
    out = run(model, b); loss, parts = losses(out, b, a)
    if a.chdrop > 0:
        sel = (b['cfg'] == 2) & (torch.rand(len(b['cfg']), device=b['cfg'].device) < a.chdrop)
        if bool(sel.any()):
            bd = {k: v[sel] for k, v in b.items()}
            bd['gcc'] = torch.zeros_like(bd['gcc']); bd['cfg'] = torch.zeros_like(bd['cfg']); bd['dir'] = torch.full_like(bd['dir'], -1)
            ld, _ = losses(run(model, bd), bd, a); loss = loss + ld; parts['drop'] = float(ld)
    return loss, parts


@torch.no_grad()
def evaluate(model, dl, dev, a, full=True):
    model.eval(); n = 0; lf_tot = lc_tot = 0.0; fs, fy, cs, cy, ss, sy = [], [], [], [], [], []
    Dd = {'pred': [], 'lab': [], 'vis': [], 'itd': [], 'ref': [], 'pitd': []}
    for b in dl:
        b = T.to(b, dev); out = run(model, b); m = len(b['cfg']); n += m
        lf_tot += float(T.face_bce(out['face'], b)) * m
        yc = torch.stack([b['wearer'], b['off']], 1).float()
        lc_tot += float(F.binary_cross_entropy_with_logits(out['cand'].float(), yc)) * m
        k = (b['fvalid'] & (b['flabel'] >= 0))
        fs += torch.sigmoid(out['face'].float())[k].cpu().tolist(); fy += b['flabel'][k].cpu().tolist()
        cs.append(torch.sigmoid(out['cand'].float()).cpu().numpy()); cy.append(yc.cpu().numpy())
        if out.get('spk') is not None: ss += torch.sigmoid(out['spk'].float()).cpu().tolist(); sy += speech_label(b).cpu().tolist()
        if full and out['dir'] is not None:
            md = (b['dir'] >= 0).cpu().numpy()
            if md.any():
                if out['dir'].shape[1] == NB:                          # grid: centre of the strongest bin
                    pb = out['dir'].float().argmax(1).cpu().numpy(); pitd = (pb + 0.5) / NB * 2 * ITD_MAX - ITD_MAX
                    Dd['pred'] += np.clip((pitd + DIRMAX) / (2 * DIRMAX) * DIRK, 0, DIRK - 1).astype(int)[md].tolist()
                elif out['dir'].shape[1] == 1:                         # regression: predicted ITD (ms) and its bin
                    pitd = out['dir'][:, 0].float().cpu().numpy() * ITD_MAX
                    Dd['pred'] += np.clip((pitd + DIRMAX) / (2 * DIRMAX) * DIRK, 0, DIRK - 1).astype(int)[md].tolist()
                else:
                    pb = out['dir'].float().argmax(1).cpu().numpy(); pitd = (pb + 0.5) / DIRK * 2 * DIRMAX - DIRMAX; Dd['pred'] += pb[md].tolist()
                Dd['pitd'] += pitd[md].tolist(); Dd['lab'] += b['dir'].cpu().numpy()[md].tolist()
                Dd['vis'] += b['dvis'].cpu().numpy()[md].tolist(); Dd['itd'] += b['itd'].cpu().numpy()[md].tolist()
                Dd['ref'] += T.gcc_itd(b['gcc']).cpu().numpy()[md].tolist()
    model.train(); cs, cy = np.concatenate(cs), np.concatenate(cy)
    res = {'face_loss': lf_tot / max(n, 1), 'cand_loss': lc_tot / max(n, 1), 'samples': n, 'faces': len(fy)}
    res['sel_loss'] = res['loss'] = res['face_loss'] + res['cand_loss']
    res['face_AP'] = T.ap(fs, fy); res['wearer_AP'] = T.ap(cs[:, 0], cy[:, 0]); res['off_AP'] = T.ap(cs[:, 1], cy[:, 1])
    if ss: res['speech_AP'] = T.ap(ss, sy); res['speech_rate'] = round(float(np.mean(sy)), 4)
    if full and Dd['lab']:
        P, Lb, V, Ti, Rf, Pi = (np.array(Dd[k2]) for k2 in ['pred', 'lab', 'vis', 'itd', 'ref', 'pitd'])
        side = np.abs(Ti) >= 0.05; dres = {}; dT, dP, dR = itd2deg(Ti), itd2deg(Pi), itd2deg(Rf)
        for name, sel in [('all', V >= 0), ('outside', V == 0), ('visible', V == 1)]:
            s2 = sel & side
            dres[name] = {'n': int(sel.sum()), 'bin_acc': T.rate(int((P[sel] == Lb[sel]).sum()), int(sel.sum())),
                          'bin_pm1': T.rate(int((np.abs(P[sel] - Lb[sel]) <= 1).sum()), int(sel.sum())),
                          'mae_ms': round(float(np.abs(Pi[sel] - Ti[sel]).mean()), 4) if sel.any() else None,
                          'lr_acc': T.rate(int((np.sign(Pi[s2]) == np.sign(Ti[s2])).sum()), int(s2.sum())),
                          'mae_deg': round(float(np.abs(dP[sel] - dT[sel]).mean()), 2) if sel.any() else None,
                          'within10_deg': T.rate(int((np.abs(dP[sel] - dT[sel]) <= 10).sum()), int(sel.sum())),
                          'ref_gcc_mae_ms': round(float(np.abs(Rf[sel] - Ti[sel]).mean()), 4) if sel.any() else None,
                          'ref_gcc_lr_acc': T.rate(int((np.sign(Rf[s2]) == np.sign(Ti[s2])).sum()), int(s2.sum())),
                          'ref_gcc_mae_deg': round(float(np.abs(dR[sel] - dT[sel]).mean()), 2) if sel.any() else None}
        res['direction'] = dres
    return res


def make(a, ck=None):
    sd = torch.load(ck, map_location='cpu') if ck else None
    if sd and (sd.get('args') or {}).get('lags', 48) != LAGS:
        raise RuntimeError(f"checkpoint was trained with {(sd.get('args') or {}).get('lags', 48)} GCC lags, this process has AVSL_LAGS={LAGS}")
    ar = (sd.get('args') or {}) if sd else vars(a)
    cfg, dm = ar.get('cfg'), ar.get('dir_mode', 'bins'); lage, nspk = int(ar.get('lage', 1)), int(ar.get('spk_head', 0))   # 12-17: clean-version switches travel with the checkpoint
    model = Perception(1536, in_ch=NPAIR, ndir=0 if dm == 'none' else 1 if dm == 'reg' else NB if dm == 'grid' else DIRK, speech=2560 if a.speech else 0,
                       ncfg=4 if cfg else 0, lage=lage, nspk=nspk).to(a.device)
    if sd:
        if lage and not any(k.startswith('lage.') for k in sd['model']):   # checkpoint from before 12-04: no per-face lag layer -> run exactly as trained
            model.use_lage = False; miss = model.load_state_dict(sd['model'], strict=False)
            assert all(k.startswith('lage.') for k in miss.missing_keys) and not miss.unexpected_keys, miss
        else: model.load_state_dict(sd['model'])
    return model


def train(a):
    srcs = a.srcs.split(','); dev = a.device; os.makedirs(a.out + '/ckpt', exist_ok=True); a.lags = LAGS      # saved with the ckpt args
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    model = make(a); g = torch.Generator(); g.manual_seed(a.seed)
    W = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in a.src_w.split(',') if kv}                 # 12-02 --src_w ego4d:2
    tr_sets = {s: J.build(s, 'train', True, a.speech, src_w=W.get(s, 1.0)) for s in srcs}
    va = {s: DataLoader(J.build(s, 'val', False, a.speech), a.bs, num_workers=a.workers // 2) for s in srcs if not SRC[s].get('noval')}
    assert va, 'no source with a held-out split: nothing to select on'
    tr = DataLoader(ConcatDataset([tr_sets[s] for s in srcs]), a.bs, shuffle=True, num_workers=a.workers, generator=g, persistent_workers=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    st = {'epoch': 0, 'best': [], 'best_loss': float('inf'), 'wait': 0}
    if a.resume and os.path.exists(a.out + '/ckpt/last.pt'):
        ck = torch.load(a.out + '/ckpt/last.pt', map_location='cpu'); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); st = ck['state']
    print(json.dumps({'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'train': {s: len(d) for s, d in tr_sets.items()},
                      'val': {s: len(d.dataset) for s, d in va.items()}, 'start_epoch': st['epoch'], 'args': vars(a)}), flush=True)
    if a.smoke:
        it = iter(tr); ts = []
        for s in range(a.smoke):
            t0 = time.time(); b = T.to(next(it), dev); loss, parts = step(model, b, a)
            opt.zero_grad(); loss.backward(); opt.step(); float(loss); ts.append(time.time() - t0)
            print(f'step {s} loss {float(loss):.4f} {parts} {ts[-1]:.2f}s w {sorted(set(b["w"].tolist())) if "w" in b else None}', flush=True)
        rep = {'sec_per_step': round(float(np.median(ts[3:])), 3), 'steps_per_epoch': len(tr), 'est_min_per_epoch': round(len(tr) * float(np.median(ts[3:])) / 60, 1),
               'val_smoke': {s: evaluate(model, [b for _, b in zip(range(20), d)], dev, a, full=True) for s, d in va.items()}}
        json.dump(rep, open(a.out + '/smoke.json', 'w'), indent=1); print('SMOKE', json.dumps(rep), flush=True); return
    for ep in range(st['epoch'], a.epochs):
        t0 = time.time(); tot, n, pt = 0.0, 0, {}
        for s, b in enumerate(tr):
            b = T.to(b, dev); loss, parts = step(model, b, a); m = len(b['cfg'])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * m; n += m
            for k2, v in parts.items(): pt[k2] = pt.get(k2, 0.0) + v * m
            if s % 2000 == 0: print(f'ep {ep} step {s}/{len(tr)} loss {tot / n:.4f} {time.time() - t0:.0f}s', flush=True)
        per = {s: evaluate(model, d, dev, a, full=False) for s, d in va.items()}
        sel = float(np.mean([r['sel_loss'] for r in per.values()]))
        res = {'loss': sel, 'epoch': ep, 'train_loss': tot / n, 'train_parts': {k2: v / n for k2, v in pt.items()},
               'minutes': round((time.time() - t0) / 60, 1), 'val': per}
        improved = sel < st['best_loss'] - a.min_delta
        if sel < st['best_loss']: st['best_loss'] = sel
        st['wait'] = 0 if improved else st['wait'] + 1
        sd = {k2: v.detach().cpu() for k2, v in model.state_dict().items()}
        st['best'].append((sel, ep)); st['best'] = sorted(st['best'])[:3]
        if (sel, ep) in st['best']: torch.save({'model': sd, 'epoch': ep, 'val': res, 'args': vars(a)}, f"{a.out}/ckpt/best_ep{ep:02d}.pt")
        for f in os.listdir(a.out + '/ckpt'):
            if f.startswith('best_ep') and int(f[7:9]) not in [e for _, e in st['best']]: os.remove(f'{a.out}/ckpt/{f}')
        st['epoch'] = ep + 1; res['wait'] = st['wait']
        torch.save({'model': sd, 'opt': opt.state_dict(), 'state': st, 'args': vars(a)}, a.out + '/ckpt/last.pt')
        print('EPOCH', json.dumps(res), flush=True); open(a.out + '/log.jsonl', 'a').write(json.dumps(res) + '\n')
        if st['wait'] >= a.patience: print('EARLY_STOP', ep, flush=True); break
    ck = f"{a.out}/ckpt/best_ep{sorted(st['best'])[0][1]:02d}.pt"; model.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    for s in (a.test_srcs.split(',') if a.test_srcs else srcs):
        r = evaluate(model, DataLoader(J.build(s, 'test', False, a.speech), a.bs, num_workers=a.workers), dev, a); r['ckpt'] = ck; r['trained_on'] = s in srcs
        json.dump(r, open(f'{a.out}/test_{s}.json', 'w'), indent=1); print('TEST', s, json.dumps({k2: r[k2] for k2 in ('face_AP', 'wearer_AP', 'off_AP')}), flush=True)
        if a.test_degraded and SRC[s]['cfg'] == 2:
            r = evaluate(model, DataLoader(J.build(s, 'test', False, a.speech, degraded=True), a.bs, num_workers=a.workers), dev, a); r['ckpt'] = ck
            json.dump(r, open(f'{a.out}/test_{s}_nodir.json', 'w'), indent=1); print('TEST', s, 'nodir', json.dumps({k2: r[k2] for k2 in ('face_AP', 'wearer_AP', 'off_AP')}), flush=True)
    json.dump({'ckpt': ck}, open(f'{a.out}/test.json', 'w'))


@torch.no_grad()
def export(a):
    """per-window outputs + fused tokens, s1_export layout (st = cand logits [N, 2]); test split also as per_sample_test.npz"""
    model = make(a, a.ck); model.eval(); model.keep_tokens = True; os.makedirs(a.out, exist_ok=True)
    for src in a.srcs.split(','):
        for split in a.splits.split(','):
            if os.path.exists(f'{a.out}/{src}_{split}_done.txt'): continue
            ds = J.build(src, split, False, a.speech); N = len(ds); t0 = time.time()
            mm = lambda name, shape, dt: np.lib.format.open_memmap(f'{a.out}/{src}_{split}_{name}.npy', 'w+', dt, shape)
            A = {'f': mm('f', (N, K, D), np.float16), 'a': mm('a', (N, D), np.float16), 's': mm('s', (N, D), np.float16),
                 'fl': mm('fl', (N, K), np.float32), 'st': mm('st', (N, 2), np.float32),
                 'dr': mm('dr', (N, model.dir_head.out_features if model.dir_head is not None else 0), np.float32),   # 12-17: width 0 without a direction head
                 'sp': mm('sp', (N,), np.float32), 'gref': mm('gref', (N,), np.float32),   # 12-17: "anyone speaks" logit; raw GCC-PHAT peak ITD (ms) of the ear pair
                 'fvalid': mm('fvalid', (N, K), bool), 'flabel': mm('flabel', (N, K), np.int8), 'box': mm('box', (N, K, 4), np.float16),
                 'state': mm('state', (N,), np.int8), 'wearer': mm('wearer', (N,), np.int8), 'off': mm('off', (N,), np.int8)}
            i0 = 0
            for b in DataLoader(ds, a.bs, num_workers=a.workers):
                n = len(b['cfg']); bd = T.to(b, a.device); out = run(model, bd); tk = model.last; sl = slice(i0, i0 + n)
                A['f'][sl] = tk['f'].half().cpu().numpy(); A['a'][sl] = tk['a'].half().cpu().numpy(); A['s'][sl] = tk['s'].half().cpu().numpy()
                A['fl'][sl] = out['face'].float().cpu().numpy(); A['st'][sl] = out['cand'].float().cpu().numpy()
                if out['dir'] is not None: A['dr'][sl] = out['dir'].float().cpu().numpy()
                A['sp'][sl] = out['spk'].float().cpu().numpy() if out.get('spk') is not None else 0.0
                A['gref'][sl] = T.gcc_itd(bd['gcc']).float().cpu().numpy()
                A['fvalid'][sl] = b['fvalid'].numpy(); A['flabel'][sl] = b['flabel'].numpy().astype(np.int8); A['box'][sl] = b['box'].numpy().astype(np.float16)
                A['state'][sl] = b['state'].numpy().astype(np.int8); A['wearer'][sl] = b['wearer'].numpy().astype(np.int8); A['off'][sl] = b['off'].numpy().astype(np.int8)
                i0 += n
                if (i0 // a.bs) % 200 == 0: print(f'{src} {split} {i0}/{N} {time.time() - t0:.0f}s', flush=True)
            assert i0 == N, (i0, N)
            for v in A.values(): v.flush()
            if split == 'test':                                           # avsl.analyze layout: labelled visible faces in slot order
                fv, fy, fl = np.asarray(A['fvalid']), np.asarray(A['flabel']), np.asarray(A['fl']); rows, slots = np.where(fv & (fy >= 0))
                os.makedirs(f'{a.out}/test_{src}', exist_ok=True); sc = 1 / (1 + np.exp(-fl[rows, slots]))
                np.savez(f'{a.out}/test_{src}/per_sample_test.npz', face_score=sc, face_score_map=sc, face_label=fy[rows, slots].astype(float),
                         face_sample=rows.astype(float), face_slot=slots, ckpt=a.ck)
            open(f'{a.out}/{src}_{split}_done.txt', 'w').write(f'{N} rows {time.time() - t0:.0f}s ck {a.ck}\n')
            print('EXPORT_DONE', src, split, N, round(time.time() - t0), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--mode', default='train', choices=['train', 'export']); a.add_argument('--device', default='npu:0')
    a.add_argument('--out', required=True); a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--test_srcs', default='')
    a.add_argument('--speech', type=int, default=1); a.add_argument('--cfg', type=int, default=0, help='1: sensor-configuration embedding on the audio token')
    a.add_argument('--chdrop', type=float, default=0.0); a.add_argument('--lam_cand', type=float, default=1.0); a.add_argument('--lam_dir', type=float, default=0.1)
    a.add_argument('--dir_mode', default='bins', choices=['bins', 'reg', 'grid', 'none'], help='reg: one output = ITD / ITD_MAX (full +-90 deg range), Huber loss; bins: DIRK classes over +-DIRMAX; grid (12-04): NB multi-label ITD bins, any number of speakers; none (12-17): no direction head')
    a.add_argument('--lage', type=int, default=1, help='12-17: 0 = no per-face lag evidence layer'); a.add_argument('--spk_head', type=int, default=0, help='12-17: 1 = "anyone speaks" head')
    a.add_argument('--lam_spk', type=float, default=1.0)
    a.add_argument('--bs', type=int, default=64); a.add_argument('--lr', type=float, default=5e-5); a.add_argument('--wd', type=float, default=1e-5)
    a.add_argument('--epochs', type=int, default=50); a.add_argument('--patience', type=int, default=10); a.add_argument('--min_delta', type=float, default=0.001)
    a.add_argument('--seed', type=int, default=1234); a.add_argument('--workers', type=int, default=16); a.add_argument('--smoke', type=int, default=0)
    a.add_argument('--resume', action='store_true'); a.add_argument('--test_degraded', type=int, default=1)
    a.add_argument('--ck', default=''); a.add_argument('--splits', default='train,val,test')      # export
    a.add_argument('--src_w', default='', help='per-source weight on the face / candidate loss terms, e.g. ego4d:2 (12-02)')
    a = a.parse_args()
    T.ARGS = argparse.Namespace(model='dolphin', face=1, lam=0.1, lam_face=1.0, aux=2)           # train_zhao helpers (face_bce, ap, to)
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False
    if a.mode == 'train': train(a)
    else: export(a)


if __name__ == '__main__':
    main()
