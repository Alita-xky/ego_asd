"""AVR-Net (Xu et al., AVA-AVD, ACM MM 2022) as the LEARNED face+voice memory baseline (12-01).

Same perception block as ours decides where there is speech and which face speaks (window probabilities from
avsl.ident.load: p_f per face, p_w wearer, p_off off-screen, threshold --t); AVR-Net then decides WHO: its own
chunking (speech runs cut into <= 2 s chunks every 0.5 s, >= 0.2 s, as its AVA-AVD loader), one sample per (chunk,
speaking face) with ONE aligned 112 x 112 RGB face image (its snippet_length), a face-less sample when no face
speaks (wearer / off-screen), audio = the chunk's mono 16 kHz waveform at RMS 0.1; its released model (trained on
AVA-AVD + VoxCeleb 1/2, frozen ResNetSE34 voice + iResNet face backbones, relation CNN with visibility task tokens)
scores every pair of samples of a view, AHC at its released threshold (0.14) gives the clusters. Clusters are mapped
back to the 0.2 s windows (a window's predicted speakers = the clusters of the samples covering it) and scored with
avsl.ident.score_view like every other memory row (DER, off-screen naming recall / precision, Hungarian mapping).
Faces: EgoCom / EasyCom use the stored SCRFD landmarks of the track frame (box layout when none), Ego4D the box
layout (no landmarks stored) - the same crops our ArcFace vectors come from.
记什么: <out>/avrnet_<src>.json (+ _chunks.npz with the cluster per sample) ; printed IDENT AVRNET <src> {...}
怎么用: . $R/zhao_env.sh; python -m avsl.avrnet --srcs egocom,easycom9,ego4d --s1 $R/s1x/P1_s1 --s2 $R/temporal/P1_ctx --device npu:0 --out $R/ident/runs_P1
"""
import argparse, glob, importlib.util, json, os, sys, time, types
import numpy as np, torch, cv2
from . import joint_zhao as J
from .ident import load as load_pred, score_view
from .ident_gt import base_of, conv_cam
from .arc_feats import grab_frames, session_runs, box_kps, WORK, SFPS
from .temporal import K
from labels.faces import arc_crop
from labels.audio import load16k

R = J.R; REPO = f'{R}/third_party/AVA-AVD/model/mmsc/models/token/encoders'; WTS = f'{R}/models/avrnet/avrnet_model_sd.pt'
FPS, SR = 25, 16000; CH_MAX, CH_MIN, CH_STEP = 2.0, 0.2, 0.5        # AVA-AVD loader: max_frame 200, min 20, step 50 (1/100 s)


class Cfg(dict):
    def __getattr__(self, k): return self[k]


def _stub(sd):
    """the encoder files import mmsc.utils.{fileio,checkpoint,download}: minimal stand-ins (weights come from the full ckpt)"""
    def mk(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
    mk('mmsc'); mk('mmsc.utils'); mk('mmsc.utils.fileio', PathManager=types.SimpleNamespace(isfile=lambda p: True))
    mk('mmsc.utils.download', download_from_google_drive=lambda *a, **k: None)
    def load_pretrained_model(path, init=True):
        pre = 'audio_encoder.' if 'audio' in os.path.basename(path) else 'video_encoder.'
        return {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    mk('mmsc.utils.checkpoint', load_pretrained_model=load_pretrained_model)


def _file(name):
    spec = importlib.util.spec_from_file_location(f'avr_{name}', f'{REPO}/{name}.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def build(dev):
    sd = torch.load(WTS, map_location='cpu')['model']; _stub(sd); A, V, Rl = _file('audio'), _file('video'), _file('relation')
    audio = A.AudioEncoder(Cfg(num_filters=[32, 64, 128, 256], layers=[3, 4, 6, 3], encoder_type='ASP', n_mels=64, log_input=True, fix_layers='all', init_weight='backbone_audio.pth'))
    video = V.VideoEncoder(Cfg(layers=[3, 4, 14, 3], num_features=512, inplanes=64, fix_layers='all', init_weight='backbone_faces.pth'))
    rel = Rl.RelationLayer(Cfg(num_shot=1, num_way=5, layers=[8, 6], num_filters=[256, 64]))
    rel.load_state_dict({k[len('relation_layer.'):]: v for k, v in sd.items() if k.startswith('relation_layer.')})
    return audio.cpu().eval(), video.to(dev).eval(), rel.to(dev).eval()          # voice encoder on CPU: its mel spectrogram needs complex abs (no NPU kernel)


def ahc(sim, thr):
    """AVR-Net's AVDCluster: average-link agglomeration on -similarity until the closest pair is below thr"""
    dist = -sim.astype(np.float64).copy(); np.fill_diagonal(dist, np.inf); cl = [[i] for i in range(len(dist))]
    while len(dist) > 1:
        mi, mj = np.sort(np.unravel_index(dist.argmin(), dist.shape))
        if dist[mi, mj] > -thr: break
        dist[:, mi] = dist[mi, :] = (dist[mi, :] * len(cl[mi]) + dist[mj, :] * len(cl[mj])) / (len(cl[mi]) + len(cl[mj]))
        dist[:, mj] = dist[mj, :] = np.inf; cl[mi].extend(cl[mj]); cl[mj] = None
    lab = np.empty(len(dist), int)
    for i, c in enumerate([c for c in cl if c]): lab[c] = i
    return lab


def chunks_of(d, rows, t):
    """AVA-AVD chunking over the windows of one view -> [(t0, t1, track id or -1, frame k for the face)]"""
    ks = d['k'][rows]; o = np.argsort(ks); rows, ks = rows[o], ks[o]; dk = np.diff(ks); step = int(np.median(dk[dk > 0])) if (dk > 0).any() else 5
    speak = (d['pw'][rows] > t) | (d['poff'][rows] > t) | (d['pf'][rows] > t).any(1); segs = []
    for i in np.where(speak)[0]:
        if segs and ks[i] - segs[-1][1] <= step: segs[-1][1] = ks[i]
        else: segs.append([ks[i], ks[i]])
    out = []
    for a, b in segs:
        s, e = a / FPS, (b + step) / FPS
        for c0 in np.arange(s, e, CH_STEP):
            if e - c0 < CH_MIN: break
            c1 = c0 + min(CH_MAX, e - c0); sel = np.where((ks / FPS >= c0) & (ks / FPS < c1))[0]; tr = {}
            for i in sel:
                for sl in range(K):
                    tid = int(d['tid'][rows[i], sl])
                    if tid >= 0 and d['pf'][rows[i], sl] > t: tr.setdefault(tid, []).append(int(ks[i]))
            if tr:
                for tid, kk in tr.items(): out.append((c0, c1, tid, kk[len(kk) // 2]))
            else: out.append((c0, c1, -1, -1))
    return out


def face_source(src, V, m):
    """-> (mp4 path, video fps, frame index map k -> video frame, banner flag, landmark lookup (ti, k) -> kps or None)"""
    conv, p = conv_cam(V)
    if src == 'easycom9':
        s, r = int(conv[4:6]), int(conv.split('_R')[1]); segs = session_runs(s)[r]; t0 = segs[0][1]
        z = np.load(f'{WORK["easycom9"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']
        lk = {}
        for ti, tr in enumerate(z):
            for j, (f, dt) in enumerate(zip(np.asarray(tr['frames']), np.asarray(tr['det'], bool))):
                if dt: lk[(ti, int(f))] = np.asarray(tr['kps'][j], np.float32)
        return dict(segs=segs, t0=t0, lk=lk)
    if src == 'egocom':
        import labels.common as LC
        mp4 = LC.conv_info(conv)['videos'][p]['mp4']
        z = np.load(f'{WORK["egocom"]}/{conv}/work/faces_P{p}.npz', allow_pickle=True)['tracks']; lk = {}
        for ti, tid in enumerate(m['tid']):
            tr = z[int(tid.split('_T')[1])]
            for j, (f, dt) in enumerate(zip(np.asarray(tr['frames']), np.asarray(tr['det'], bool))):
                if dt: lk[(ti, int(f))] = np.asarray(tr['kps'][j], np.float32)
        return dict(mp4=mp4, lk=lk)
    return dict(mp4=f'{R}/ego4d/v2/clips/{conv}.mp4', lk={})


def crops_for(src, V, m, want):
    """want: {(ti, k)} -> {(ti, k): 112x112 BGR crop}"""
    fs = face_source(src, V, m); out = {}
    def crop(img, ti, k):
        kps = fs['lk'].get((ti, k))
        if kps is None: kps = box_kps(m['boxes'][int(m['off'][ti] + k - m['f0'][ti])])
        return arc_crop(img, kps)
    if src == 'easycom9':
        byframe = {}
        for ti, k in want: byframe.setdefault(int(round(0.8 * k)), []).append((ti, k))
        fo = [int(round((t - fs['t0']) * SFPS)) for _, t, _, _ in fs['segs']]
        for (v, _, nf, _), o in zip(fs['segs'], fo):
            local = {i - o for i in byframe if o <= i < o + nf}
            for i, img in grab_frames(v, local, banner=True, offset=o):
                for ti, k in byframe[i]: out[(ti, k)] = crop(img, ti, k)
    else:
        cap = cv2.VideoCapture(fs['mp4']); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release(); byframe = {}
        for ti, k in want: byframe.setdefault(int(round(k / FPS * fps)), []).append((ti, k))
        for i, img in grab_frames(fs['mp4'], set(byframe)):
            for ti, k in byframe[i]: out[(ti, k)] = crop(img, ti, k)
    return out


@torch.no_grad()
def feats(models, wav, chunks, crops, dev):
    audio, video, _ = models; fa, fv, vis = [], [], []
    for c0, c1, tid, k in chunks:
        x = wav[int(c0 * SR):int(c1 * SR)].astype(np.float32); x = x * (0.1 / max(1e-4, float(np.sqrt(np.mean(x ** 2)))))
        fa.append(audio(types.SimpleNamespace(audio=torch.from_numpy(x)[None, None])).float()[0, 0])
        img = crops.get((tid % 1000000, k)) if tid >= 0 else None
        if img is None: fr = torch.zeros(3, 112, 112); vis.append(0)
        else: fr = (torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255 - 0.5) / 0.5; vis.append(1)
        fv.append(video(types.SimpleNamespace(frames=fr[None, None, :, None].to(dev))).float().cpu()[0, 0])
    return torch.stack(fa), torch.stack(fv), np.array(vis)


@torch.no_grad()
def pair_scores(models, fa, fv, vis, dev, bs=512):
    _, _, rel = models; n = len(vis); S = np.eye(n, dtype=np.float32); ii, jj = np.triu_indices(n, 1)
    for s in range(0, len(ii), bs):
        i, j = ii[s:s + bs], jj[s:s + bs]
        v = torch.stack([fv[i], fv[j]], 1).to(dev); a = torch.stack([fa[i], fa[j]], 1).to(dev)
        t1 = torch.tensor(2 * vis[i] + vis[j], device=dev); t2 = torch.tensor(2 * vis[j] + vis[i], device=dev)
        sc = rel.predict(v, a, [t1, t2]).float().cpu().numpy()[:, 0]; S[i, j] = S[j, i] = sc
    return S


def run_src(src, a, models, dev):
    idx = f'{a.s1}/idx'; d = load_pred(src, 'test', a.s1, idx, a.s2, a.proj, a.win, 'track'); base = base_of(src, 'test'); tot = {}; info = {}
    for nv, v in enumerate(np.unique(d['vi'])):
        if a.limit and nv >= a.limit: break
        t0 = time.time(); rows = np.where(d['vi'] == v)[0]; rows = rows[np.argsort(d['k'][rows])]; V = base.views[int(v)]; m = V.m
        ch = chunks_of(d, rows, a.t)
        if not ch: continue
        want = {(tid % 1000000, k) for _, _, tid, k in ch if tid >= 0}; crops = crops_for(src, V, m, want)
        wav = load16k(V.wav); fa, fv, vis = feats(models, wav, ch, crops, dev); S = pair_scores(models, fa, fv, vis, dev); lab = ahc(S, a.thr)
        P, G, op = [], [], []
        for i in rows:
            tk = d['k'][i] / FPS; pred = set(); o = None
            for (c0, c1, tid, _), c in zip(ch, lab):
                if c0 <= tk < c1:
                    pred.add(int(c))
                    if tid < 0: o = int(c)
            P.append(pred); G.append({int(q) for q in d['talk'][i] if q >= 0}); op.append(o)
        s = score_view(P, G, op, d, rows)
        for k2, v2 in s.items(): tot[k2] = tot.get(k2, 0) + v2
        info[int(v)] = dict(chunks=len(ch), faces=int(vis.sum()), clusters=int(lab.max() + 1), crops_missing=len(want) - len(crops), sec=round(time.time() - t0))
        print(f'  view {v} chunks {len(ch)} with_face {int(vis.sum())} clusters {lab.max() + 1} crops {len(crops)}/{len(want)} {time.time() - t0:.0f}s', flush=True)
    r = dict(src=src, args=vars(a), counts=tot, views=info,
             DER=round((tot['miss'] + tot['fa'] + tot['conf']) / max(tot['gt'], 1), 4), miss=round(tot['miss'] / max(tot['gt'], 1), 4),
             fa=round(tot['fa'] / max(tot['gt'], 1), 4), conf=round(tot['conf'] / max(tot['gt'], 1), 4),
             off_recall=round(tot['off_hit'] / max(tot['off_gt'], 1), 4), off_recall_known=round(tot['off_known_hit'] / max(tot['off_known'], 1), 4),
             off_prec=round(tot['off_named_ok'] / max(tot['off_named'], 1), 4), off_named=tot['off_named'])
    json.dump(r, open(f'{a.out}/avrnet_{src}.json', 'w'), indent=1)
    print('IDENT AVRNET', src, json.dumps({k2: r[k2] for k2 in ('DER', 'miss', 'fa', 'conf', 'off_recall', 'off_recall_known', 'off_prec', 'off_named')}), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--srcs', default='egocom,easycom9,ego4d'); a.add_argument('--s1', default=f'{R}/s1x/P1_s1'); a.add_argument('--s2', default='')
    a.add_argument('--win', default=''); a.add_argument('--proj', default=''); a.add_argument('--t', type=float, default=0.5); a.add_argument('--thr', type=float, default=0.14)
    a.add_argument('--device', default='npu:0'); a.add_argument('--out', default=f'{R}/ident/runs_P1'); a.add_argument('--limit', type=int, default=0)
    a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.device.startswith('npu'): import torch_npu  # noqa: F401
    models = build(a.device)
    for src in a.srcs.split(','): run_src(src, a, models, a.device)


if __name__ == '__main__':
    main()
