"""SAM3 'person' instance masks on AVTrack's labelled frames: turns face-level ASD into AVTrack's mask tracks.

AVTrack's ground truth masks the whole visible body of each sounding person, so a speaking face is handed the SAM3
person mask that holds most of its box (avt_hota.py). Frames = the 1 fps reference images the masks were drawn on.
记什么: $OUT/<clip>.npz  names [F] (frame_xxxxx), lab [F, Hg, Wg] uint8 at the ground-truth mask size (0 = no person,
        i = instance i, painted from low to high score so overlaps go to the higher score), score [F, 64] (nan padded)
怎么用: MSVG/envs/sam3_venv/bin/python -m avsl.avt_sam3 --out $V/sam3 --shard 0 --nshards 4 --device npu:4 [--limit 20]
"""
import argparse, csv, os, sys, time
import numpy as np
from PIL import Image

AVT = os.environ.get('AVTRACK', '/home/ma-user/modelarts/user-job-dir/ego_asd/avtrack')
M = os.environ.get('SAM3_ROOT', '/home/ma-user/modelarts/user-job-dir/MSVG'); CKPT = f'{M}/checkpoints/baselines/sam3/sam3.safetensors'


def main():
    g = argparse.ArgumentParser(); g.add_argument('--out', required=True); g.add_argument('--device', default='npu:4')
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1)
    g.add_argument('--limit', type=int, default=0); g.add_argument('--conf', type=float, default=0.4)
    a = g.parse_args(); os.makedirs(a.out, exist_ok=True)
    import torch
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.set_device(a.device)                                 # SAM3 makes some tensors on the default device
    sys.path.insert(0, f'{M}/exp_code/sam3')
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    proc = Sam3Processor(build_sam3_image_model(checkpoint_path=CKPT, device=a.device), device=a.device, confidence_threshold=a.conf)
    by = {}
    for r in csv.DictReader(open(f'{AVT}/high_fps/frame_alignment.csv')):
        by.setdefault(r['clip_id'], []).append(r)
    clips = sorted(by)[a.shard::a.nshards][:a.limit or None]
    t0 = time.time(); nf = 0
    for c in clips:
        if os.path.exists(f'{a.out}/{c}.npz'): continue
        R = sorted(by[c], key=lambda r: r['reference_filename'])
        names, labs, scs = [], [], []
        for r in R:
            gt = np.array(Image.open(f"{AVT}/{r['merged_mask'].replace('Annotations/', '')}")); Hg, Wg = gt.shape[:2]
            im = Image.open(f"{AVT}/Images/{c}/{r['reference_filename']}").convert('RGB')
            with torch.no_grad():
                o = proc.set_text_prompt(prompt='person', state=proc.set_image(im))
            ms = o['masks'].float().cpu().numpy().reshape(-1, im.height, im.width) > 0; sc = o['scores'].float().cpu().numpy().reshape(-1)
            lab = np.zeros((Hg, Wg), np.uint8); s64 = np.full(64, np.nan, np.float32)
            order = np.argsort(sc)[-64:]                                   # paint low -> high score
            for rank, j in enumerate(order):
                m = np.array(Image.fromarray(ms[j]).resize((Wg, Hg), Image.NEAREST))
                lab[m] = rank + 1; s64[rank] = sc[j]
            names.append(r['reference_filename'][:-4]); labs.append(lab); scs.append(s64); nf += 1
        np.savez_compressed(f'{a.out}/{c}.npz', names=np.array(names), lab=np.stack(labs), score=np.stack(scs))
        print(f'{c} frames {len(R)} total {nf} {time.time() - t0:.0f}s ({(time.time() - t0) / nf:.2f} s/frame)', flush=True)
    print('SAM3_DONE', a.shard, nf, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
