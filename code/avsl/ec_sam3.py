"""SAM3 'person' instance labels on the EasyCom 1 fps frames (12-16), for avsl.ec_pixel_eval --mode mask; CPU or NPU.
Same model and prompt as avsl.avt_sam3 (MSVG checkpoint, confidence 0.4). Per frame the masks are painted from low to high
score into one uint8 label image (0 = no person, i = instance i, higher score wins overlaps), saved at the frame's size.
记什么: <out>/<view>/frame_%05d.png (labels) and <out>/<view>/scores.json {frame: [score per instance]}
怎么用: SAM3_ROOT=/home/ma-user/modelarts/user-job-dir/MSVG $SAM3_ROOT/envs/sam3_venv/bin/python -m avsl.ec_sam3 \
          --images $R/avtracker/ec_data/Images --out $R/ec/sam3 --shard 0 --nshards 40 --device cpu --threads 4
        (one shard = every 40th frame of the sorted list of all views; frames already done are skipped)
"""
import argparse, glob, json, os, sys, time
import numpy as np
from PIL import Image

M = os.environ.get('SAM3_ROOT', '/home/ma-user/modelarts/user-job-dir/MSVG'); CKPT = f'{M}/checkpoints/baselines/sam3/sam3.safetensors'


def main():
    g = argparse.ArgumentParser(); g.add_argument('--images', required=True); g.add_argument('--out', required=True)
    g.add_argument('--device', default='cpu'); g.add_argument('--threads', type=int, default=4); g.add_argument('--conf', type=float, default=0.4)
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshards', type=int, default=1); g.add_argument('--limit', type=int, default=0)
    g.add_argument('--pattern', default='*/frame_*.jpg'); a = g.parse_args()
    import torch
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.set_device(a.device)
    else: torch.set_num_threads(a.threads)
    sys.path.insert(0, f'{M}/exp_code/sam3')
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    files = sorted(glob.glob(f'{a.images}/{a.pattern}'))[a.shard::a.nshards][:a.limit or None]
    todo = [f for f in files if not os.path.exists(f"{a.out}/{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[:-4]}.png")]
    print('SHARD', a.shard, 'frames', len(files), 'todo', len(todo), flush=True)
    if not todo: print('EC_SAM3_SHARD_DONE', a.shard, flush=True); return
    proc = Sam3Processor(build_sam3_image_model(checkpoint_path=CKPT, device=a.device), device=a.device, confidence_threshold=a.conf)
    t0 = time.time()
    for n, f in enumerate(todo):
        view = os.path.basename(os.path.dirname(f)); name = os.path.basename(f)[:-4]; od = f'{a.out}/{view}'; os.makedirs(od, exist_ok=True)
        im = Image.open(f).convert('RGB')
        with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=not a.device.startswith('npu')):   # CPU: the model casts inputs to bf16 itself
            o = proc.set_text_prompt(prompt='person', state=proc.set_image(im))
        ms = o['masks'].float().cpu().numpy().reshape(-1, im.height, im.width) > 0; sc = o['scores'].float().cpu().numpy().reshape(-1)
        lab = np.zeros((im.height, im.width), np.uint8)
        for i in np.argsort(sc):
            if i < 255: lab[ms[i]] = i + 1
        Image.fromarray(lab).save(f'{od}/{name}.png')
        with open(f'{od}/scores_{a.shard}.jsonl', 'a') as fh: fh.write(json.dumps({name: [round(float(s), 4) for s in sc]}) + '\n')
        if n % 10 == 0: print('SAM3', a.shard, n + 1, '/', len(todo), 'masks', int(ms.shape[0]), f'{(time.time() - t0) / (n + 1):.1f} s/frame', flush=True)
    print('EC_SAM3_SHARD_DONE', a.shard, len(todo), f'{(time.time() - t0) / len(todo):.1f} s/frame', flush=True)


if __name__ == '__main__':
    main()
