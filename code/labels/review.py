"""Review stage: short clips with the labels drawn on, plus original sound, for a human to check.

记什么 (OUT/<conv>/review/): <view>_<category>_<k>.mp4 (6 s each) and contact_<view>.jpg
  green box = labelled speaking, red = not speaking, grey = identity unknown; top banner = wearer /
  off-screen speaking; text under each box = identity, how it was found, Light-ASD logit.
Categories per view: wearer (wearer talks), visible (a visible face talks), offscreen (someone talks off
screen), silent (nobody talks). Clips are picked at evenly spaced moments, not cherry-picked.
怎么用: python -m labels.review <conversation_id> [clips_per_category=3]
"""
import csv, json, os, subprocess, sys
import numpy as np, cv2
from .common import FPS, conv_info, workdir, outdir
from .faces import frames25

CLIP = 6 * FPS


def pick(mask, k):
    """k window starts where mask holds for most of a 6 s window, evenly spaced over the talk."""
    n = len(mask); c = np.convolve(mask.astype(float), np.ones(CLIP), 'valid')
    ok = np.where(c >= 0.7 * CLIP)[0]
    if not len(ok): return []
    starts, last = [], -10 ** 9
    for s in ok[np.linspace(0, len(ok) - 1, 4 * k).astype(int)]:
        if s - last >= CLIP: starts.append(int(s)); last = s
    return starts[:: max(1, len(starts) // k)][:k]


def run(conv, per_cat=3):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    ci = conv_info(conv); od = outdir(conv, 'review'); n = int(ci['duration'] * FPS)
    ident = json.load(open(outdir(conv) + '/identity.json'))
    method = {tid: (v['identity'], v['note']) for tid, v in ident['tracks'].items()}
    for p in ci['cams']:
        rows = list(csv.DictReader(open(outdir(conv) + f'/labels_P{p}.csv')))
        fr = list(csv.DictReader(open(outdir(conv) + f'/frames_P{p}.csv')))
        boxes = {}
        for r in rows:
            boxes.setdefault(int(r['frame']), []).append(r)
        wear = np.array([int(r['wearer_speaking']) for r in fr], bool)
        off = np.array([int(r['offscreen_speaking']) for r in fr], bool)
        vis = np.array([bool(r['visible_speaking']) for r in fr], bool)
        cats = {'wearer': wear & ~vis, 'visible': vis & ~wear, 'offscreen': off & ~wear & ~vis, 'silent': ~wear & ~vis & ~off}
        jobs = {(c, i): s for c, m in cats.items() for i, s in enumerate(pick(m, per_cat))}
        want = {}
        for key, s in jobs.items():
            for k in range(s, min(s + CLIP, n)): want.setdefault(k, []).append(key)
        writers, sheet = {}, []
        tmp = workdir(conv, 'review_tmp')
        for k, img in frames25(ci['videos'][p]['mp4'], n):
            if k not in want: continue
            im = img.copy()
            for r in boxes.get(k, []):
                x1, y1, x2, y2 = [int(float(r[c])) for c in ('x1', 'y1', 'x2', 'y2')]
                spk = int(r['speaking']); q, how = method.get(r['track'], (-1, '?'))
                col = (160, 160, 160) if spk < 0 else ((0, 200, 0) if spk == 1 else (0, 0, 230))
                if how == 'reflection': col = (0, 200, 255)   # mirror image of the wearer: yellow
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 3)
                cv2.putText(im, f'P{q} {how[:3]} asd {float(r["asd_logit"]):+.1f}', (x1, y2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            f = fr[k]
            ban = f'view P{p}  t={k / FPS:6.2f}s  wearer: {"SPEAKING" if f["wearer_speaking"] == "1" else "-"}   ' \
                  f'offscreen: {("P" + f["offscreen_who"]) if f["offscreen_speaking"] == "1" else "-"}'
            cv2.rectangle(im, (0, 0), (im.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(im, ban, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            for key in want[k]:
                if key not in writers:
                    writers[key] = cv2.VideoWriter(f'{tmp}/P{p}_{key[0]}_{key[1]}.avi', cv2.VideoWriter_fourcc(*'MJPG'), FPS, (im.shape[1], im.shape[0]))
                writers[key].write(im)
                if k == jobs[key] + CLIP // 2: sheet.append(cv2.resize(im, (640, 360)))
        for (c, i), wr in writers.items():
            wr.release(); s = jobs[(c, i)]
            out = f'{od}/P{p}_{c}_{i}.mp4'
            subprocess.run([ff, '-v', 'error', '-y', '-i', f'{tmp}/P{p}_{c}_{i}.avi', '-ss', f'{s / FPS:.2f}', '-t', f'{CLIP / FPS:.2f}',
                            '-i', ci['videos'][p]['wav'], '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-crf', '23', '-c:a', 'aac', '-shortest', out], check=False)
            os.remove(f'{tmp}/P{p}_{c}_{i}.avi')
        if sheet:
            rows_ = [np.hstack(sheet[i:i + 3] + [np.zeros_like(sheet[0])] * (3 - len(sheet[i:i + 3]))) for i in range(0, len(sheet), 3)]
            cv2.imwrite(f'{od}/contact_P{p}.jpg', np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f'P{p}: clips {len(writers)} -> {od}', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
