"""AVTracker output on the Ego4D test clips -> avsl.ego4d_der prediction json (12-06). AVTracker writes one mask per 1 fps
frame in which a person sounds (<run>/<clip>/<person_id>/frame_XXXXX.png); window k (25 fps) takes the persons whose mask
of second round(k / 25) is not empty. AVTracker has no wearer: --wearer adds 'W' where OUR stage-1 wearer head says the
wearer speaks (pw > 0.5), the same help the 'TalkNet ft + wearer' baseline gets. A clip without output (failed run) stays
in the file with empty windows, so it is scored, not skipped.
记什么: <out>.json {view index: [[k, [labels]], ...]}
怎么用: python -m avsl.avtracker_to_ego4d_pred --run $R/avtracker/out_ego4d --out $R/ident/v1206_ego4d/AVTracker_ego4d_pred [--wearer]
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image
from .ident_gt import base_of, conv_cam
from .temporal import index_arrays

R = '/home/ma-user/modelarts/user-job-dir/ego_asd'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--run', required=True); a.add_argument('--out', required=True)
    a.add_argument('--wearer', action='store_true'); a.add_argument('--idx', default=f'{R}/s1x/P7_s1/idx'); a = a.parse_args()
    base = base_of('ego4d', 'test'); vi, kk, _ = index_arrays('ego4d', 'test', a.idx); pw = None
    if a.wearer:
        from .ident import load
        pw = np.asarray(load('ego4d', 'test', f'{R}/s1x/P7_s1', a.idx, '', '', '', 'oracle')['pw'])
    out = {}; n_png = 0; unfinished = []
    for v, V in enumerate(base.views):
        conv, _ = conv_cam(V); vd = os.path.join(a.run, conv); sec = {}
        if not os.path.isfile(vd + '.done'): unfinished.append(conv)
        for pd in sorted(glob.glob(os.path.join(vd, '*'))):
            if not os.path.isdir(pd): continue
            for f in glob.glob(os.path.join(pd, 'frame_*.png')):
                n_png += 1
                if (np.array(Image.open(f).convert('L')) > 127).any(): sec.setdefault(int(os.path.basename(f)[6:-4]), set()).add(os.path.basename(pd))
        rows = np.where(vi == v)[0]; rows = rows[np.argsort(kk[rows])]
        out[str(v)] = [[int(kk[i]), sorted(sec.get(int(round(kk[i] / 25)), set()) | ({'W'} if pw is not None and pw[i] > 0.5 else set()))] for i in rows]
    json.dump(out, open(a.out + '.json', 'w'))
    print('AVT_EGO4D_PRED', a.out + '.json', 'clips', len(out), 'mask pngs', n_png, 'unfinished', len(unfinished), flush=True)


if __name__ == '__main__':
    main()
