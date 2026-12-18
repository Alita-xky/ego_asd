"""Ego4D av_val mAP split by whether the head track ever got face keypoints (avsl.ego4d_kpsflag): 'kps' tracks got a real
mouth crop for DOLPHIN, 'nokps' tracks only a box-relative guess (back of head, profile, blur, tiny). Same rows, same
official AVA script as avsl.ego4d_eval; the per-run gt.csv / pred.csv written by ego4d_eval are reused (row order = clip
order of split('test'), rows of gt_rows.npz), so nothing is re-scored. Chance = share of speaking boxes in the subset.
记什么: $E4D/eval_subset/<name>_<kps|nokps>/{gt.csv, pred.csv, result.json}; table printed + $E4D/eval_subset/table.json
怎么用: python -m avsl.ego4d_subset_eval --names J4E9_W3_s1,J4E9_W3_s2,lightasd_ava,talknet_ava
"""
import argparse, csv, glob, json, os, re, subprocess, sys
import numpy as np
from .ava_eval import OFFICIAL, HDR

E4D = os.environ.get('E4D', '/home/ma-user/modelarts/user-job-dir/ego_asd/ego4d')


def official(gt, pred):
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=os.environ.get('AVA_EVAL_PYLIB', '/home/ma-user/modelarts/user-job-dir/ego_asd/pylib/trackeval'))
    shim = ('import sys, runpy, numpy as np; np.float = float; '
            f'sys.argv = [{OFFICIAL!r}, "-g", {gt!r}, "-p", {pred!r}]; runpy.run_path({OFFICIAL!r}, run_name="__main__")')
    out = subprocess.run([sys.executable, '-c', shim], capture_output=True, text=True, env=env)
    mt = re.search(r'average precision: ([\d.]+)%', out.stdout + out.stderr)
    return float(mt.group(1)) if mt else None


def main():
    g = argparse.ArgumentParser(); g.add_argument('--names', required=True)
    g.add_argument('--by', default='kps', help="kps: tracks with / without keypoints; size: box height terciles (small / mid / large)")
    a = g.parse_args()
    flag = {}                                                     # 'clip:pid:track' -> True if any frame matched a detection
    for f in glob.glob(f'{E4D}/kpsflag/*.json'):
        cid = os.path.basename(f)[:-5]
        for ent, (nchk, nmatch) in json.load(open(f)).items(): flag[f'{cid}:{ent}'] = nmatch > 0
    assert flag, 'no kpsflag files'
    table = {}; ENT, LAB = HDR.index('entity_id'), HDR.index('label'); cuts = None
    for name in a.names.split(','):
        d = f'{E4D}/eval/{name}'; G = list(csv.reader(open(f'{d}/gt.csv'))); Pr = list(csv.reader(open(f'{d}/pred.csv')))
        assert G[0] == HDR and len(G) == len(Pr), name
        miss = sum(1 for r in G[1:] if r[ENT] not in flag); assert miss == 0, (name, miss, G[1][ENT])
        if a.by == 'kps': subs = (('kps', lambda r: flag[r[ENT]]), ('nokps', lambda r: not flag[r[ENT]]))
        else:
            hgt = lambda r: float(r[5]) - float(r[3])             # box height, fraction of the frame
            if cuts is None: cuts = np.quantile([hgt(r) for r in G[1:]], [1 / 3, 2 / 3]); print('height terciles', np.round(cuts, 3))
            subs = (('small', lambda r: hgt(r) < cuts[0]), ('mid', lambda r: cuts[0] <= hgt(r) < cuts[1]), ('large', lambda r: hgt(r) >= cuts[1]))
        for sub, fn in subs:
            od = f'{E4D}/eval_subset/{name}_{sub}'; os.makedirs(od, exist_ok=True)
            keep = [i for i in range(1, len(G)) if fn(G[i])]
            with open(f'{od}/gt.csv', 'w', newline='') as fg, open(f'{od}/pred.csv', 'w', newline='') as fp:
                wg, wp = csv.writer(fg), csv.writer(fp); wg.writerow(G[0]); wp.writerow(Pr[0])
                for i in keep: wg.writerow(G[i]); wp.writerow(Pr[i])
            pos = sum(1 for i in keep if G[i][LAB] == 'SPEAKING_AUDIBLE')
            res = {'name': name, 'subset': sub, 'rows': len(keep), 'positives': pos, 'chance': round(100 * pos / max(len(keep), 1), 1),
                   'tracks': len({G[i][ENT] for i in keep}), 'mAP': official(f'{od}/gt.csv', f'{od}/pred.csv')}
            json.dump(res, open(f'{od}/result.json', 'w'), indent=1); table[f'{name}_{sub}'] = res
            print(f"{name:14s} {sub:6s} rows {len(keep):7d} pos {res['chance']:5.1f}% tracks {res['tracks']:5d} mAP {res['mAP']}", flush=True)
    json.dump(table, open(f'{E4D}/eval_subset/table_{a.by}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
