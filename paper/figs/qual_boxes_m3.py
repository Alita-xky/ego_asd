"""12-27 face boxes for the qualitative grid: per window of EC_S02_R0 k in [9250, 9750): every face slot's box (normalized
x1 y1 x2 y2), linked row id (cid, the id the tracks json uses for 'face' dets of ours / TalkNet / DiariZen + TalkNet) and
ground-truth person (pid)."""
import json, os, sys, numpy as np
sys.path.insert(0, "/home/ma-user/modelarts/user-job-dir/ego_asd/code")
from avsl.ident import load
from avsl.ident_gt import base_of
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; S = f"{R}/s1x/C2Lc_s1"; VIEW, K0, K1 = "EC_S02_R0", 9250, 9750
d = load("easycom9", "test", S, f"{S}/idx", "", "", "", "arc", "_on")
names = [os.path.basename(os.path.dirname(v.dir)) for v in base_of("easycom9", "test").views]; VI = names.index(VIEW)
rows = np.where(d["vi"] == VI)[0]; out = {}
for i in rows:
    k = int(d["k"][i])
    if not K0 <= k < K1: continue
    out[k] = [[np.asarray(d["box"][i, s]).round(4).tolist(), int(d["cid"][i, s]), int(d["pid"][i, s])] for s in range(d["cid"].shape[1]) if int(d["cid"][i, s]) >= 0 or int(d["pid"][i, s]) >= 0]
json.dump(out, open(f"{R}/work/qual/{VIEW}_{K0}/boxes.json", "w")); print("BOXES", VI, len(out))
