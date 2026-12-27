import json, os, sys, numpy as np
sys.path.insert(0, "/home/ma-user/modelarts/user-job-dir/ego_asd/code")
from avsl.ident import load
from avsl.ident_gt import base_of
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; S = f"{R}/s1x/C2Lc_s1"
d = load("easycom9", "test", S, f"{S}/idx", "", "", "", "arc", "_on")
names = [os.path.basename(os.path.dirname(v.dir)) for v in base_of("easycom9", "test").views]
P = {m: json.load(open(f)) for m, f in dict(ours=f"{R}/ident/C2Lc_on/FULL_easycom9_pred.json", dzt=f"{R}/ident/std/std_dzt_talknet_ft_m3_pv_easycom9_pred.json").items()}
out = {}
for vi, n in enumerate(names):
    rows = np.where(d["vi"] == vi)[0]; rows = rows[np.argsort(d["k"][rows])]
    pm = {m: {k: set(l) for k, l in P[m][str(vi)]} for m in P}
    out[n] = [[int(d["k"][i]), int(int(d["wpid"][i]) in {int(q) for q in d["talk"][i]}), int("W" in pm["ours"].get(int(d["k"][i]), ())), int("W" in pm["dzt"].get(int(d["k"][i]), ()))] for i in rows]
json.dump(out, open(f"{R}/work/qual/wearer_easycom9.json", "w"))
v = out["EC_S02_R0"]; sel = [x for x in v if 9250 <= x[0] < 9750]
print("stretch gtW", sum(x[1] for x in sel), "oursW", sum(x[2] for x in sel), "dztW", sum(x[3] for x in sel))
print([((x[0]-9250)/25, x[1], x[2], x[3]) for x in sel if x[1] or x[2] or x[3]])
for n in out:
    a = np.array(out[n]); g = a[:, 1] == 1
    print(n, "gtW", g.sum(), "oursW recall", round(a[g, 2].mean(), 3), "dztW recall", round(a[g, 3].mean(), 3), "oursW prec", round(a[a[:, 2] == 1, 1].mean(), 3), "dztW prec", round(a[a[:, 3] == 1, 1].mean(), 3) if (a[:, 3] == 1).any() else None)
