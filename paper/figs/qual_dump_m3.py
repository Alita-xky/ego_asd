"""12-27 dump one 30 s EasyCom stretch for the qualitative figure: GT / ours / DiariZen+TalkNet / TalkNet per window,
global id -> GT pid mapping per method (as qual_pick), head yaw; frames copied at 1 fps."""
import json, collections, sys, os, shutil
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; G = f"{R}/ec/trackgt"
VIEW, K0 = sys.argv[1], int(sys.argv[2]); K1 = K0 + 750
gt = json.load(open(f"{G}/easycom9_test_gt.json"))[VIEW]; Y = json.load(open(f"{R}/ec/meta9/video_yaw_v2.json"))[VIEW]
M = dict(ours=f"{R}/ident/C2Lc_on/FULL_easycom9_tracks.json", dzt=f"{R}/ident/std/std_dzt_talknet_ft_m3_easycom9_tracks.json",
         tn=f"{R}/ident/ASDOt_talknet_ft_m3/FULL_easycom9_tracks.json", dz=f"{R}/ident/std/std_dz_easycom9_tracks.json")
T = {m: {k: ds for k, ds in json.load(open(p))[VIEW]} for m, p in M.items()}
G_ = {k: ds for k, ds in gt}
ad = lambda a, b: abs((a - b + 180) % 360 - 180)
MP = {}
for m in T:
    co = collections.Counter()
    for k, ds in G_.items():
        for g in ds:
            if g[1] is None: continue
            for o in T[m].get(k, []):
                if ad(o[1], g[1]) <= 20: co[(o[0], g[0])] += 1
    mp = {}
    for (o, g), c in co.most_common():
        if o not in mp: mp[o] = g
    MP[m] = mp
rows = [dict(k=k, gt=G_.get(k, []), yaw=Y.get(str(k)), **{m: T[m].get(k, []) for m in T}) for k in range(K0, K1, 5)]
od = f"{R}/work/qual/{VIEW}_{K0}"; os.makedirs(od, exist_ok=True)
json.dump(dict(view=VIEW, k0=K0, map=MP, rows=rows), open(f"{od}/data.json", "w"))
for k in range(K0, K1, 25):
    f = f"{R}/ec/frames5/{VIEW}/{k // 5:06d}.jpg"
    if os.path.exists(f): shutil.copy(f, od)
print("DUMPED", od, len(rows), len(os.listdir(od)))
