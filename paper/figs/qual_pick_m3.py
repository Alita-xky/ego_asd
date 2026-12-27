"""12-27 qualitative figure: pick 30 s EasyCom stretches where an off-screen speaker is named + located by ours but not by
DiariZen + TalkNet (std_dzt). id mapping per view and method: pred id -> GT pid by most co-occurrences within 20 deg."""
import json, collections, sys
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; G = f"{R}/ec/trackgt"
gt = json.load(open(f"{G}/easycom9_test_gt.json")); yaw = json.load(open(f"{R}/ec/meta9/video_yaw_v2.json"))
M = dict(ours=f"{R}/ident/C2Lc_on/FULL_easycom9_tracks.json", dzt=f"{R}/ident/std/std_dzt_talknet_ft_m3_easycom9_tracks.json",
         tn=f"{R}/ident/ASDOt_talknet_ft_m3/FULL_easycom9_tracks.json")
T = {m: json.load(open(p)) for m, p in M.items()}
ad = lambda a, b: abs((a - b + 180) % 360 - 180)
def mapping(G_, O_):
    co = collections.Counter()
    for k, ds in G_.items():
        for g in ds:
            for o in O_.get(k, []):
                if ad(o[1], g[1]) <= 20: co[(o[0], g[0])] += 1
    mp = {}
    for (o, g), c in co.most_common():
        if o not in mp: mp[o] = g
    return mp
res = []
for n in gt:
    G_ = {k: [g for g in ds if g[1] is not None] for k, ds in gt[n]}; Y = {int(k): float(x) for k, x in yaw[n].items()}
    O = {m: {k: ds for k, ds in T[m][n]} for m in T}; MP = {m: mapping(G_, O[m]) for m in T}
    ok = lambda m, k, g: any(MP[m].get(o[0]) == g[0] and ad(o[1], g[1]) <= 20 for o in O[m].get(k, []))
    ks = sorted(set(G_) | set(Y)); kmax = max(ks)
    for k0 in range(0, kmax - 750, 50):
        win = [k for k in range(k0, k0 + 750, 5)]
        st = collections.Counter(); ppl = set()
        for k in win:
            for g in G_.get(k, []):
                ppl.add(g[0]); vis = int(g[3]) == 1; c = 'in' if vis else 'off'
                st[c] += 1
                for m in T: st[(m, c)] += ok(m, k, g)
        ys = [Y[k] for k in win if k in Y]
        if st['off'] < 15: continue
        yr = max(ys) - min(ys) if ys else 0
        res.append(dict(view=n, k0=k0, off=st['off'], inn=st['in'], ours_off=st[('ours', 'off')], dzt_off=st[('dzt', 'off')], tn_off=st[('tn', 'off')],
                        ours_in=st[('ours', 'in')], dzt_in=st[('dzt', 'in')], yaw_range=round(yr, 1), ppl=len(ppl)))
res.sort(key=lambda r: -(r['ours_off'] - r['dzt_off']) - 0.3 * (r['ours_in'] - r['dzt_in']))
seen = []
for r in res:
    if any(r['view'] == s['view'] and abs(r['k0'] - s['k0']) < 750 for s in seen): continue
    seen.append(r)
    if len(seen) >= 12: break
for r in seen: print(json.dumps(r))
