"""Tidy ego_asd: move everything the final version does not use into history/, records into records/. Moves only, nothing is deleted.
usage: tidy_1216.py plan | do | undo      map: records/tidy_1216.tsv (old<TAB>new)"""
import os, sys, fnmatch
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; os.chdir(R); M = "records/tidy_1216.tsv"
if sys.argv[1] == "undo":
    L = [l.rstrip("\n").split("\t") for l in open(M)]
    for a, b in reversed(L):
        assert not os.path.lexists(a), a
        os.makedirs(os.path.dirname(a) or ".", exist_ok=True); os.rename(b, a)
    print("UNDONE", len(L)); sys.exit()
P = []
def mv(src, dst): P.append((src, dst))
def sift(d, dst, keep=(), only=None):
    for x in sorted(os.listdir(d)):
        if only is not None and not any(fnmatch.fnmatchcase(x, o) for o in only): continue
        if any(fnmatch.fnmatchcase(x, k) for k in keep): continue
        mv(f"{d}/{x}", f"{dst}/{x}")
# root
KEEP = {"README.md", "zhao_env.sh", "base_pipeline.log", "RAW_DATA_LINKS.md", "raw_file_list_1216.tsv.zst", "old_versions_records_1216.tar.zst"}
for x in sorted(os.listdir(".")):
    if os.path.isfile(x) and x not in KEEP: mv(x, ("history/root_scripts/" if x.endswith((".sh", ".py")) else "history/root_logs/") + x)
for x in ("base_logs", "dfeat_logs", "ego4d_logs", "batch"): mv(x, f"history/root_logs/{x}")
for x in ("avtrack", "mcorec"): mv(x, f"history/other_datasets/{x}")
mv("env_freeze_1216", "records/env_freeze_1216")
for x in ("raw_file_list_1216.tsv.zst", "old_versions_records_1216.tar.zst"): mv(x, f"records/{x}")
mv("RAW_DATA_LINKS.md", "docs/RAW_DATA_LINKS.md")
# sub-folders
sift("percep", "history/percep", keep=("P7", "P7s2", "P7s3", "seed_chain.sh", "seeds_1208.log"))
sift("ident", "history/ident", keep=("proj1", "tracks", "v1206", "v1206_ego4d", "v1208_det", "seeds_1208", "diag_1210"))
sift("ident/tracks", "history/ident_tracks", keep=("ASD_*", "AVTracker*"))
sift("ec", "history/ec", keep=("asd_cache", "avsl_cache", "dfeat", "dfeat9", "labels_out", "meta", "meta9", "root", "sfeat", "sfeat9", "trackeval", "trackgt", "wfeat", "wfeat9"))
sift("ec/trackeval", "history/ec_trackeval", keep=("v1206_*", "seed1208_*", "AVTracker5.json", "ASD_lightasd_ava.json", "ASD_lightasd_ft_joint.json", "ASD_loconet_ava.json", "ASD_talknet_ava.json", "ASD_talknet_ft_joint.json"))
sift("ego4d", "history/ego4d", only=("base.sh", "check", "det_chain*", "ego4d_crops_trainval.sh", "kpsflag*", "loconet.sh", "logs", "pipeline*"))
sift("avtracker", "history/avtracker", only=("sam3_diag*", "out_ec_old_184928", "__pycache__", "fusion_result.json", "run_ec_short.log", "run_ec_s02r1.log"))
sift("code", "history/code", only=("*.py", "fusion_result.json", "kernel_meta"))
sift("code/avsl", "history/code", only=("*.bak_1206", "fusion_result.json", "kernel_meta"))
links = []
for r, ds, fs in os.walk("."):
    if r.startswith(("./venv", "./packed")): continue
    for x in ds + fs:
        p = os.path.join(r, x)
        if os.path.islink(p): links.append((p, os.path.relpath(os.path.join(os.path.dirname(p), os.readlink(p)) if not os.path.isabs(os.readlink(p)) else os.readlink(p), R)))
S = [a for a, _ in P]; assert len(set(S)) == len(S); assert len({b for _, b in P}) == len(P), "name clash"
bad = [(l, t) for l, t in links if any(t == s or t.startswith(s + "/") for s in S)]
print("moves", len(P), "links into moved files", len(bad), bad[:5])
if bad: sys.exit(1)
if sys.argv[1] == "plan":
    from collections import defaultdict
    g = defaultdict(list)
    for a, b in P: g[os.path.dirname(b)].append(os.path.basename(a))
    for k, v in g.items(): print(f"[{k}] {len(v)}:", " ".join(v)[:700])
else:
    assert not os.path.exists(M); os.makedirs("records", exist_ok=True)
    with open(M, "w") as o:
        for a, b in P:
            assert not os.path.lexists(b), b
            os.makedirs(os.path.dirname(b), exist_ok=True); os.rename(a, b); o.write(f"{a}\t{b}\n"); o.flush()
    print("MOVED", len(P))
