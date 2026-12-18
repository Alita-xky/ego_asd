import json, os, shutil, sys, time
R = "/home/ma-user/modelarts/user-job-dir/ego_asd"; os.chdir(R); T = "_trash_1216"
M = json.load(open("packed/MANIFEST.json")); bad = []; hdr = 0; seen = set()
for e in M:
    p, o = "packed/" + e["packed"], e["path"]
    if o.startswith(("/", "packed/", T)) or ".." in o.split("/") or o in seen: bad.append(("path", o)); continue
    seen.add(o)
    if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) != e["psize"]: bad.append(("packed", p)); continue
    if not os.path.isfile(o) or os.path.islink(o): bad.append(("orig", o)); continue
    d = e["size"] - os.path.getsize(o)
    if d == 34 and o.startswith("ego4d/root/egocom_audio_only/") and o.endswith(".wav"): hdr += 1
    elif d: bad.append(("size", o, d))
for a, b in [(open(f"verify_1216/before/{f}").read().replace("verify_1216/before", "X"), open(f"verify_1216/after/{f}").read().replace("verify_1216/after", "X")) for f in ("snap.json", "hota.txt", "ego4d.txt")]:
    if a != b: bad.append(("verify",))
if os.path.islink(T) or not os.path.isdir(T) or os.path.ismount(T): bad.append(("trash",))
print("CHECK entries", len(M), "header-only diff", hdr, "bad", len(bad), bad[:10], flush=True)
if bad or len(M) != 1984 or hdr != 439: print("ABORT nothing deleted"); sys.exit(1)
t = time.time(); shutil.rmtree(T); print("TRASH removed", round(time.time() - t), "s", flush=True)
n = s = 0
for e in M: s += os.path.getsize(e["path"]); os.remove(e["path"]); n += 1
print("RESTORED removed", n, "files", round(s / 1e9, 1), "GB", flush=True)
left = sum(os.path.lexists(e["path"]) for e in M); pk = sum(os.path.getsize("packed/" + e["packed"]) == e["psize"] for e in M)
print("CLEANUP_DONE left", left, "packed ok", pk, "trash exists", os.path.lexists(T), flush=True)
