#!/usr/bin/env python3
"""Delete the files that cache_pack.py unpack restored, to free the space again. packed/ is never touched.
Each file is deleted only if its packed version exists with the size in MANIFEST.json and the restored file has the original size
(the 439 Ego4D wavs restore 34 bytes shorter: a lost header tag, see docs/复现.md).
usage: python packed/clean_restored.py        (checks everything first; any mismatch -> nothing is deleted)"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); os.chdir(R)
M = [e for e in json.load(open(f"{H}/MANIFEST.json")) if os.path.lexists(e["path"])]; bad = []
for e in M:
    p = "packed/" + e["packed"]; d = e["size"] - os.path.getsize(e["path"])
    if not os.path.isfile(p) or os.path.getsize(p) != e["psize"]: bad.append(p)
    elif os.path.islink(e["path"]) or not (d == 0 or (d == 34 and e["path"].startswith("ego4d/root/egocom_audio_only/"))): bad.append(e["path"])
if bad: print("STOP, nothing deleted:", len(bad), bad[:10]); sys.exit(1)
s = sum(os.path.getsize(e["path"]) for e in M)
for e in M: os.remove(e["path"])
print("CLEANED", len(M), "files", round(s / 1e9, 1), "GB")
