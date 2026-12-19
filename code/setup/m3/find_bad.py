# find_bad.py PARTS... : stream the parts as one gzip, print which part holds the first corrupt byte
import sys, zlib, os
parts = sys.argv[1:]; d = zlib.decompressobj(31); off = 0
for i, p in enumerate(parts):
    with open(p, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b: break
            try:
                d.decompress(b)
                while d.unused_data:   # next gzip member
                    u = d.unused_data; d = zlib.decompressobj(31); d.decompress(u)
            except zlib.error as e:
                print("BAD", os.path.basename(p), "chunk_at", off, "part_start", sum(os.path.getsize(x) for x in parts[:i]), e, flush=True); sys.exit(1)
            off += len(b)
    print("ok", os.path.basename(p), flush=True)
print("ALL_OK")
