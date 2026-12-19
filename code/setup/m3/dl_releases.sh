#!/bin/bash
# 2026-12-19 download EgoCom (egocom_audio_only + egocom720p, 59 parts, ~110 GB) and EasyCom (33 parts, ~71 GB)
# from their GitHub releases on huawei-modelarts3, then extract.
# 记什么: GitHub release assets come at ~0.05 MB/s through the box's proxy, so parts go through public GitHub relays
#         (gh-proxy.com: 2.5 MB/s per file, ~33 MB/s with 8 at once, tested 12-19), rotating relays on stalls, resume with -C -.
#         Every part is checked against the size in GitHub's own release list (api.github.com); a part that is longer is
#         deleted and fetched again. Nothing is extracted unless all parts of that dataset match.
#         EgoCom extracts to $R/egocom/{egocom_audio_only,egocom720p} (layout labels/common.py expects),
#         EasyCom to $R/easycom/data (avsl/easycom_prep.py). Parts are kept after extraction.
# 怎么用: (setsid nohup bash $R/code/setup/m3/dl_releases.sh > $R/dl/dl.log 2>&1 < /dev/null &)
#         progress: tail $R/dl/dl.log ; ends with DL_ALL_DONE or DL_FAIL ...
R=/home/ma-user/modelarts/user-job-dir/ego_asd; D=$R/dl; mkdir -p $D/parts $R/egocom $R/easycom/data
export http_proxy=http://proxy-notebook.modelarts.com:8083 https_proxy=http://proxy-notebook.modelarts.com:8083
NL=${NL:-8}
say() { echo "$(date +%m-%d_%H:%M:%S) $*"; }

# 1 lists from GitHub: url name size
for rel in EgoCom-Dataset/v1.0 EasyComDataset/v1.0.0; do
  for t in 1 2 3 4 5; do curl -s -m 60 https://api.github.com/repos/facebookresearch/${rel%/*}/releases/tags/${rel#*/} > $D/api_${rel%/*}.json && break; sleep 10; done
done
python3 - $D > $D/list.tsv <<'EOF'
import json, sys
D = sys.argv[1]
for repo, keep in (('EgoCom-Dataset', ('egocom_audio_only.', 'egocom720p.')), ('EasyComDataset', ('EasyComDataset.',))):
    for a in sorted(json.load(open(f'{D}/api_{repo}.json'))['assets'], key=lambda a: a['name']):
        if a['name'].startswith(keep):
            print(a['browser_download_url'], a['name'], a['size'], sep='\t')
EOF
n=$(wc -l < $D/list.tsv); say "LIST $n parts, $(awk -F'\t' '{s+=$3} END{printf "%.1f GB", s/1e9}' $D/list.tsv)"
[ "$n" = 92 ] || { say "DL_FAIL list has $n parts, expected 59 + 33"; exit 1; }

# 2 parts, NL at a time
cat > $D/get_one.sh <<'EOF'
#!/bin/bash
# get_one.sh URL NAME SIZE : fetch one part through rotating relays until its size equals SIZE
U=$1; N=$2; S=$3; F=/home/ma-user/modelarts/user-job-dir/ego_asd/dl/parts/$N
RELAYS=(https://gh-proxy.com/ https://edgeone.gh-proxy.com/ https://gh-proxy.com/ https://cdn.gh-proxy.com/ https://gh-proxy.org/ "")
for t in $(seq 0 59); do
  [ -f $F ] && [ "$(stat -c %s $F)" = "$S" ] && { echo "$(date +%H:%M:%S) OK $N $S tries=$t"; exit 0; }
  [ -f $F ] && [ "$(stat -c %s $F)" -gt "$S" ] && rm -f $F
  curl -sfL -C - --speed-limit 300000 --speed-time 60 -o $F "${RELAYS[$((t % 6))]}$U"
  head -c 15 $F 2>/dev/null | grep -aqiE "^(<!doctype|<html|<\?xml)" && rm -f $F   # a relay's error page must never become the head of a part
  sleep 3
done
echo "$(date +%H:%M:%S) FAIL $N have $(stat -c %s $F 2>/dev/null) want $S"; exit 1
EOF
say "DL_START lanes=$NL"
awk -F'\t' '{print $1, $2, $3}' $D/list.tsv | xargs -P $NL -n 3 bash $D/get_one.sh
bad=$(awk -F'\t' '{print $2, $3}' $D/list.tsv | while read f s; do [ "$(stat -c %s $D/parts/$f 2>/dev/null)" = "$s" ] || echo $f; done)
[ -z "$bad" ] && say "DL_PARTS_OK all $n sizes match GitHub" || { say "DL_FAIL parts wrong: $bad"; exit 1; }

# 3 extract (all three in parallel; gzip is single-threaded)
cd $D/parts; set -o pipefail
x() { [ -f $2/.EXTRACT_OK ] && { say "EXTRACT_OK(prev) $1"; return 0; }
  say "EXTRACT_START $1"; mkdir -p $2
  if cat $(ls $1.tar.gz.* | sort) | gzip -dc | tar -xf - -C $2; then
    echo "files=$(find $2 -type f | wc -l) $(date)" > $2/.EXTRACT_OK; say "EXTRACT_OK $1 $(du -sh $2 | cut -f1) $(cat $2/.EXTRACT_OK)"
  else say "EXTRACT_FAIL $1"; return 1; fi; }
x egocom_audio_only $R/egocom/egocom_audio_only & p1=$!
x egocom720p $R/egocom/egocom720p & p2=$!
x EasyComDataset $R/easycom/data & p3=$!
nf=0; for p in $p1 $p2 $p3; do wait $p || nf=$((nf + 1)); done
# the audio archive holds one more egocom_audio_only/ level plus a macOS ._ file; labels/common.py wants the wavs flat
d=$R/egocom/egocom_audio_only; [ -d $d/egocom_audio_only ] && { rm -f $d/egocom_audio_only/._*; mv $d/egocom_audio_only/*.wav $d/ && rmdir $d/egocom_audio_only; }
[ $nf = 0 ] && say "DL_ALL_DONE" || say "DL_FAIL extraction failed for $nf archives"
