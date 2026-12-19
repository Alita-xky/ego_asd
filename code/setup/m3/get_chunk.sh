#!/bin/bash
# get_chunk.sh URL NAME K START END : fetch bytes START..END of one part with an explicit Range (no append-resume)
U=$1; N=$2; K=$3; A=$4; B=$5; F=/home/ma-user/modelarts/user-job-dir/ego_asd/dl/redo/chunks/$N.$K; W=$((B - A + 1))
RELAYS=(https://gh-proxy.com/ https://edgeone.gh-proxy.com/ https://cdn.gh-proxy.com/ https://gh-proxy.org/)
for t in $(seq 0 39); do
  [ -f $F ] && [ "$(stat -c %s $F)" = "$W" ] && { echo "$(date +%H:%M:%S) CHUNK_OK $N $K tries=$t"; exit 0; }
  rm -f $F; curl -sfL -r $A-$B --speed-limit 300000 --speed-time 60 -o $F "${RELAYS[$((t % 4))]}$U"; sleep 2
done
echo "$(date +%H:%M:%S) CHUNK_FAIL $N $K"; exit 1
