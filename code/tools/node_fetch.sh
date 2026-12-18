#!/bin/bash
# Fetch a file from the ComputeMart node (no scp; each session returns at most ~70 KB of output).
# 怎么用: tools/node_fetch.sh <remote_path> <local_path>
# Needs ASKPASS (script printing the password) and NODE (user@host) in the environment.
set -u
R=$1; L=$2; CH=50000
ASKPASS=${ASKPASS:-/private/tmp/claude-501/-Users-aibasis/f50e3b1b-0bd2-4de7-ac9e-6391d1cd1280/scratchpad/askpass.sh}
NODE=${NODE:-lease-433@222.29.71.106}
X=/scratch/xfer/$(basename "$R").b64
run() { SSH_ASKPASS=$ASKPASS SSH_ASKPASS_REQUIRE=force ssh -p 2222 -o ConnectTimeout=20 -o ServerAliveInterval=15 \
  -o PreferredAuthentications=password,keyboard-interactive -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1 \
  "$NODE" "echo; $1" < /dev/null 2>&1 | tr -d '\r'; }
info=$(run "mkdir -p /scratch/xfer; base64 -w0 '$R' > $X; echo XFER \$(wc -c < $X) \$(md5sum < '$R' | cut -c1-32)" | grep -a '^XFER ')
n=$(echo "$info" | cut -d' ' -f2); md5=$(echo "$info" | cut -d' ' -f3)
[ -z "$n" ] && { echo "fetch: no info for $R"; exit 1; }
tmp=$(mktemp); off=0
while [ "$off" -lt "$n" ]; do
  sleep 6
  part=$(run "python3 -c \"import sys;f=open('$X');f.seek($off);print('PART:'+f.read($CH))\"" | grep -a '^PART:' | cut -c6-)
  if [ ${#part} -eq $(( n - off < CH ? n - off : CH )) ]; then printf '%s' "$part" >> "$tmp"; off=$((off + CH)); else echo "retry at $off (${#part})"; fi
done
base64 -d -i "$tmp" > "$L"; rm -f "$tmp"
[ "$(md5 -q "$L")" = "$md5" ] && echo "OK $L ($(wc -c < "$L") bytes)" || { echo "MD5 MISMATCH $L"; exit 1; }
