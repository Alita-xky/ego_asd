#!/bin/bash
# Push a local file to the ComputeMart node (no scp/stdin; command line <= ~3.5 KB; logins can be dropped
# or executed late, so every append is idempotent: it only happens when the remote size is as expected).
# 怎么用: tools/node_push.sh <local_file> <remote_path>
set -u
L=$1; R=$2; CH=3000
ASKPASS=${ASKPASS:-/private/tmp/claude-501/-Users-aibasis/f50e3b1b-0bd2-4de7-ac9e-6391d1cd1280/scratchpad/askpass.sh}
NODE=${NODE:-lease-433@222.29.71.106}
run() { SSH_ASKPASS=$ASKPASS SSH_ASKPASS_REQUIRE=force ssh -p 2222 -o ConnectTimeout=20 -o ServerAliveInterval=15 \
  -o PreferredAuthentications=password,keyboard-interactive -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1 \
  "$NODE" "echo; $1" < /dev/null 2>&1 | tr -d '\r'; }
B=$(base64 < "$L" | tr -d '\n'); N=${#B}; MD5=$(md5 -q "$L"); X=/scratch/xfer/push_$(basename "$R").b64
run "mkdir -p /scratch/xfer; : > $X; echo INIT" | grep -aq '^INIT' || { echo "push: init failed"; exit 1; }
off=0; tries=0
while [ $off -lt $N ] && [ $tries -lt 60 ]; do
  sleep 8; tries=$((tries+1))
  part=${B:$off:$CH}
  cur=$(run "[ \$(wc -c < $X) -eq $off ] && printf %s $part >> $X; echo SZ \$(wc -c < $X)" | grep -aoE '^SZ [0-9]+' | cut -d' ' -f2)
  [ -n "$cur" ] && off=$cur
done
res=$(run "base64 -d $X > '$R' && echo RES \$(md5sum < '$R' | cut -c1-32)" | grep -a '^RES ' | cut -d' ' -f2)
[ "$res" = "$MD5" ] && echo "OK $R" || { echo "PUSH MD5 MISMATCH $R ($res vs $MD5)"; exit 1; }
