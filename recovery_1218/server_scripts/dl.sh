# 12-16 v2: EasyCom 33 parts, resume-capable (curl -C -), two mirrors alternating per retry, 4 lanes;
# one line per part "HH:MM file size want size" (after_dl.sh checks them), then DL_DONE
cd /home/ma-user/modelarts/user-job-dir/ego_asd/easycom/parts_1216
G=https://github.com/facebookresearch/EasyComDataset/releases/download/v1.0.0
MIR=(https://gh-proxy.com https://gh-proxy.org)
lane() { for i in $(seq 1 33); do [ $((i % 4)) = $1 ] || continue; f=EasyComDataset.tar.gz.0$(printf %02d $i)
  want=""
  for t in $(seq 1 60); do
    [ -n "$want" ] || want=$(curl -sIL -m 30 $G/$f | grep -i "^content-length" | tail -n 1 | tr -dc 0-9)
    [ -n "$want" ] && [ -f $f ] && [ "$(stat -c %s $f)" = "$want" ] && break
    [ -n "$want" ] && [ -f $f ] && [ "$(stat -c %s $f)" -gt "$want" ] && rm -f $f
    U=${MIR[$((t % 2))]}; curl -sL -C - --speed-limit 50000 --speed-time 120 -o $f $U/$G/$f; sleep 5
  done
  echo "$(date +%H:%M) $f $(stat -c %s $f 2>/dev/null) want $want"; done; }
lane 0 & lane 1 & lane 2 & lane 3 & wait
echo DL_DONE
