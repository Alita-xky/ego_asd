#!/bin/bash
# 12-20 m3: start the eval chain for each stream run as soon as its training ends.
# usage: m3_after_train.sh <name>:<NP>:<eval card> ...   (default: C2:30:2 C2_np15:15:3, the 12-20 pair)
# lines "after_train:" in $R/pipeline.log
R=/home/ma-user/modelarts/user-job-dir/ego_asd; L=$R/pipeline.log; S=$R/recovery_1218/server_scripts
say() { echo "$(date +%m-%d_%H:%M) after_train: $*" >> $L; }
one() {  # name NP card
  local n=$1 np=$2 card=$3
  while pgrep -f "avsl.stream --mode train --out $R/percep/$n " > /dev/null; do sleep 120; done
  if [ ! -f $R/percep/$n/test.json ]; then say "$n training gone but no test.json: stop"; return 1; fi
  say "$n training done ($(grep -o '"ckpt": "[^"]*"' $R/percep/$n/test.json)); eval on card $card"
  bash $S/clean_C2_eval.sh $card $n $np > $R/percep/$n/eval_chain.log 2>&1
  say "$n eval end rc=$? $(grep "$n EVAL_DONE\|$n FAIL" $R/percep/clean_chain.log | tail -1)"
}
[ $# -gt 0 ] || set -- C2:30:2 C2_np15:15:3
say "start $*"
for spec in "$@"; do IFS=: read -r n np card <<< "$spec"; one $n $np $card & done
wait
say end
