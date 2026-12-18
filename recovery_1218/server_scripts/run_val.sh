. $R/zhao_env.sh >/dev/null 2>&1; cd $R/code; export AVSL_LAGS=66
S1=$R/s1x/C1_s1; O=$R/ident/C1_val
for cfg in "V_fb1:--fallback 1" "V_fb0:--fallback 0" "V_fb1_nv:--fallback 1 --voice_rows 0" "V_fb0_nv:--fallback 0 --voice_rows 0"; do n=${cfg%%:*}; f=${cfg#*:}
  python3 -m avsl.memory --srcs egocom --split val --s1 $S1 --idx $S1/idx --proj $R/ident/proj1/proj.pt --out $O --name $n $f 2>&1 | grep "^MEMORY egocom {" | sed "s/^/$n /" >> $O/val.log
done
echo VAL_DONE >> $O/val.log
