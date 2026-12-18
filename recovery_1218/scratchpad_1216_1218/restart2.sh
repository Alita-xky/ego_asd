cd /home/ma-user/modelarts/user-job-dir/ego_asd/easycom/parts_1216
pkill -f "bash ./d[l].sh"; pkill -f "speed-limi[t] 500000"; sleep 3
echo "old lanes left: $(pgrep -af "speed-limi[t] 500000" | wc -l)"
nohup setsid bash ./dl.sh > dl.log 2>&1 < /dev/null &
sleep 45; ls -l --block-size=M . | grep tar; echo "new lanes: $(pgrep -af "speed-limi[t] 50000 " | wc -l)"; cat dl.log
