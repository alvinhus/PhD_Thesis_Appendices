#!/bin/bash
# Detached E1 run: setsid nohup bash run_e1.sh > /dev/null 2>&1 < /dev/null &
# Resumable: finished (attack, seed) blocks have markers in $BIG/done and are skipped.
P="$(cd "$(dirname "$0")" && pwd)"
BIG=${EPFL_E1_BIG:-/mnt/16TB/EPFL-PMU/experiments/E1}
mkdir -p $BIG
export KERAS_BACKEND=torch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3; do  # a crash resumes at the first unfinished (attack, seed) block
  nice -n 5 $HOME/.venvs/epfl-pmu/bin/python "$P/run_e1.py" --seeds 0-9 >> $BIG/stdout.txt 2>&1
  rc=$?
  [ $rc -eq 0 ] && break
  echo "$(date '+%F %T') attempt $attempt exited with $rc" >> $BIG/log.txt
  sleep 60
done
date '+%F %T' > $BIG/E1_EXIT_$rc
if [ $rc -eq 0 ]; then
  notify-send -u critical "E1 reproduction finished" "Results: IEEE access 2027/results/E1/runs.csv"
else
  notify-send -u critical "E1 reproduction stopped with an error" "See $BIG/stdout.txt"
fi
