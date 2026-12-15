#!/bin/bash
# E1 variant: train on a seeded random 6 of the 24 hours instead of UTC 0-6. Tests whether the
# thesis' high TNR comes from a non-chronological hour order in its CSVs (on 15 Mar 2019, PMU1
# phase-B voltage rises by up to 10 SD of the night values during the day).
# Waits for the main E1 run to finish (the GPU has room for one run), then runs detached:
#   setsid nohup bash run_e1_randhours.sh > /dev/null 2>&1 < /dev/null &
P="$(cd "$(dirname "$0")" && pwd)"
MAIN=${EPFL_E1_BIG:-/mnt/16TB/EPFL-PMU/experiments/E1}
BIG=${EPFL_E1_RANDHOURS_BIG:-/mnt/16TB/EPFL-PMU/experiments/E1_randhours}
RES="$P/../../results/E1_randhours"
mkdir -p $BIG
until ls $MAIN/E1_EXIT_* > /dev/null 2>&1; do sleep 60; done
export KERAS_BACKEND=torch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3; do
  nice -n 5 $HOME/.venvs/epfl-pmu/bin/python "$P/run_e1.py" --seeds 0-9 --hours random \
    --res "$RES" --big $BIG >> $BIG/stdout.txt 2>&1
  rc=$?
  [ $rc -eq 0 ] && break
  echo "$(date '+%F %T') attempt $attempt exited with $rc" >> $BIG/log.txt
  sleep 60
done
date '+%F %T' > $BIG/E1_EXIT_$rc
notify-send -u critical "E1 random-hours variant finished (exit $rc)" "Results: IEEE access 2027/results/E1_randhours/runs.csv"
