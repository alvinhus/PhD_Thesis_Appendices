#!/bin/bash
# E2 baselines on the three E2 days (CPU only). Detached: setsid nohup bash run_baselines_e2.sh &
P="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$P/../.." && pwd)/results/E2_baselines"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
for d in 2019-03-15 2019-03-17 2019-03-18; do
  nice -n 10 $HOME/.venvs/epfl-pmu/bin/python "$P/run_baselines.py" --date $d --seeds 0-2 \
      --noa 9000,15000,24000 --res "$R" >> "$R.stdout.txt" 2>&1
done
date '+%F %T' > "$R/DONE"
notify-send "E2 baselines finished" "IEEE access 2027/results/E2_baselines/baseline_runs.csv"
