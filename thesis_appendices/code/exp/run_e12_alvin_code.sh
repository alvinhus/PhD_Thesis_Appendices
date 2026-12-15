#!/bin/bash
# E12 (24-25 Nov 2026): Alvin's published Appendix A pipeline, run as is on the raw 15 March 2019 files
# (byte-identical to his server copy): ConcatenatePMUdata.py (paths only changed) -> RepeatLastValueCreate.py
# (min = max = 50 rows, NOA 9000/15000/24000; answers fed on stdin) -> RLVTrainTest.py on TensorFlow 2.15.1 /
# Keras 2 (env ~/.venvs/alvin-tf). His code fixes no seed, so each repetition differs. Attacked files are
# written only to the local 16 TB disk and deleted after each run (CC BY-ND: never redistributed).
# Two loops: generation (CPU) runs ahead; training waits for queue 9 to free the GPU.
W=${EPFL_ALVIN_CSV_BASE:-/mnt/16TB/EPFL-PMU/alvin_published}
SCRIPTS="$(cd "$(dirname "$0")/scripts" && pwd)"
RES="$(cd "$(dirname "$0")/../.." && pwd)/results/E12_alvin_code"
PY=$HOME/.venvs/alvin-tf/bin/python
C=$W/csv/2019-MAR-15
LOG=$W/e12.log
# Attempt 1 ran out of GPU memory at the published batch size of 512 (10 GB card shared with the desktop);
# the thesis runs used a CPU server, so training runs on the CPU (batch 512 unchanged).
export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2
echo "$(date '+%F %T') E12 started (reps ${REPS:-1 2 3})" >> $LOG
while [ ! -f $C/PMUID10.csv ] || pgrep -f "ConcatenatePMUdata.py" > /dev/null; do sleep 30; done
echo "$(date '+%F %T') per-PMU CSVs ready" >> $LOG
gen() {
  for rep in ${REPS:-1 2 3}; do for noa in ${NOAS:-9000 15000 24000}; do
    d=$W/runs/n${noa}_r${rep}; mkdir -p $d
    [ -f $d/READY ] && continue
    echo "$(date '+%F %T') generate $noa r$rep" >> $LOG
    printf '%s\n' "$C/PMUID01.csv" 24 50 50 $noa "$d/PMUID01_attacked.csv" \
      "$C/PMUID02.csv" "$C/PMUID03.csv" "$C/PMUID04.csv" "$C/PMUID05.csv" "$C/PMUID06.csv" "$C/PMUID10.csv" \
      "$d/PMUID01_attacked.csv" "$d/merged.csv" | (cd $d && $PY $SCRIPTS/RepeatLastValueCreate.py > gen.log 2>&1) \
      && rm -f $d/PMUID01_attacked.csv && touch $d/READY || echo "$(date '+%F %T') generate $noa r$rep FAILED" >> $LOG
  done; done
}
train() {
  echo "$(date '+%F %T') training starts (CPU)" >> $LOG
  for rep in ${REPS:-1 2 3}; do for noa in ${NOAS:-9000 15000 24000}; do
    d=$W/runs/n${noa}_r${rep}
    [ -f $d/DONE ] && continue
    while [ ! -f $d/READY ]; do sleep 30; done
    echo "$(date '+%F %T') train $noa r$rep" >> $LOG
    (cd $d && echo "$d/merged.csv" | $PY $SCRIPTS/RLVTrainTest.py > train.log 2>&1)
    line=$(grep -a 'TPR = ' $d/train.log | tail -1)
    acc=$(grep -a '^Accuracy' $d/train.log | tail -1 | awk '{print $2}')
    ep=$(grep -a -c '^Epoch [0-9]*/50' $d/train.log)
    grep -a -A2 '^\[\[' $d/train.log | head -3 > $d/confusion.txt
    cp $d/train.log "$RES/train_n${noa}_r${rep}.log"
    if [ -n "$line" ]; then
      echo "$noa,$rep,$acc,$ep,\"$line\"" >> "$RES/raw_lines.csv"
      rm -f $d/merged.csv; touch $d/DONE
    else
      echo "$(date '+%F %T') train $noa r$rep FAILED (merged file kept)" >> $LOG
      continue
    fi
    echo "$(date '+%F %T') done $noa r$rep: $line" >> $LOG
  done; done
  echo "$(date '+%F %T') E12 finished" >> $LOG
  notify-send -u critical "E12 finished (Alvin's published code)" "Results: IEEE access 2027/results/E12_alvin_code" 2>> $LOG
}
gen &
train
wait
