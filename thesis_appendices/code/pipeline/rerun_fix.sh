#!/bin/bash
# One-off re-run (2026-11-22) after two pass-1 fixes: SOC = 0 frames are no longer valid
# timestamps, and Jupyter checkpoint copies inside archives are skipped. Only the archives
# whose markers were moved to superseded/ are pending. Then frequency events and the report.
# Runs detached: setsid nohup bash rerun_fix.sh &
OUT=${EPFL_ROOT:-/mnt/16TB/EPFL-PMU}
SRC="${EPFL_RAW:-/mnt/4TB/University of Michigan Dropbox/Suleyman Uludag/AH-Dataset}"
P="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$P/../.." && pwd)/data_inventory"
LOG=$OUT/meta/logs/rerun_fix.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }

log "re-run started"
rm -f $OUT/meta/RERUN_DONE
nice -n 10 ionice -c2 -n7 python3 -I "$P/epfl_pass1.py" --src "$SRC" --out $OUT --workers 4 --stall-s 5400 >> $LOG 2>&1
log "pass 1 exited ($?)"
if [ -f "$P/epfl_freq_events.py" ]; then
  nice -n 10 python3 -I "$P/epfl_freq_events.py" --out $OUT >> $LOG 2>&1
  log "frequency events exited ($?)"
fi
python3 -I "$P/epfl_report.py" --meta $OUT/meta --report "$R" >> $LOG 2>&1
log "report exited ($?)"
date '+%F %T' > $OUT/meta/RERUN_DONE
notify-send "EPFL PMU re-run finished" "Report refreshed: IEEE access 2027/data_inventory/DATA_REPORT.md" 2>> $LOG
