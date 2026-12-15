#!/bin/bash
# Supervisor for pass 1. Runs detached (setsid nohup), independent of any chat or editor.
#  - every 5 min: is pass 1 alive and making progress?
#      alive but no archive finished for STALL_MIN minutes -> kill it (whole session) and restart
#      not running and archives still pending              -> start it
#  - every 30 min: regenerate the interim report
#  - nothing pending and pass 1 finished -> final report, desktop notification, meta/ALL_DONE
#  - too many restarts or past the deadline -> "needs attention" notification, stop
OUT=${EPFL_ROOT:-/mnt/16TB/EPFL-PMU}
SRC="${EPFL_RAW:-/mnt/4TB/University of Michigan Dropbox/Suleyman Uludag/AH-Dataset}"
P="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$P/../.." && pwd)/data_inventory"
LOG=$OUT/meta/logs/supervisor.log
STALL_MIN=90
MAX_RESTARTS=6
DEADLINE=$(date -d 'tomorrow 02:00' +%s)

log() { echo "$(date '+%F %T') $*" >> $LOG; }
report() { python3 -I "$P/epfl_report.py" --meta $OUT/meta --report "$R" >> $LOG 2>&1; }
main_pids() { pgrep -f "python3 -I .*epfl_pass1[.]py --src"; }

pending() {
python3 -I - "$SRC" "$OUT" <<'EOF'
import os, re, sys
src, out = sys.argv[1], sys.argv[2]
n = 0
for dp, dn, fn in os.walk(src):
    for f in fn:
        if f.endswith((".tar.gz", ".tgz")):
            rel = os.path.relpath(os.path.join(dp, f), src)
            tag = re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_")
            if not os.path.exists(os.path.join(out, "meta", "archives", tag + ".json")):
                n += 1
print(n)
EOF
}

kill_pass1() {
  for m in $(main_pids); do pkill -TERM -s "$m"; done
  sleep 20
  for m in $(main_pids); do pkill -KILL -s "$m"; done
}

start_pass1() {
  rm -f $OUT/STOP
  setsid nohup nice -n 10 ionice -c2 -n7 python3 -I "$P/epfl_pass1.py" --src "$SRC" --out $OUT \
    --workers 4 --loop --poll 600 --max-hours 36 >> $OUT/meta/logs/nohup.out 2>&1 < /dev/null &
}

alert() { notify-send -u critical "EPFL PMU processing needs attention" "$1 (log: $LOG)" 2>> $LOG; log "ALERT: $1"; }

log "supervisor started (pid $$), stall limit ${STALL_MIN} min, deadline $(date -d @$DEADLINE '+%F %T')"
restarts=0; tick=0
while true; do
  now=$(date +%s)
  if [ $now -gt $DEADLINE ]; then alert "not finished by the deadline"; exit 1; fi
  if [ -n "$(main_pids)" ]; then
    last=$(stat -c %Y $OUT/meta/progress.json 2>/dev/null || echo $now)
    age=$(( now - last ))
    if [ $age -gt $(( STALL_MIN * 60 )) ]; then
      restarts=$((restarts + 1))
      log "no archive finished for $((age / 60)) min: restarting pass 1 (restart $restarts)"
      kill_pass1
      [ $restarts -gt $MAX_RESTARTS ] && { alert "pass 1 keeps stalling"; exit 1; }
      start_pass1; sleep 120
    fi
  else
    n=$(pending)
    if [ "$n" = "0" ]; then break; fi
    restarts=$((restarts + 1))
    [ $restarts -gt $MAX_RESTARTS ] && { alert "pass 1 keeps stopping with $n archives left"; exit 1; }
    log "pass 1 not running and $n archives pending: starting it (restart $restarts)"
    start_pass1; sleep 120
  fi
  [ $((tick % 6)) -eq 0 ] && report
  tick=$((tick + 1))
  sleep 300
done

log "all archives processed: writing the final report"
report
N=$(( $(wc -l < "$R/day_summary.csv") - 1 ))
BAD=$(python3 -I -c "
import glob, json
print(sum(json.load(open(f)).get('status') not in ('ok', 'empty') for f in glob.glob('$OUT/meta/archives/*.json')))")
notify-send -u critical "EPFL PMU data processing finished" \
  "Report: IEEE access 2027/data_inventory/DATA_REPORT.md ($N days; $BAD archives not ok)" 2>> $LOG
date '+%F %T' > $OUT/meta/ALL_DONE
log "all done: $N days, $BAD archives not ok"
