#!/bin/bash
# Runs detached next to epfl_pass1.py.
#  - every 30 min: regenerate the interim report
#  - when Dropbox has finished syncing AH-Dataset and every archive is processed: stop pass 1
#  - re-run archives processed by the earlier code version (no header_blocks column)
#  - write the final report, send a desktop notification, write meta/ALL_DONE
OUT=${EPFL_ROOT:-/mnt/16TB/EPFL-PMU}
SRC="${EPFL_RAW:-/mnt/4TB/University of Michigan Dropbox/Suleyman Uludag/AH-Dataset}"
P="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$P/../.." && pwd)/data_inventory"
LOG=$OUT/meta/logs/finalize.log

report() { python3 -I "$P/epfl_report.py" --meta $OUT/meta --report "$R" >> $LOG 2>&1; }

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

echo "$(date '+%F %T') finalize waiter started" >> $LOG
while pgrep -f "epfl_pass1[.]py" > /dev/null; do
  report
  if timeout 30 dropbox filestatus "$SRC" 2>/dev/null | grep -q "up to date" && [ "$(pending)" = "0" ]; then
    echo "$(date '+%F %T') sync complete and nothing pending: stopping pass 1" >> $LOG
    touch $OUT/STOP
  fi
  sleep 1800
done
rm -f $OUT/STOP

python3 -I - "$OUT" >> $LOG 2>&1 <<'EOF'
import glob, os, sys
import pyarrow.parquet as pq
out = sys.argv[1]; n = 0
for f in glob.glob(os.path.join(out, "meta", "members", "*.parquet")):
    if "header_blocks" not in pq.read_schema(f).names:
        mk = os.path.join(out, "meta", "archives", os.path.basename(f)[:-8] + ".json")
        if os.path.exists(mk):
            os.remove(mk); n += 1
print("markers removed for re-run:", n)
EOF
echo "$(date '+%F %T') re-running older archives" >> $LOG
nice -n 10 ionice -c2 -n7 python3 -I "$P/epfl_pass1.py" --src "$SRC" --out $OUT --workers 4 >> $LOG 2>&1
report
N=$(( $(wc -l < "$R/day_summary.csv") - 1 ))
notify-send -u critical "EPFL PMU data processing finished" \
  "Report ready: IEEE access 2027/data_inventory/DATA_REPORT.md ($N days)" 2>> $LOG
date '+%F %T' > $OUT/meta/ALL_DONE
echo "$(date '+%F %T') all done" >> $LOG
