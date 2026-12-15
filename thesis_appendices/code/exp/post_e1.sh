#!/bin/bash
# Waits for E1 to finish, then builds its summary, figures and table rows and rebuilds the thesis PDF.
P="$(cd "$(dirname "$0")" && pwd)"
B=${EPFL_E1_BIG:-/mnt/16TB/EPFL-PMU/experiments/E1}
L=$B/post_e1.log
until ls $B/E1_EXIT_* >/dev/null 2>&1; do sleep 120; done
{ date; /usr/bin/python3 -I "$P/summarize_e1.py"; /usr/bin/python3 -I "$P/make_e1_figures.py"; } >> $L 2>&1
cd "$P/../../../LatestUpdatedPHDNovember/Source" && { pdflatex -interaction=nonstopmode thesis.tex; bibtex thesis; pdflatex -interaction=nonstopmode thesis.tex; pdflatex -interaction=nonstopmode thesis.tex; } > /dev/null 2>&1
date >> $L; notify-send "E1 summary and figures ready" "IEEE access 2027/results/E1/E1_SUMMARY.md" 2>> $L
