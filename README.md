# PhD Thesis Code Appendices — PMU Data-Integrity Attack Detection

This repository holds the code appendices of Alvin Huseinović's PhD
dissertation, *"Countering Data Integrity Attacks in the Power Grid: An
Evaluation of Deep Learning on Real Synchrophasor Data"* (Faculty of
Electrical Engineering, University of Sarajevo, advisor Prof. Suleyman
Uludag, 2026). The dissertation's appendices describe this code and point
here rather than printing the listings in full.

Code, seeds, day lists and small derived results are included for every
script the appendices describe: attack generation, detector training and
evaluation, the data-inventory pipeline, and the additional experiments of
Chapter 5 (the multi-year archive study). The same code also underlies the
dissertation's companion article:

> A. Huseinović, H. Bisgin and S. Uludag, "What Single-Day Evaluations Miss:
> Re-Evaluating a CNN Detector of Attacks on Real PMU Data," submitted to
> *IEEE Access*, 2026.

It evaluates frame-based CNN detectors of Repeat-Last-Value (RLV) and
Mirroring (MA) data-integrity attacks on Phasor Measurement Unit (PMU) data,
using several years of a real, operating distribution-grid monitoring
infrastructure (the EPFL campus PMU network) rather than a single short
recording. This repository lets you reproduce the data-inventory statistics
and the experiments from the archive's raw files, and inspect the small
summary results and scripts that produced every number and figure in both
the dissertation and the paper.

## What is NOT in this repository

- **The raw EPFL PMU archive** (hundreds of GB of `.tar.gz` files). It is not
  ours to redistribute. See "Getting the data" below.
- **Any attacked or modified trace.** The dataset's licence (CC BY-ND 3.0) does
  not permit redistributing derivative/modified data. Attacked traces are
  never written to disk in the first place outside of a scratch run: every
  attack is generated on the fly from a recorded integer seed
  (`thesis_appendices/code/exp/attacks.py`), so anyone with the raw data and
  this code can regenerate the exact same attacked traces we used, but we do
  not ship them.
- **Trained models.** Not released in this version; they are fully
  reproducible from the seeds in a few minutes to about an hour per model on
  a single consumer GPU (see the "Implementation" discussion in the
  dissertation and the paper).
- The authors' own prior (2025) notebooks and CSVs that are discussed as a
  source of provenance findings in the dissertation (Chapter 5) and the
  paper. They are not part of the reproducible pipeline this repository
  documents.

## Getting the data

The EPFL campus PMU dataset is described in Pignati et al. (2015, IEEE ISGT)
and was, as of July 2025, available from the EPFL DESL/LCA2 data portal at
<http://nanotera-stg2.epfl.ch/>, indexed at
<https://site.ieee.org/pes-bdaps/epfl-campus-pmu-data-set-switzerland/>. If
that address has moved, search for "EPFL campus PMU data set" or contact the
EPFL Distributed Electrical Systems Laboratory (DESL). The dataset is
distributed under CC BY-ND 3.0; this repository contains no data from it.

## Repository layout

```
thesis_appendices/
  code/
    pipeline/   turns the raw archive into Parquet + a data-quality inventory (run once)
    exp/        the experiments: attack generation, training, evaluation, figures
    requirements-epfl-pmu.txt    pinned packages for code/exp (the frame-CNN experiments)
    requirements-alvin-tf.txt    pinned packages for the E12/E12t comparison only (TensorFlow)
  experiments/
    day_lists.json, DAY_LISTS.md   the fixed lists of days used by each experiment
  data_inventory/
    DATA_REPORT.md + CSVs + figures   per-day/per-PMU coverage, anomalies, configuration eras
  results/
    E*/                 small CSV/MD/log summaries and figures for each experiment (no raw data)
    data_quality/        the voltage-offset correction (Section III of the paper)
```

Everything below lives under `thesis_appendices/`. The "Script reference" and
"Paper experiment → script → results" tables give paths relative to
`thesis_appendices/code/` (e.g. `exp/epfl_data.py` means
`thesis_appendices/code/exp/epfl_data.py`); everywhere else, paths are given
relative to `thesis_appendices/` itself.

## Environment

Two virtual environments were used, pinned in `thesis_appendices/code/requirements-*.txt`:

- **`epfl-pmu`** (Python 3.14, PyTorch 2.15 with CUDA, Keras 3, scikit-learn)
  runs everything in `thesis_appendices/code/exp/` except E12/E12t. Keras runs on the PyTorch
  backend because TensorFlow has no Python 3.14 build:
  `export KERAS_BACKEND=torch`.
- **`alvin-tf`** (Python 3.11, TensorFlow 2.15.1) runs only
  `run_e12_alvin_code.sh` / `run_e12t_alvin_code_torch.sh`, which replay the
  originally published Appendix-A code as close to unmodified as possible.
- `thesis_appendices/code/pipeline/` (pass 1 and the frequency-event pass) needs only pandas and
  pyarrow and was run with the system Python, not a project venv.

No script prompts for input; every random choice (attack placement, the
training-hour subset, weight initialization) comes from an integer seed
passed on the command line or recorded in `thesis_appendices/experiments/day_lists.json`.

### Environment variables

No script has a machine-specific default any more. Set these to point at your
own copies of the processed data and experiment outputs (defaults shown are
simply the strings used while developing this code — they do not exist on
your machine unless you choose them):

| Variable | Used for | Example |
|---|---|---|
| `EPFL_RAW` | the raw archive, input to `pipeline/epfl_pass1.py` | `/data/EPFL-PMU/raw` |
| `EPFL_ROOT` | base directory for pass-1/pass-2 pipeline output | `/data/EPFL-PMU` |
| `EPFL_PROCESSED` | processed Parquet files (`$EPFL_ROOT/processed`) | `/data/EPFL-PMU/processed` |
| `EPFL_META` | pass-1/pass-2 metadata (`$EPFL_ROOT/meta`) | `/data/EPFL-PMU/meta` |
| `EPFL_FREQ_EVENTS` | the pass-2 frequency-events Parquet file | `$EPFL_META/pass2/freq_events.parquet` |
| `EPFL_EXPERIMENTS` | base directory for models/scores of most experiments | `/data/EPFL-PMU/experiments` |
| `EPFL_E1_BIG`, `EPFL_E1_SCORES`, `EPFL_E1_MODELS`, `EPFL_E1_RANDHOURS_BIG`, `EPFL_E3E7E8`, `EPFL_E3E7_BASELINES_BIG`, `EPFL_E6_BIG`, `EPFL_E7_C5_SCORES` | per-experiment model/score subfolders, normally under `$EPFL_EXPERIMENTS` | `$EPFL_EXPERIMENTS/E1` |
| `EPFL_ALVIN_CSV` | the 15 March 2019 per-PMU CSVs in the author's original format, input to E12/E12/E13 comparisons | `/data/EPFL-PMU/alvin_published/csv/2019-MAR-15` |
| `EPFL_ALVIN_CSV_BASE` | working directory for the E12/E12t replay runs | `/data/EPFL-PMU/alvin_published` |
| `EPFL_RAW_HOURLY_DIR` | raw, per-hour EPFL text files for 15 March 2019, input to `ConcatenatePMUdata.py` | `/data/EPFL-raw/2019/Mar/15` |

Each variable has a documented fallback in its script if unset, so you can
also just edit the one line at the top of the script instead.

## Reproducing, in order

1. **Pipeline** (`thesis_appendices/code/pipeline/`): `epfl_pass1.py --src "$EPFL_RAW" --out
   "$EPFL_ROOT"` streams every raw archive into one Parquet file per PMU per
   day plus per-file statistics (restartable; finished archives are
   skipped). `epfl_freq_events.py` then classifies frequency excursions as a
   sensor fault, a network transient (seen by ≥ 3 PMUs within 40 ms) or an
   isolated spike. `epfl_report.py` writes the `thesis_appendices/data_inventory/` report, CSVs
   and figures from the pass-1/pass-2 metadata.
2. **Day lists** (`thesis_appendices/code/exp/day_lists.py`): builds the fixed, non-random day
   lists for every experiment from `thesis_appendices/data_inventory/`, writing
   `thesis_appendices/experiments/day_lists.json` and `DAY_LISTS.md`.
3. **Experiments** (`thesis_appendices/code/exp/`): see the table below. Each experiment's
   driver script writes its results under `thesis_appendices/results/<experiment>/`.

## Script reference

| Script | Purpose |
|---|---|
| `pipeline/epfl_pass1.py` | Pass 1: raw archive → per-PMU-per-day Parquet + data-quality statistics. |
| `pipeline/epfl_freq_events.py` | Pass 2: classifies frequency excursions as sensor fault / network transient / isolated spike. |
| `pipeline/epfl_report.py` | Builds the `thesis_appendices/data_inventory/` report, CSVs and figures. |
| `pipeline/supervise.sh`, `rerun_fix.sh`, `run_finalize.sh` | Watchdog / restart / finalize wrappers around pass 1 (not required; pass 1 can be run directly). |
| `exp/epfl_data.py` | Core data loader: aligns a day's PMU streams on the 20 ms grid; also rebuilds a day the way the original CSV pipeline did, for comparison. |
| `exp/attacks.py` | Seeded RLV, Mirroring and replay attack generators. |
| `exp/day_lists.py` | Builds the fixed day lists used by every experiment. |
| `exp/run_e1.py` / `run_e1.sh` | **E1**: reproduces the earlier single-day (15 March 2019) results with 10 seeds. Also runs **E14** with `--val hour` (validation = the last training hour instead of a random 20 % of frames). |
| `exp/run_e1_randhours.sh` | **E1b**: as E1, but with 6 random training hours instead of hours 0–6. |
| `exp/e13_compare.py` | **E11–E13**: isolates what produced the originally reported RLV true-negative rates (construction of the original CSVs, choice among untracked networks). |
| `exp/table42_provenance.py`, `exp/icat_balkancom_provenance.py` | Provenance analysis of the earlier thesis/ICAT/BalkanCom results against the authors' own run logs and notebooks. |
| `exp/run_baselines.py` / `run_baselines_e2.sh` | **E2**: gradient-boosted-tree and rule-based baselines across the attack-density grid. `--features` selects the input channels (E9: drop latency). |
| `exp/run_crossday.py` | **E3/E7/E8**: cross-day decay, false alarms on attack-free days, and unseen-replay detection. |
| `exp/run_crossday_baselines.py` | **E3/E7 extended**: the gradient-boosted trees and rule-based baselines of `run_baselines.py`, trained and tested across the same cross-day protocol as `run_crossday.py`, so the baselines' decay (or lack of it) is compared on equal footing with the CNNs. |
| `exp/summarize_review_runs.py` | Produces every number added in response to the pre-submission review (E9 extended, E14, E3/E7 baselines) from the raw run outputs; writes `thesis_appendices/results/review_2026-11-30/`. |
| `exp/e3_operating_range.py` | E3 follow-up: false-alarm rate vs. how far a test day's operating point is from training. |
| `exp/run_perpmu.py` | **E6**: per-PMU models and transfer across network configurations. |
| `exp/e7_c5_pmu6.py` | E7 follow-up on configuration C5: false alarms vs. PMU 6's signal change. |
| `exp/e10_compare.py` | **E10**: whether holding the "dead" (non-measuring) voltage channels constant removes the RLV false alarms. |
| `exp/ConcatenatePMUdata.py` | Prerequisite for E12/E12t: converts the raw, per-hour EPFL text files for 15 March 2019 into one per-PMU CSV (`2019-MAR-15/PMUID*.csv`), the input format the original Appendix A scripts expect. Fully interactive (prompts for every path) — set `EPFL_RAW_HOURLY_DIR` or let it prompt. |
| `exp/scripts/RepeatLastValueCreate.py`, `RLVTrainTest.py` | The original, unmodified Appendix A attack-generation and training scripts (interactive; see `chap:code` in the thesis) that `run_e12_alvin_code.sh` / `run_e12t_alvin_code_torch.sh` replay as closely as possible to how they were originally run. |
| `exp/run_e12_alvin_code.sh`, `run_e12t_alvin_code_torch.sh` | **E12/E12t**: replays the originally published Appendix-A code (TensorFlow, then PyTorch) as close to unmodified as possible. Run `ConcatenatePMUdata.py` first to produce the per-PMU CSVs these scripts consume. |
| `exp/tfshim/tensorflow.py` | Minimal `tensorflow` stand-in (only `tf.constant`) so the original TensorFlow training script runs unchanged on Keras 3 with the PyTorch backend for E12t; put on `PYTHONPATH` by `run_e12t_alvin_code_torch.sh`. |
| `exp/voltage_offsets.py` | Measures the fixed voltage/angle offsets between the PMUs (Section III, data-quality correction). |
| `exp/phase_check.py` | Checks whether each PMU's three "voltage" channels actually measure a phase voltage. |
| `exp/latency_scan.py` | Reporting-latency drift over the archive (used for the clock-drift discussion). |
| `exp/bench_inference.py` | Measures per-frame CNN inference time (paper's Implementation paragraph). |
| `exp/summarize_e1.py`, `make_e1_figures.py`, `make_e1b_figures.py`, `make_e3_figures.py`, `make_figures.py` | Summarize run logs into the tables and figures used in the paper and thesis. |

## Paper experiment → script → results

| Paper ID | Question | Script | Results folder |
|---|---|---|---|
| E1 | Does the seeded pipeline reproduce the earlier single-day results? | `run_e1.py` / `run_e1.sh` | `thesis_appendices/results/E1/` |
| E1b | Do the training hours explain the differences from E1? | `run_e1_randhours.sh` | `thesis_appendices/results/E1_randhours/` |
| E1c | Does the construction of the earlier CSV files explain them? | `e13_compare.py` | `thesis_appendices/results/E1c/` |
| E2 | How does the CNN compare with baselines across densities? | `run_baselines.py`, `run_baselines_e2.sh` | `thesis_appendices/results/E2/`, `thesis_appendices/results/E2_baselines/` |
| E3 | How fast does performance decay over days? | `run_crossday.py`, `run_crossday_baselines.py`, `e3_operating_range.py` | `thesis_appendices/results/E3E7E8/`, `thesis_appendices/results/E3E7_baselines/` |
| E7 | How many false alarms on real, attack-free days, and why? | `run_crossday.py`, `run_crossday_baselines.py`, `e7_c5_pmu6.py` | `thesis_appendices/results/E3E7E8/`, `thesis_appendices/results/E3E7_baselines/`, `thesis_appendices/results/E7_B4/`, `thesis_appendices/results/E7_B4_transients/`, `thesis_appendices/results/E7_B5_transients/`, `thesis_appendices/results/E7_C5/` |
| E9 | Does dropping the latency channel change the comparison with the baselines? | `run_e1.py --features`, `run_baselines.py --features` | `thesis_appendices/results/E9_nolat_input_E2/`, `thesis_appendices/results/E2_baselines_nolat/` |
| E10 | Do the dead voltage channels cause the RLV false alarms? | `e10_compare.py` | `thesis_appendices/results/E10_deadch/` |
| E13 | What produced the earlier RLV true negative rates? | `e13_compare.py`, `table42_provenance.py`, `icat_balkancom_provenance.py` | `thesis_appendices/results/E11_procedures/`, `thesis_appendices/results/E12_alvin_code/`, `thesis_appendices/results/E12t_alvin_code_torch/` |
| E14 | Does validating on one whole training hour instead of a random 20 % of frames change the result (leakage check)? | `run_e1.py --val hour` | `thesis_appendices/results/E1b_valhour/` |

Experiments E4, E5, E6, E8 and the voltage/phase data-quality checks extend
this analysis in the dissertation (Chapter 5) beyond what the paper itself
reports; their results are in the correspondingly named `thesis_appendices/results/` folders,
produced by `run_crossday.py` (E4), `run_perpmu.py` (E6) and
`voltage_offsets.py` / `phase_check.py` (data quality).

## Licence

- **Code** in this repository: MIT (see `LICENSE`).
- **Data**: no data is included. The EPFL PMU dataset itself is distributed
  under CC BY-ND 3.0 by its original authors and is not redistributed here
  in any form, raw or attacked.

## Citation

See `CITATION.cff`. If you use this code, please cite the dissertation (the
preferred citation) and, where relevant, the companion paper above.

## Contact

Alvin Huseinović — ahuseinovic@etf.unsa.ba
