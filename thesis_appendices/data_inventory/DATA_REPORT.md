# EPFL PMU archive: data inventory report

Generated 2026-11-22 22:15 from pass-1 metadata in `$EPFL_META` (see the top-level README). Regenerated automatically; numbers change while processing is still running.

**Processed so far:** 507 archives (504 ok), 611 days with PMU data, 552 days where every PMU present has at least 99% of a full day.

Dates of 2014 (layout A) files are local Swiss dates from the file names; later layouts use UTC.


## Network configurations over time

`config` = file layout (A Aug-Oct 2014, B Oct 2014-2016, C 2018-2019) and the PMU IDs present.


| config | first | last | days | full_days |
|---|---|---|---|---|
| A:2,3,4,5,6 | 2014-08-04 | 2014-10-03 | 61 | 59 |
| AB:2,3,4,5,6 | 2014-10-04 | 2014-10-04 | 1 | 0 |
| B:2,3,4,5,6 | 2014-10-05 | 2015-08-31 | 251 | 238 |
| B:2,3,4,5 | 2015-10-01 | 2016-06-13 | 240 | 213 |
| C:2,3,4,5,6 | 2018-07-31 | 2018-09-11 | 18 | 13 |
| C:1,2,3,4,5,6,10 | 2019-03-14 | 2019-04-29 | 40 | 29 |


## Months

| month | days | full_days | compl_mean | pmu_frozen_1s_runs | gaps | gps_unlocked |
|---|---|---|---|---|---|---|
| 2014-08 | 28 | 27 | 0.97 | 0 | 182 | 0 |
| 2014-09 | 30 | 30 | 1 | 0 | 124 | 0 |
| 2014-10 | 31 | 29 | 0.953 | 0 | 751 | 0 |
| 2014-11 | 30 | 28 | 0.997 | 0 | 1.68e+03 | 0 |
| 2014-12 | 31 | 29 | 0.98 | 0 | 279 | 0 |
| 2015-01 | 31 | 30 | 0.998 | 0 | 65 | 0 |
| 2015-02 | 28 | 24 | 0.987 | 0 | 122 | 0 |
| 2015-03 | 31 | 29 | 0.998 | 0 | 85 | 0 |
| 2015-04 | 30 | 29 | 0.999 | 0 | 168 | 0 |
| 2015-05 | 31 | 31 | 1 | 0 | 95 | 0 |
| 2015-07 | 5 | 5 | 1 | 0 | 15 | 0 |
| 2015-08 | 7 | 6 | 0.909 | 0 | 5 | 0 |
| 2015-10 | 30 | 21 | 0.884 | 0 | 71 | 0 |
| 2015-11 | 29 | 27 | 0.991 | 0 | 207 | 0 |
| 2015-12 | 25 | 20 | 0.868 | 0 | 50 | 0 |
| 2016-01 | 31 | 31 | 1 | 0 | 356 | 0 |
| 2016-02 | 29 | 29 | 1 | 0 | 37 | 0 |
| 2016-03 | 31 | 29 | 0.998 | 0 | 6.94e+04 | 0 |
| 2016-04 | 28 | 25 | 0.971 | 0 | 144 | 0 |
| 2016-05 | 27 | 24 | 0.966 | 0 | 25 | 0 |
| 2016-06 | 10 | 7 | 0.857 | 0 | 15 | 0 |
| 2018-07 | 1 | 0 | 0.438 | 0 | 67 | 305 |
| 2018-08 | 6 | 3 | 0.853 | 0 | 7.02e+03 | 2.96e+05 |
| 2018-09 | 11 | 10 | 0.994 | 0 | 1.68e+03 | 1.06e+04 |
| 2019-03 | 18 | 15 | 0.927 | 0 | 3.9e+03 | 1.45e+04 |
| 2019-04 | 22 | 14 | 0.88 | 0 | 4.57e+03 | 1.64e+04 |


## Natural anomalies (file level, details in `natural_anomalies.csv`)

| anomaly | files | days | units |
|---|---|---|---|
| GPS unlocked samples | 1456 | 56 | PMU1,PMU10,PMU2,PMU3,PMU4,PMU5,PMU6 |
| PMU frequency measurement fault (erratic, or pinned near 50 +- 8.33 Hz) | 212 | 11 | PMU2,PMU6 |
| all channels frozen >= 1 s | 65 | 24 | SE |
| duplicate timestamps | 2624 | 240 | PMU6,SE |
| frames without a valid timestamp (SOC = 0) | 1309 | 20 | PMU10,PMU2,PMU3,PMU4,PMU5,PMU6 |
| frequency transient seen by >= 3 PMUs at once (network event) | 232 | 44 | PMU1,PMU10,PMU2,PMU3,PMU4,PMU5,PMU6 |
| isolated frequency spikes at one PMU | 1592 | 50 | PMU1,PMU3,PMU4,PMU5,PMU6 |
| logger restart inside file (repeated header) | 532 | 40 | PMU2,PMU3,PMU4,PMU5,PMU6,SE |
| malformed rows | 6 | 3 | SE |
| negative latency | 3 | 3 | PMU1,PMU5,PMU6 |
| parse error | 1 | 1 | SE |
| several signed segments in one file | 17 | 1 | PMU2,PMU3,PMU4,PMU5,PMU6,SE |
| time gap >= 1 s | 1337 | 373 | PMU1,PMU10,PMU2,PMU3,PMU4,PMU5,PMU6,SE |
| timestamps go backwards | 176 | 111 | PMU2,PMU3,PMU4,PMU5,PMU6,SE |
| Jupyter checkpoint copy inside archive (skipped, not data) | 7 | 1 | - |


## Network frequency transients

57 events in which at least 3 PMUs leave 50 +- 0.2 Hz within 1 s of each other (largest 15 below; all in `network_transients.csv`). Seen by the whole feeder at once, they are treated as real events, not sensor faults.

| date | start_utc | duration_ms | pmus | f_min | f_max | samples |
|---|---|---|---|---|---|---|
| 2019-04-16 | 2019-04-16 07:29:14.300 | 150700 | 1,2,3,4,5,6,10 | 43.7 | 55.9 | 28024 |
| 2019-04-16 | 2019-04-16 08:25:08.800 | 700 | 1,2,3,4,5,6,10 | 45.4 | 52.9 | 81 |
| 2019-04-04 | 2019-04-04 08:16:09.060 | 180 | 1,2,3,4,5,6 | 48.7 | 52 | 16 |
| 2019-04-04 | 2019-04-04 08:16:18.580 | 200 | 1,2,3,4,5,6 | 48.9 | 51.8 | 16 |
| 2014-09-09 | 2014-09-09 17:44:11.340 | 160 | 2,3,4,5,6 | 49.5 | 51.1 | 25 |
| 2019-04-04 | 2019-04-04 08:19:20.260 | 1160 | 1,2,3,4,5,6 | 49.4 | 51 | 16 |
| 2016-05-28 | 2016-05-28 20:06:59.100 | 80 | 2,3,4,5 | 49.8 | 50.8 | 8 |
| 2014-10-23 | 2014-10-23 14:14:53.300 | 60 | 2,3,4,5,6 | 49.3 | 50.6 | 20 |
| 2016-05-28 | 2016-05-28 20:37:43.480 | 80 | 2,3,4,5 | 50.2 | 50.6 | 8 |
| 2014-08-19 | 2014-08-19 02:20:14.120 | 60 | 2,3,4,5,6 | 49.7 | 50.5 | 10 |
| 2016-05-29 | 2016-05-29 01:10:53.600 | 0 | 2,3,4,5 | 50.5 | 50.5 | 4 |
| 2014-11-29 | 2014-11-29 14:03:57.480 | 80 | 2,3,4,5,6 | 49.6 | 50.5 | 10 |
| 2018-09-08 | 2018-09-08 23:07:24.220 | 120 | 2,3,4,5,6 | 49.6 | 50.3 | 10 |
| 2019-04-06 | 2019-04-06 22:13:18.360 | 40 | 1,2,3,4,5,6,10 | 49.7 | 50.4 | 8 |
| 2015-12-16 | 2015-12-16 08:51:25.480 | 0 | 2,3,4,5 | 50.4 | 50.4 | 4 |


## Archive status

| status | archives |
|---|---|
| empty | 3 |
| ok | 504 |


Archives not ok:

| archive | status |
|---|---|
| 2015/December/01.tar.gz | empty |
| 2015/December/03.tar.gz | empty |
| 2015/December/02.tar.gz | empty |


## Figures

![coverage_heatmap.png](figures/coverage_heatmap.png)
![days_per_month.png](figures/days_per_month.png)
![voltage_level_per_pmu.png](figures/voltage_level_per_pmu.png)


## Files

- `day_summary.csv`: one row per day (configuration, completeness, gaps, freezes, GPS, latency)
- `day_unit_coverage.csv`: one row per day and PMU
- `configuration_eras.csv`
- `month_summary.csv`
- `natural_anomalies.csv`: every file with a freeze, gap, GPS unlock, clock or parse problem
- `network_transients.csv`: frequency events seen by >= 3 PMUs at once
- `pmu_month_channel_profile.csv`: per PMU, month and channel: mean, min, max, zeros, NaN, freezes
