import pandas as pd
import numpy as np
import random as rnd

# =============================================================================
# Part 1: inject Repeat-Last-Value (RLV) attack rows into a single PMU's raw
# stream. Only this one PMU's raw data gets spoofed here; the other PMUs are
# merged in later, unattacked, exactly as they were collected (see Part 2).
# =============================================================================

# Path to the raw, unattacked CSV for the one PMU that will be spoofed
# (e.g. .../PMUID01.csv).
dataset_path = input("Raw Dataset Path (PMU to attack) = ")

# How many hours of data the raw file contains / should be processed.
total_hours = int(input("Total Hours in the Dataset = "))

# Each RLV attack instance freezes one value for a random run length between
# these two bounds (in rows).
attack_repeated_min_count = int(input("Each Attack Must Repeat Min X Row Count = "))
attack_repeated_max_count = int(input("Each Attack Must Repeat Max X Row Count = "))

hour_row_count = 180000  # rows per hour at 50 Hz sampling

# Number of attacked (spoofed) rows to insert per hour. This is the NOA
# (Number of Attacked rows per hour) parameter.
total_attack_count = int(input("(180 000 Row) Each Hour Total Attack Count = "))

# Where to write the attacked version of this PMU's dataset.
attacked_output_path = input("Output Path To Save Attacked PMU Dataset = ")

dataset = pd.read_csv(dataset_path)

# Make sure the raw file actually has enough rows for the requested number
# of hours before doing any work on it.
if len(dataset) // hour_row_count >= total_hours:
    print(f"There are enough rows for total hours : {total_hours}")
else:
    raise Exception("Not enough rows in the dataset for the requested number of hours")

# Every row starts out clean (0); rows touched by the attack are flipped to
# 1 inside create_attack_datatset below.
dataset["Label"] = 0


def create_attack_datatset(df, total_hours, total_attack_count, attack_repeated_min_count, attack_repeated_max_count):
    # For every hour, repeatedly pick a random start row and a random run
    # length between the min/max bounds, then freeze that run of rows to
    # the value of the single row right before it (the "last value"),
    # labeling the spoofed rows. This repeats until total_attack_count rows
    # have been spoofed in that hour.
    attacked_df = df.copy()
    hour_row_count = 180000

    for hour in range(total_hours):
        hour_start_row = hour * hour_row_count
        remained_attack_count = total_attack_count
        attack_history = []  # (start_row, run_length) of every attack inserted so far, reset each hour
        print(hour)
        while remained_attack_count != 0:
            rnd_new_attack_row = rnd.randint(1, hour_row_count)
            rnd_new_attack_repeat = rnd.randint(attack_repeated_min_count, attack_repeated_max_count)

            # Don't leave a remainder smaller than the minimum run length;
            # if that would happen, just consume everything left in one go.
            if (remained_attack_count - rnd_new_attack_repeat) < attack_repeated_min_count:
                rnd_new_attack_repeat = remained_attack_count

            if (rnd_new_attack_row + rnd_new_attack_repeat) > hour_row_count:
                continue  # would run past the end of this hour, try another spot

            rnd_new_attack_start = hour_start_row + rnd_new_attack_row
            rnd_new_attack_stop = rnd_new_attack_start + rnd_new_attack_repeat

            # Reject this attack if it overlaps any attack already placed
            # in this hour. Three cases are checked, since run lengths are
            # variable: the new run's start falls inside an existing run,
            # the new run's end falls inside an existing run, or the new
            # run is long enough to fully enclose an existing run (whose
            # own start and stop would otherwise never be tested and the
            # overlap would go undetected).
            attack_enable = True
            for place, repeated in attack_history:
                attack_started = place
                attack_stopped = place + repeated

                if (attack_started <= rnd_new_attack_start) and (attack_stopped > rnd_new_attack_start):
                    attack_enable = False

                if (attack_started <= rnd_new_attack_stop) and (attack_stopped > rnd_new_attack_stop):
                    attack_enable = False

                if (rnd_new_attack_start <= attack_started) and (rnd_new_attack_stop >= attack_stopped):
                    attack_enable = False

            if attack_enable:
                # Freeze the run to the value of the row immediately before it.
                repeat_row = attacked_df[rnd_new_attack_start - 1:rnd_new_attack_start].copy()
                repeat_row.Label = 1
                df_attack_rows = pd.concat([repeat_row] * rnd_new_attack_repeat)
                attacked_df[rnd_new_attack_start:rnd_new_attack_stop] = df_attack_rows
                attack_info = (rnd_new_attack_start, rnd_new_attack_repeat)
                attack_history.append(attack_info)
                remained_attack_count -= rnd_new_attack_repeat

    print(attack_history)  # (start row, run length) of every attack inserted, for inspection
    return attacked_df


attacked_dataset = create_attack_datatset(
    dataset, total_hours, total_attack_count, attack_repeated_min_count, attack_repeated_max_count
)
attacked_dataset.to_csv(attacked_output_path, index=False)
print(f"Spoofed rows written: {len(attacked_dataset[attacked_dataset['Label'] == 1])}")
print(f"Total rows in attacked dataset: {len(attacked_dataset)}")

# =============================================================================
# Part 2: merge the attacked PMU with the other, unattacked PMUs
# Column-wise join: only the PMU attacked in Part 1 carries spoofed values,
# the rest are joined in exactly as collected. All paths below (the six
# clean PMU files, the attacked PMU file, and the merged output file) are
# entered by the user at runtime rather than hardcoded, so this part can
# also be run on its own against an attacked file produced earlier.
# =============================================================================

pmu02_path = input("PMU02 Dataset Path = ")
pmu03_path = input("PMU03 Dataset Path = ")
pmu04_path = input("PMU04 Dataset Path = ")
pmu05_path = input("PMU05 Dataset Path = ")
pmu06_path = input("PMU06 Dataset Path = ")
pmu10_path = input("PMU10 Dataset Path = ")
pmu01_attacked_path = input("Attacked PMU01 Dataset Path = ")
merged_output_path = input("Output Path To Save Merged Dataset = ")

df_PMU02 = pd.read_csv(pmu02_path)
df_PMU03 = pd.read_csv(pmu03_path)
df_PMU04 = pd.read_csv(pmu04_path)
df_PMU05 = pd.read_csv(pmu05_path)
df_PMU06 = pd.read_csv(pmu06_path)
df_PMU10 = pd.read_csv(pmu10_path)
df_PMU01 = pd.read_csv(pmu01_attacked_path)

result = pd.concat([df_PMU01, df_PMU02, df_PMU03, df_PMU04, df_PMU05, df_PMU06, df_PMU10], axis=1)
print(f"Merged dataset length = {len(result)}")  # sanity check against the expected row count
result.to_csv(merged_output_path, index=False)
