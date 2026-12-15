import pandas as pd
import numpy as np
import random as rnd

# =============================================================================
# Part 1: inject Mirroring-attack rows into a single PMU's raw stream
# Only this one PMU's raw data gets spoofed here; the other PMUs are merged
# in later, unattacked, exactly as they were collected (see Part 2 below).
# =============================================================================

# Path to the raw, unattacked CSV for the one PMU that will be spoofed
# (e.g. .../PMUID01.csv).
dataset_path = input("Raw Dataset Path (PMU to attack) = ")

# How many hours of data the raw file contains / should be processed.
total_hours = int(input("Total Hours in the Dataset = "))
# attack_mirror_min_count = int(input("Each Attack Must Mirror Min X Row Count = "))
# attack_mirror_max_count = int(input("Each Attack Must Mirror Max X Row Count = "))

hour_row_count = 180000  # rows per hour at 50 Hz sampling

# Number of attacked (spoofed) rows to insert per hour. This is the NOA
# (Number of Attacked rows per hour) parameter; it must be a multiple of 25
# since each attack instance mirrors a 25-row block.
total_attack_count = int(input("(180 000 Row) Each Hour Total Attack Count = "))

# Where to write the attacked version of this PMU's dataset.
attacked_output_path = input("Output Path To Save Attacked PMU Dataset = ")

dataset = pd.read_csv(dataset_path)  # , nrows=180000)

# Make sure the raw file actually has enough rows for the requested number
# of hours before doing any work on it.
if len(dataset) // hour_row_count >= total_hours:
    print(f"There are enough rows for total hours : {total_hours}")
else:
    raise Exception("Not enough rows in the dataset for the requested number of hours")

# Every row starts out clean (0); rows touched by the attack are flipped to
# 1 inside create_attack_datatset below.
dataset["Label"] = 0


def create_attack_datatset(df, total_hours, total_attack_count):
    # For every hour, repeatedly pick a random one-second frame, copy the
    # 25 rows starting there, reverse them, and write that reversed block
    # right after itself (a Mirroring attack), labeling the spoofed rows.
    # This repeats until total_attack_count rows have been spoofed in that
    # hour, so total_attack_count should be a multiple of 25.
    df_attacked = df.copy()
    hour_row_count = 180000
    hour_frame_count = int(hour_row_count / 50)  # one-second frames per hour

    for hour in range(total_hours):
        hour_start_row = hour * hour_row_count
        remained_attack_count = total_attack_count
        attack_history = []  # start rows already used this hour, reset each hour
        print(hour)
        while remained_attack_count != 0:
            rnd_new_attack_mirror = 25  # rows mirrored per attack instance

            # Pick a random one-second frame within this hour to start the
            # attack at. Upper bound is exclusive (hour_frame_count - 1) so
            # that the last valid frame index never selects the next hour's
            # first frame.
            rnd_new_attack_frame = rnd.randint(0, hour_frame_count - 1)
            rnd_new_attack_row = hour_start_row + (rnd_new_attack_frame * 50)

            if rnd_new_attack_row in attack_history:
                continue  # already attacked this exact frame, try another one

            # The 25 genuine rows that will be copied and reversed.
            rnd_mirror_data_start = rnd_new_attack_row
            rnd_mirror_data_stop = rnd_new_attack_row + rnd_new_attack_mirror

            # The 25 rows right after them, which get overwritten with the
            # mirrored (reversed) copy and marked as spoofed.
            rnd_mirror_spoofing_start = rnd_mirror_data_stop
            rnd_mirror_spoofing_stop = rnd_mirror_data_stop + rnd_new_attack_mirror

            df_attack_rows = df_attacked[rnd_mirror_data_start:rnd_mirror_data_stop][::-1].copy()
            df_attack_rows.Label = 1
            df_attacked[rnd_mirror_spoofing_start:rnd_mirror_spoofing_stop] = df_attack_rows

            attack_history.append(rnd_new_attack_row)
            remained_attack_count -= rnd_new_attack_mirror

    attack_history.sort()
    print(attack_history)  # sorted starting rows of every attack inserted, for inspection
    return df_attacked


attacked_dataset = create_attack_datatset(dataset, total_hours, total_attack_count)
attacked_dataset.to_csv(attacked_output_path, index=False)
print(f"Spoofed rows written: {len(attacked_dataset[attacked_dataset['Label'] == 1])}")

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
result.to_csv(merged_output_path, index=False)
