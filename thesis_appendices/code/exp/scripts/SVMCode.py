import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# This is the frame-based SVM (SVM_f) described in Chapter IV / the ICAT
# 2022 study: unlike the CNN, SVM has no notion of spatial structure, so
# each one-second frame is summarized down to one feature vector instead
# of being kept as a 50-row image.
dataset_path = input("Attacked Dataset Path = ")
df = pd.read_csv(dataset_path)

step = 50  # samples per one-second frame (50 Hz reporting rate)
train_hours = 6
test_hours = 18

each_hour = 180000  # rows per PMU per hour at 50 Hz
train_nrows = train_hours * each_hour
test_nrows = len(df) - train_nrows

if test_nrows == (test_hours * each_hour):
    print("Correct calculation!")

print(f"Train rows length = {train_nrows} / Test rows length = {test_nrows}")
# Chronological split: first 6 hours for training, remaining 18 hours for testing.
df_train = df[:train_nrows]
df_test = df[train_nrows:]

if train_nrows == len(df_train):
    print("Train Length is correct!")
if test_nrows == len(df_test):
    print("Test Length is correct!")


# Standardize each feature column (zero mean, unit variance), using only the
# training set's mean/std so the test set is normalized without leaking its
# own statistics into training.
def normalize_std(df_information, df_normalize):
    result = df_normalize.copy()
    for feature_name in result.columns:
        if feature_name == "Label":
            continue
        info_std = df_information[feature_name].std()
        info_mean = df_information[feature_name].mean()

        result[feature_name] = (df_normalize[feature_name] - info_mean) / info_std
    return result


df_normalized_train = normalize_std(df_information=df_train, df_normalize=df_train)
df_normalized_test = normalize_std(df_information=df_train, df_normalize=df_test)

# Collapse each one-second frame's 50 rows into a single feature vector by
# taking the standard deviation of every column within the frame. A frozen
# (Repeat-Last-Value) run lowers a column's std within its frame, which is
# the signal this feature is meant to expose to the SVM.
df_framed_normalized_train = df_normalized_train.groupby(df_normalized_train.index // step).std()
df_framed_normalized_test = df_normalized_test.groupby(df_normalized_test.index // step).std()

# Which Label we are going to choose for the df_framed_normalized. if there is 1 and 0 in a frame. I choose just the minimum value in the frame.
df_framed_normalized_train.Label = df_normalized_train.Label.groupby(df_normalized_train.index // step).max()
df_framed_normalized_test.Label = df_normalized_test.Label.groupby(df_normalized_test.index // step).max()

y_column = "Label"
# Sorted list (not a set) so column order is deterministic and identical
# between the train and test feature matrices; modern pandas also rejects
# a bare set as a column indexer.
x_columns = sorted(set(df_framed_normalized_train.columns) - {y_column})
each_hour_frame = each_hour // step

df_train_x = df_framed_normalized_train[x_columns]
df_train_y = df_framed_normalized_train[y_column]

df_all_test_x = df_framed_normalized_test[x_columns]
df_all_test_y = df_framed_normalized_test[y_column]

print(f"Train row count {len(df_train_x)} & Test row count {len(df_all_test_x)} ")

# RBF-kernel SVM. C and gamma below are the output of a grid search over
# the training data (Chapter IV, Simulation Results), run separately from
# this script; this script applies that search's selected values directly
# rather than repeating the search itself.
clf = SVC(kernel='rbf', C=80, gamma=0.05, verbose=1)

start_time = datetime.datetime.now()
print(f"Started to train {start_time}")

clf.fit(df_train_x, df_train_y)

stop_time = datetime.datetime.now()
print(f"Finished to train {stop_time}")
work_time = stop_time - start_time
print(f"Total work time is {work_time}")

array_time, array_accuracy, array_TPR, array_TNR, array_FPR, array_FNR = [], [], [], [], [], []

# Chapter IV evaluates on growing test windows (0-1h, 0-2h, ..., 0-18h) to
# see how well the model, fitted once on the first 6 hours, holds up as the
# prediction horizon extends further into the remaining 18 hours.
for frame_index in range(test_hours):
    limit_frame = (frame_index + 1) * each_hour_frame
    print(f"0 to {limit_frame} prediction ***********")

    df_test_x = df_all_test_x[:limit_frame]
    df_test_y = df_all_test_y[:limit_frame]

    start_time = datetime.datetime.now()
    y_pred = clf.predict(df_test_x)
    stop_time = datetime.datetime.now()
    pred_time = stop_time - start_time
    print(f"Total prediction time {pred_time}")
    acc = accuracy_score(y_true=df_test_y, y_pred=y_pred)
    print(f"Accuracy {acc}")
    conf = confusion_matrix(y_true=df_test_y, y_pred=y_pred)
    print(conf)

    TP = conf[1, 1]
    FP = conf[0, 1]
    TN = conf[0, 0]
    FN = conf[1, 0]

    TPR = TP / (TP + FN)
    TNR = TN / (TN + FP)
    FPR = FP / (FP + TN)
    FNR = FN / (TP + FN)

    print(f"TPR = {TPR} *** TNR = {TNR} *** FPR = {FPR} *** FNR = {FNR} ")

    array_time.append(pred_time)
    array_accuracy.append(acc)
    array_TPR.append(TPR)
    array_TNR.append(TNR)
    array_FPR.append(FPR)
    array_FNR.append(FNR)

# Also check performance back on the training set itself, as a reference
# point for how much (if at all) it degrades on unseen hours above.
print(f" #### Train Dataset ####")

y_pred = clf.predict(df_train_x)
stop_time = datetime.datetime.now()
pred_time = stop_time - start_time
print(f"Total Estimated time {pred_time}")
acc = accuracy_score(y_true=df_train_y, y_pred=y_pred)
print(f"Accuracy {acc}")
conf = confusion_matrix(y_true=df_train_y, y_pred=y_pred)
print(conf)

TP = conf[1, 1]
FP = conf[0, 1]
TN = conf[0, 0]
FN = conf[1, 0]

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)
FPR = FP / (FP + TN)
FNR = FN / (TP + FN)

print(f"TPR = {TPR} *** TNR = {TNR} *** FPR = {FPR} *** FNR = {FNR} ")
