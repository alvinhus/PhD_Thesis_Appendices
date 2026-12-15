import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Load the labeled PMU dataset for the Mirroring attack (one row per sample,
# with a per-row "Label" column marking spoofed rows as 1).
dataset_path = input("Attacked Dataset Path = ")
df = pd.read_csv(dataset_path)

step = 50  # samples per one-second frame (50 Hz reporting rate)
train_hours = 6
test_hours = 18

each_hour = 180000  # rows per PMU per hour at 50 Hz
train_nrows = train_hours * each_hour
test_nrows = test_hours * each_hour

train_frame = train_nrows // step
test_frame = test_nrows // step

print(f"Train rows length = {train_nrows} / Test rows length = {test_nrows}")
# Chronological split: first 6 hours for training, remaining 18 hours for testing.
df_train = df[:train_nrows]
df_test = df[train_nrows:]

if train_nrows == len(df_train):
    print("Train Length is correct!")
if test_nrows == len(df_test):
    print("Test Length is correct!")

# Chapter III's evaluation protocol reserves a randomized 20% of the 6-hour
# training period's frames for validation (used for early stopping), fitting
# on the remaining 80%. The split is done at the frame level (each frame is
# 50 consecutive rows) so that a frame's rows are never split across sets.
val_fraction = 0.2
frame_ids = np.arange(train_frame)
rng = np.random.default_rng()
rng.shuffle(frame_ids)
val_frame_count = int(round(train_frame * val_fraction))
val_frame_ids = set(frame_ids[:val_frame_count].tolist())

row_frame_id = df_train.index // step
is_val_row = row_frame_id.isin(val_frame_ids)
df_subtrain = df_train[~is_val_row]
df_val = df_train[is_val_row]

print(f"Sub-train rows = {len(df_subtrain)} / Validation rows = {len(df_val)}")


# Standardize each feature column (zero mean, unit variance). Mean/std are
# computed exclusively from the 80% sub-train subset and then applied to the
# validation and test sets, so no statistics leak from those sets into
# training (Chapter III, "Dataset Construction and Evaluation Protocol").
def normalize_std(df_information, df_normalize):
    result = df_normalize.copy()
    for feature_name in result.columns:
        if feature_name == "Label":
            continue
        info_std = df_information[feature_name].std()
        info_mean = df_information[feature_name].mean()

        result[feature_name] = (df_normalize[feature_name] - info_mean) / info_std
    return result


df_normalized_subtrain = normalize_std(df_information=df_subtrain, df_normalize=df_subtrain)
df_normalized_val = normalize_std(df_information=df_subtrain, df_normalize=df_val)
df_normalized_test = normalize_std(df_information=df_subtrain, df_normalize=df_test)


y_column = "Label"
# The 9 measured variables (latency, frequency, ROCOF, and per-phase voltage
# magnitude/angle) repeated for each of the 7 PMUs, giving the 63 input columns.
x_columns = ['Latency [s].01', 'Frequency [Hz].01', 'ROCOF [Hz/s].01',
             'Mag VA1 [V].01', 'Phase VA1 [rad].01', 'Mag VB1 [V].01',
             'Phase VB1 [rad].01', 'Mag VC1 [V].01', 'Phase VC1 [rad].01',
             'Latency [s].02', 'Frequency [Hz].02', 'ROCOF [Hz/s].02',
             'Mag VA1 [V].02', 'Phase VA1 [rad].02', 'Mag VB1 [V].02',
             'Phase VB1 [rad].02', 'Mag VC1 [V].02', 'Phase VC1 [rad].02',
             'Latency [s].03', 'Frequency [Hz].03', 'ROCOF [Hz/s].03',
             'Mag VA1 [V].03', 'Phase VA1 [rad].03', 'Mag VB1 [V].03',
             'Phase VB1 [rad].03', 'Mag VC1 [V].03', 'Phase VC1 [rad].03',
             'Latency [s].04', 'Frequency [Hz].04', 'ROCOF [Hz/s].04',
             'Mag VA1 [V].04', 'Phase VA1 [rad].04', 'Mag VB1 [V].04',
             'Phase VB1 [rad].04', 'Mag VC1 [V].04', 'Phase VC1 [rad].04',
             'Latency [s].05', 'Frequency [Hz].05', 'ROCOF [Hz/s].05',
             'Mag VA1 [V].05', 'Phase VA1 [rad].05', 'Mag VB1 [V].05',
             'Phase VB1 [rad].05', 'Mag VC1 [V].05', 'Phase VC1 [rad].05',
             'Latency [s].06', 'Frequency [Hz].06', 'ROCOF [Hz/s].06',
             'Mag VA1 [V].06', 'Phase VA1 [rad].06', 'Mag VB1 [V].06',
             'Phase VB1 [rad].06', 'Mag VC1 [V].06', 'Phase VC1 [rad].06',
             'Latency [s].10', 'Frequency [Hz].10', 'ROCOF [Hz/s].10',
             'Mag VA1 [V].10', 'Phase VA1 [rad].10', 'Mag VB1 [V].10',
             'Phase VB1 [rad].10', 'Mag VC1 [V].10', 'Phase VC1 [rad].10']

df_subtrain_x = df_normalized_subtrain[x_columns]
df_val_x = df_normalized_val[x_columns]
df_test_x = df_normalized_test[x_columns]

# Collapse per-row labels into one label per frame: a frame is marked
# attacked (1) if any of the "step" rows that make it up is spoofed.
df_subtrain_y = df_normalized_subtrain.Label.groupby(df_normalized_subtrain.index // step).max()
df_val_y = df_normalized_val.Label.groupby(df_normalized_val.index // step).max()
df_test_y = df_normalized_test.Label.groupby(df_normalized_test.index // step).max()


def info_TT_df(df, df_y, name):
    print(f"{name} dataset length                  = {len(df)}")
    print(f"{name} dataset 0 Labelled length       = {len(df[df.Label == 0])}")
    print(f"{name} dataset 1 Labelled length       = {len(df[df.Label == 1])}")

    print(f"{name} dataset 0 Labelled Frame length = {len(df_y[df_y == 0])}")
    print(f"{name} dataset 1 Labelled Frame length = {len(df_y[df_y == 1])}")


info_TT_df(df_subtrain, df_subtrain_y, "Sub-train")
info_TT_df(df_val, df_val_y, "Validation")
info_TT_df(df_test, df_test_y, "Test")

subtrain_frame = len(df_subtrain) // step
val_frame = len(df_val) // step

np_df_normalized_subtrain = df_subtrain_x.to_numpy()
np_df_normalized_val = df_val_x.to_numpy()
np_df_normalized_test = df_test_x.to_numpy()

# Reshape the flat row/column data into one "image" per frame: step rows
# (time) by 63 columns (PMU variables), single channel, ready for Conv2D.
tf_subtrain_x = tf.constant(np.reshape(np_df_normalized_subtrain, (subtrain_frame, step, len(x_columns), 1)))
tf_val_x = tf.constant(np.reshape(np_df_normalized_val, (val_frame, step, len(x_columns), 1)))
tf_test_x = tf.constant(np.reshape(np_df_normalized_test, (test_frame, step, len(x_columns), 1)))

print(f" df_subtrain_y 1 count : {(len(df_subtrain_y[df_subtrain_y == 1]))} - df_subtrain_y 0 count : {len(df_subtrain_y[df_subtrain_y == 0])}")

# MA-CNN architecture (Chapter III, Table "Layer dimensions and parameter
# counts for MA-CNN"): Conv2D(128, 3x3, ReLU) -> MaxPooling2D(2x2) ->
# Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2) -> Flatten -> Dense(128, ReLU)
# -> Dense(1, sigmoid). The original script used a 512-unit dense layer;
# that has been corrected to the documented 128 units below.
model = keras.models.Sequential()
model.add(keras.layers.Conv2D(128, (3, 3), activation='relu', input_shape=(step, len(x_columns), 1)))
model.add(keras.layers.MaxPooling2D((2, 2)))
model.add(keras.layers.Conv2D(32, (3, 3), activation='relu'))
model.add(keras.layers.MaxPooling2D((2, 2)))
model.add(keras.layers.Flatten())
model.add(keras.layers.Dense(128, activation='relu'))
model.add(keras.layers.Dense(1, activation='sigmoid'))

# Track both class-level counts and derived rates during training so
# performance on the minority (attack) class can be checked, not just
# overall accuracy.
METRICS = [
    keras.metrics.TruePositives(name='tp'),
    keras.metrics.FalsePositives(name='fp'),
    keras.metrics.TrueNegatives(name='tn'),
    keras.metrics.FalseNegatives(name='fn'),
    keras.metrics.BinaryAccuracy(name='accuracy'),
    keras.metrics.Precision(name='precision'),
    keras.metrics.Recall(name='recall'),
    keras.metrics.AUC(name='auc'),
    keras.metrics.AUC(name='prc', curve='PR'),  # precision-recall curve
]

# Class weights compensate for attack frames being a small minority of all
# frames, computed from the sub-train split only.
class_weight_values = compute_class_weight(
    class_weight='balanced',
    classes=np.array([0, 1]),
    y=df_subtrain_y.to_numpy(),
)
class_weight = {0: class_weight_values[0], 1: class_weight_values[1]}
print(f"Class weights: {class_weight}")

# Adam optimizer with initial learning rate 1e-3 (Chapter III, "Loss function
# and optimizer").
model.compile(
    loss='binary_crossentropy',
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    metrics=METRICS,
)
model.summary()

callbacks = [
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
    # Early stopping is given a longer patience than the LR reduction above,
    # so a reduced learning rate gets a chance to help before training
    # stops, matching Algorithm 3's "reduce eta; if no improvement resumes,
    # break".
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
]

start_time = datetime.datetime.now()
print(f"Started to train {start_time}")

# Batch size 512, capped at 35 epochs for MA-CNN, early stopping on
# validation loss (Chapter III, Algorithm 3).
model.fit(
    tf_subtrain_x,
    df_subtrain_y,
    validation_data=(tf_val_x, df_val_y),
    class_weight=class_weight,
    batch_size=512,
    epochs=35,
    callbacks=callbacks,
)

stop_time = datetime.datetime.now()
print(f"Finished to train {stop_time}")
work_time = stop_time - start_time
print(f"Total work time is {work_time}")
start_time = datetime.datetime.now()

# predict_classes was removed from Keras; threshold the sigmoid output instead
# to turn each frame's attack probability into a 0/1 prediction.
y_pred = (model.predict(tf_test_x) > 0.5).astype(int)

stop_time = datetime.datetime.now()
pred_time = stop_time - start_time
print(f"Total estimated time {pred_time}")

# Evaluate on the held-out 18-hour test set.
acc = accuracy_score(y_true=df_test_y, y_pred=y_pred)
print(f"Accuracy {acc}")
conf = confusion_matrix(y_true=df_test_y, y_pred=y_pred)
print(conf)

TP = conf[1, 1]
FP = conf[0, 1]
TN = conf[0, 0]
FN = conf[1, 0]

# TPR/TNR (and their complements FNR/FPR) are what Chapter IV reports, since
# class imbalance makes plain accuracy an unreliable summary on its own.
TPR = TP / (TP + FN)
TNR = TN / (TN + FP)
FPR = FP / (FP + TN)
FNR = FN / (TP + FN)

print(f"TPR = {TPR} *** TNR = {TNR} *** FPR = {FPR} *** FNR = {FNR} ")
