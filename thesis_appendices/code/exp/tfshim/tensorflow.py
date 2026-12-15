"""Minimal stand-in for 'tensorflow' so that Alvin's RLVTrainTest.py runs unchanged on Keras 3 with the
PyTorch backend (E12t). The script uses only tf.constant (to wrap numpy arrays) and tensorflow.keras.

GPU memory: the published batch of 512 does not fit next to the desktop on the 10 GB card, so fit() is
given batches of 256 and Adam accumulates the gradients of two of them before each update. Without batch
normalization this is the same update as one batch of 512 (the same device as in run_e1.py)."""
import numpy as np
import keras

_Adam = keras.optimizers.Adam


class _AccumAdam(_Adam):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("gradient_accumulation_steps", 2)
        super().__init__(*args, **kwargs)


keras.optimizers.Adam = _AccumAdam
_fit = keras.Model.fit


def _fit_half_batches(self, *args, **kwargs):
    if kwargs.get("batch_size") == 512:
        kwargs["batch_size"] = 256
    return _fit(self, *args, **kwargs)


keras.Model.fit = _fit_half_batches


def constant(value, dtype=None, **kwargs):
    return np.asarray(value, dtype=np.float32)
