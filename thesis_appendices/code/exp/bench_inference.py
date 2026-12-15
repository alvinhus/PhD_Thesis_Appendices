#!/usr/bin/env python3
"""Inference time of the frame CNNs.

Loads the saved E1 models (RLV and MA, seed 0, 15,000 rows per hour) and scores one full day of
86,400 frames (50 x 63, random standardized input: the time does not depend on the values) on the GPU
and on the CPU, after a warm-up, five repetitions each. Reports milliseconds per frame and
the latency of a single frame (batch 1, 200 repetitions). Batch 128 by default.
  KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python bench_inference.py [--cpu]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bs", type=int, default=128, help="batch size (128 as in the experiments; 512 runs out of GPU memory for MA-CNN)")
    ap.add_argument("--kinds", default="rlv,ma")
    a = ap.parse_args()
    if a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("KERAS_BACKEND", "torch")
    from run_e1 import build_model
    models = os.environ.get("EPFL_E1_MODELS", "/mnt/16TB/EPFL-PMU/experiments/E1/models")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((86400, 50, 63, 1)).astype(np.float32)
    for kind in a.kinds.split(","):
        m = build_model(kind, (50, 63, 1))
        m.load_weights(os.path.join(models, f"{kind}_s0_tr15000.weights.h5"))
        m.predict(x[:4096], batch_size=a.bs, verbose=0)  # warm-up
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            m.predict(x, batch_size=a.bs, verbose=0)
            t.append(time.perf_counter() - t0)
        one = x[:1]
        m.predict(one, verbose=0)
        t1 = []
        for _ in range(200):
            t0 = time.perf_counter()
            m(one, training=False)
            t1.append(time.perf_counter() - t0)
        dev = "CPU" if a.cpu else "GPU"
        print(f"{dev} {kind}: day of 86,400 frames {np.median(t):.2f} s (min {min(t):.2f}); "
              f"{1000 * np.median(t) / 86400:.4f} ms per frame in batches of {a.bs}; "
              f"single frame {1000 * np.median(t1):.2f} ms (median of 200)")


if __name__ == "__main__":
    main()
