"""Compare la latence du serving avec et sans oneDNN.
Usage : python bench_onednn.py 1   (oneDNN activé)
        python bench_onednn.py 0   (oneDNN désactivé)
"""
import os
import sys
import time

os.environ["TF_ENABLE_ONEDNN_OPTS"] = sys.argv[1]   # doit être défini AVANT d'importer TensorFlow

import numpy as np  # noqa: E402

sys.path.insert(0, ".")
from src.inference import MedVisionPredictor  # noqa: E402

predictor = MedVisionPredictor()
x1 = np.zeros((1, 224, 224, 3), np.float32)
x2 = np.zeros((2, 224, 224, 3), np.float32)


def median_ms(fn, n=10):
    fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); times.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(times)))


print(f"oneDNN = {sys.argv[1]} | 1 image : {median_ms(lambda: predictor._forward(x1).numpy())} ms"
      f" | lot de 2 : {median_ms(lambda: predictor._forward(x2).numpy())} ms"
      f" | Grad-CAM : {median_ms(lambda: predictor._gradcam(x1))} ms")