"""MedVision AI — code partagé entre notebooks, API et application."""
import os

# oneDNN (optimisations CPU Intel de TensorFlow) choisit un très mauvais algorithme pour
# les lots d'UNE image sous Windows : 1 350 ms au lieu de 21 ms (mesuré avec bench_onednn.py).
# Doit être défini AVANT le premier import de TensorFlow. setdefault : reste surchargeable.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")