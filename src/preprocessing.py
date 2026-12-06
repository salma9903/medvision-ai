"""Prétraitement — LA source de vérité unique.

Utilisé à la fois par le pipeline d'entraînement (src/data.py) et par le serving
(src/inference.py) pour éviter le "training/serving skew".
"""
import numpy as np
from PIL import Image

from .config import IMG_SIZE


def normalize(x):
    """[0, 255] -> [-1, 1]. Identique à keras.applications.mobilenet_v2.preprocess_input.

    Fonctionne aussi bien avec un tableau NumPy qu'avec un tenseur TensorFlow.
    """
    return x / 127.5 - 1.0


def denormalize(x):
    """[-1, 1] -> [0, 255]."""
    return (x + 1.0) * 127.5


def resize_gray(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Redimensionne une image 2D uint8 en (size, size)."""
    if img.shape == (size, size):
        return img.astype(np.uint8)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))  # 2D uint8 -> mode "L"
    return np.asarray(pil.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_model_input(gray) -> np.ndarray:
    """Image(s) en niveaux de gris -> entrée du modèle.

    Accepte (H, W), (N, H, W) ou (N, H, W, 1).
    Retourne un float32 de forme (N, IMG_SIZE, IMG_SIZE, 3) dans [-1, 1].
    """
    arr = np.asarray(gray)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Forme inattendue {arr.shape} : attendu (H,W), (N,H,W) ou (N,H,W,1).")

    arr = np.stack([resize_gray(a) for a in arr]).astype(np.float32)
    arr = np.repeat(arr[..., None], 3, axis=-1)  # niveaux de gris -> 3 canaux (poids ImageNet)
    return normalize(arr).astype(np.float32)
