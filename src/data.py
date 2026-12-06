"""Pipelines tf.data pour l'entraînement et l'évaluation."""
import numpy as np
import tensorflow as tf

from . import config as C
from .preprocessing import normalize


def build_augmenter() -> tf.keras.Sequential:
    """Augmentation légère et réaliste. Appliquée au TRAIN uniquement. Pas de flip horizontal."""
    L = tf.keras.layers
    return tf.keras.Sequential(
        [
            L.RandomRotation(C.AUG_ROTATION_DEG / 360.0, fill_mode="constant", seed=C.SEED),
            L.RandomZoom(C.AUG_ZOOM, fill_mode="constant", seed=C.SEED),
            L.RandomTranslation(C.AUG_TRANSLATION, C.AUG_TRANSLATION, fill_mode="constant", seed=C.SEED),
            L.RandomContrast(C.AUG_CONTRAST, seed=C.SEED),
            L.RandomBrightness(C.AUG_BRIGHTNESS, value_range=(0, 255), seed=C.SEED),
        ],
        name="augmenter",
    )


def make_dataset(images: np.ndarray, labels: np.ndarray, training: bool,
                 batch_size: int = C.BATCH_SIZE) -> tf.data.Dataset:
    """images : uint8 (N, 224, 224) ; labels : int (N,)."""
    x = images[..., None]                       # (N, H, W, 1)
    y = labels.astype("float32").reshape(-1, 1)
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=C.SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    augmenter = build_augmenter() if training else None

    def _prepare(img, label):
        img = tf.cast(img, tf.float32)
        img = tf.image.grayscale_to_rgb(img)
        if augmenter is not None:
            img = augmenter(img, training=True)
            img = tf.clip_by_value(img, 0.0, 255.0)
        return normalize(img), label            # même normalisation que le serving

    return ds.map(_prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def load_processed(split: str):
    """Charge un split préparé par le notebook 02."""
    d = np.load(C.DATA_PROCESSED / f"{split}.npz")
    return d["images"], d["labels"]
