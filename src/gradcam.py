"""Grad-CAM : visualisation des régions qui influencent la prédiction.

Rappel honnête : Grad-CAM est une VISUALISATION, pas une explication causale.
"""
import numpy as np
from PIL import Image

from .config import IMG_SIZE, LUNG_BOX


def make_gradcam_model(model, layer_name: str):
    import tensorflow as tf
    return tf.keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])


def compute_gradcam(grad_model, x, target: str = "predicted"):
    """x : (1, H, W, 3) normalisé. Retourne (cam (H, W) dans [0,1], logit).

    target = "predicted" : explique la classe prédite (logit si Pneumonia, -logit si Normal)
             "pneumonia" : explique toujours la classe Pneumonia.
    """
    import tensorflow as tf

    x = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, logit = grad_model(x, training=False)
        score = logit[:, 0]
        if target == "predicted":
            score = tf.where(score >= 0, score, -score)
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # (1, C)
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                     dtype=np.float32) / 255.0
    return cam, float(logit.numpy()[0, 0])


def overlay(gray_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Superpose la heatmap (colormap jet) sur l'image. Retourne RGB uint8."""
    import matplotlib

    base = np.repeat(gray_uint8[..., None], 3, axis=-1).astype(np.float32)
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255.0
    return np.clip((1 - alpha) * base + alpha * heat, 0, 255).astype(np.uint8)


def lung_region_ratio(cam: np.ndarray, box=LUNG_BOX) -> float:
    """Part de l'activation Grad-CAM dans une zone centrale (approximation des poumons).

    Une valeur faible signale que le modèle regarde les bords / marqueurs => raccourci possible.
    """
    h, w = cam.shape
    x0, x1, y0, y1 = int(box[0] * w), int(box[1] * w), int(box[2] * h), int(box[3] * h)
    total = cam.sum()
    return float(cam[y0:y1, x0:x1].sum() / total) if total > 0 else 0.0
