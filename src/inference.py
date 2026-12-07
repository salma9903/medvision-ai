"""Inférence de bout en bout : image brute -> décision calibrée + Grad-CAM.

Utilisé par l'API FastAPI, l'application Streamlit et le notebook 04.
TensorFlow n'est importé qu'au chargement du modèle (tests légers possibles sans TF).
"""
import io
import json

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config as C
from .calibration import decide, sigmoid
from .preprocessing import resize_gray, to_model_input

DISCLAIMER = ("Prototype académique d'analyse d'images. Ce n'est PAS un dispositif médical "
              "et il ne doit pas être utilisé pour un diagnostic.")


class InvalidImageError(ValueError):
    """L'image fournie n'est pas utilisable par le modèle."""


def load_image(data: bytes) -> np.ndarray:
    """Bytes d'un fichier image -> tableau 2D uint8 (niveaux de gris). Lève InvalidImageError."""
    if not data:
        raise InvalidImageError("Fichier vide.")
    if len(data) > C.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(f"Fichier trop volumineux (max {C.MAX_UPLOAD_MB} Mo).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImageError("Fichier illisible ou format d'image non supporté.") from e

    if min(img.size) < C.MIN_IMAGE_SIDE:
        raise InvalidImageError(f"Image trop petite (minimum {C.MIN_IMAGE_SIDE} px de côté).")

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    channel_gap = (np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()) / 2
    if channel_gap > C.GRAYSCALE_TOLERANCE:
        raise InvalidImageError("Image en couleur : une radiographie thoracique en niveaux de gris est attendue.")

    return np.asarray(img.convert("L"), dtype=np.uint8)


class MedVisionPredictor:
    def __init__(self, model_path=C.MODEL_PATH, decision_config_path=C.DECISION_CONFIG_PATH):
        import tensorflow as tf
        from .gradcam import build_fast_gradcam, make_gradcam_model

        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        with open(decision_config_path, encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.temperature = float(self.cfg["temperature"])
        self.threshold = float(self.cfg["threshold"])
        self.margin = float(self.cfg["uncertainty_margin"])
        self.grad_model = make_gradcam_model(self.model, self.cfg["gradcam_layer"])

        # Compilation (tf.function) : le graphe est construit une seule fois, puis réutilisé.
        # En mode "eager", chaque appel repasse par Python couche par couche -> plusieurs secondes.
        spec = tf.TensorSpec([None, C.IMG_SIZE, C.IMG_SIZE, 3], tf.float32)
        self._forward = tf.function(lambda x: self.model(x, training=False), input_signature=[spec])
        self._gradcam = build_fast_gradcam(self.grad_model)

        # Warm-up : la première exécution compile le graphe ; on la fait au démarrage,
        # pas pendant la première requête d'un utilisateur.
        dummy = np.zeros((1, C.IMG_SIZE, C.IMG_SIZE, 3), dtype=np.float32)
        self._forward(dummy)
        self._gradcam(dummy)

    def predict_logits(self, gray_images) -> np.ndarray:
        x = to_model_input(gray_images)
        return self._forward(x).numpy().ravel()

    def predict(self, image, with_gradcam: bool = True) -> dict:
        """image : bytes (fichier) ou tableau 2D uint8 en niveaux de gris."""
        from .gradcam import lung_region_ratio, overlay

        gray = load_image(image) if isinstance(image, (bytes, bytearray)) else np.asarray(image, dtype=np.uint8)
        gray224 = resize_gray(gray)
        x = to_model_input(gray224)

        if with_gradcam:
            cam, logit = self._gradcam(x)
        else:
            cam, logit = None, float(self._forward(x).numpy()[0, 0])

        prob = float(sigmoid(logit / self.temperature))
        result = {
            "label": decide(prob, self.threshold, self.margin),
            "probability_pneumonia": prob,
            "probability_normal": 1.0 - prob,
            "threshold": self.threshold,
            "uncertainty_band": [max(0.0, self.threshold - self.margin), min(1.0, self.threshold + self.margin)],
            "logit": logit,
            "disclaimer": DISCLAIMER,
        }
        if with_gradcam:
            result["gradcam_overlay"] = overlay(gray224, cam)       # RGB uint8 (224, 224, 3)
            result["lung_focus_ratio"] = lung_region_ratio(cam)
        return result


def to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()