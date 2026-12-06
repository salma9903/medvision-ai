import io

import numpy as np
import pytest
from PIL import Image

from src import config as C
from src.calibration import choose_threshold, decide, expected_calibration_error, fit_temperature, sigmoid
from src.inference import InvalidImageError, load_image


def _png(arr, mode=None) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# --- Validation des entrées --------------------------------------------------
def test_accepts_grayscale_xray_like_image():
    gray = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    out = load_image(_png(gray))
    assert out.shape == (256, 256) and out.dtype == np.uint8


def test_accepts_grayscale_saved_as_rgb():
    gray = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    assert load_image(_png(rgb)).shape == (256, 256)


def test_rejects_color_image():
    color = np.zeros((256, 256, 3), dtype=np.uint8)
    color[..., 0] = 200  # image rouge
    with pytest.raises(InvalidImageError):
        load_image(_png(color))


def test_rejects_garbage_bytes():
    with pytest.raises(InvalidImageError):
        load_image(b"ceci n'est pas une image")


def test_rejects_empty_file():
    with pytest.raises(InvalidImageError):
        load_image(b"")


def test_rejects_too_small_image():
    with pytest.raises(InvalidImageError):
        load_image(_png(np.zeros((32, 32), dtype=np.uint8)))


# --- Décision et calibrage ----------------------------------------------------
def test_decision_three_outcomes():
    assert decide(0.90, threshold=0.5, margin=0.1) == "Pneumonia"
    assert decide(0.10, threshold=0.5, margin=0.1) == "Normal"
    assert decide(0.55, threshold=0.5, margin=0.1) == "Incertain"


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 1000), 0, 1)
    t = choose_threshold(p, y, 0.95)
    sens = ((p >= t) & (y == 1)).sum() / (y == 1).sum()
    assert sens >= 0.95


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < sigmoid(true_logits)).astype(int)
    overconfident = true_logits * 3          # modèle trop sûr de lui
    t = fit_temperature(overconfident, y)
    assert 2.0 < t < 4.0
    assert expected_calibration_error(sigmoid(overconfident / t), y) < expected_calibration_error(sigmoid(overconfident), y)


# --- Cohérence avec le modèle entraîné (ignoré tant que le notebook 03 n'a pas tourné) ---
@pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="Modèle non entraîné")
def test_predictor_end_to_end():
    pytest.importorskip("tensorflow")
    from src.inference import MedVisionPredictor

    pred = MedVisionPredictor()
    gray = np.random.randint(0, 256, size=(224, 224), dtype=np.uint8)
    res = pred.predict(_png(gray))
    assert res["label"] in {"Normal", "Pneumonia", "Incertain"}
    assert 0.0 <= res["probability_pneumonia"] <= 1.0
    assert res["gradcam_overlay"].shape == (224, 224, 3)
