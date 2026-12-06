"""Configuration centrale du projet MedVision AI.

Tous les chemins, hyperparamètres et constantes sont définis ICI et nulle part ailleurs.
"""
from pathlib import Path

# --- Chemins -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

MODEL_PATH = MODELS_DIR / "medvision.keras"
TFLITE_PATH = MODELS_DIR / "medvision.tflite"
DECISION_CONFIG_PATH = MODELS_DIR / "decision_config.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATA_CONFIG_PATH = DATA_PROCESSED / "data_config.json"
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

# --- Données -------------------------------------------------------------
IMG_SIZE = 224
CLASS_NAMES = ["Normal", "Pneumonia"]  # label 0 = normal, 1 = pneumonia
SPLITS = ["train", "val", "test"]

# Source officielle MedMNIST v3 (PneumoniaMNIST, 224x224), licence CC BY 4.0
DATASET_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1"
DATASET_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
DATASET_FILE = DATA_RAW / "pneumoniamnist_224.npz"

# --- Entraînement --------------------------------------------------------
SEED = 42
BATCH_SIZE = 32
EPOCHS_BASELINE = 15
EPOCHS_HEAD = 10          # MobileNetV2 phase 1 (backbone gelé)
EPOCHS_FINETUNE = 10      # MobileNetV2 phase 2 (fine-tuning)
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5
N_UNFROZEN_LAYERS = 30
DROPOUT = 0.3

# Augmentation (train uniquement) — PAS de flip horizontal (anatomie)
AUG_ROTATION_DEG = 10
AUG_ZOOM = 0.10
AUG_TRANSLATION = 0.05
AUG_CONTRAST = 0.10
AUG_BRIGHTNESS = 0.10

# --- Décision ------------------------------------------------------------
TARGET_SENSITIVITY = 0.95   # le seuil est choisi sur la validation pour atteindre cette sensibilité
UNCERTAINTY_MARGIN = 0.10   # |proba - seuil| < marge  =>  "Incertain"

# --- Validation des images en entrée (serving) ---------------------------
MIN_IMAGE_SIDE = 64          # pixels
MAX_UPLOAD_MB = 10
GRAYSCALE_TOLERANCE = 8.0    # écart moyen max entre canaux R/G/B pour accepter l'image

# Zone approximative des poumons pour la vérification des "raccourcis" Grad-CAM
# (x_min, x_max, y_min, y_max) en fraction de l'image — approximation, pas une segmentation
LUNG_BOX = (0.15, 0.85, 0.10, 0.90)


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
