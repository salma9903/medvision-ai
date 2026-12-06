"""Téléchargement et chargement de PneumoniaMNIST (224x224) sans dépendre de PyTorch."""
import hashlib
import urllib.request

import numpy as np

from .config import DATASET_FILE, DATASET_MD5, DATASET_URL, SPLITS, ensure_dirs


def _md5(path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_dataset(force: bool = False):
    """Télécharge le fichier .npz officiel et vérifie son MD5."""
    ensure_dirs()
    if DATASET_FILE.exists() and not force:
        if _md5(DATASET_FILE) == DATASET_MD5:
            print(f"Dataset déjà présent et vérifié : {DATASET_FILE}")
            return DATASET_FILE
        print("MD5 incorrect, nouveau téléchargement...")

    print(f"Téléchargement depuis {DATASET_URL} (quelques centaines de Mo)...")
    tmp = DATASET_FILE.with_suffix(".part")
    urllib.request.urlretrieve(DATASET_URL, tmp)
    if _md5(tmp) != DATASET_MD5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Le fichier téléchargé est corrompu (MD5 différent). Relancez le téléchargement.")
    tmp.replace(DATASET_FILE)
    print(f"OK : {DATASET_FILE}")
    return DATASET_FILE


def load_raw_splits() -> dict:
    """Retourne {split: (images uint8 (N,224,224), labels int (N,))} avec les splits officiels."""
    if not DATASET_FILE.exists():
        download_dataset()
    data = np.load(DATASET_FILE)
    return {
        s: (data[f"{s}_images"].astype(np.uint8), data[f"{s}_labels"].ravel().astype(np.int64))
        for s in SPLITS
    }
