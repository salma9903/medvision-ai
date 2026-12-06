"""Dashboard Streamlit MedVision AI.

Lancement (depuis la racine du projet) :
    streamlit run app/app.py

- Si la variable d'environnement API_URL est définie (ex. Docker), l'app appelle l'API FastAPI.
- Sinon, elle charge le modèle localement.
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.inference import DISCLAIMER, InvalidImageError, load_image  # noqa: E402

API_URL = os.getenv("API_URL")

st.set_page_config(page_title="MedVision AI", page_icon="🫁", layout="wide")


@st.cache_resource
def get_local_predictor():
    from src.inference import MedVisionPredictor
    return MedVisionPredictor()


def run_prediction(data: bytes, filename: str) -> dict:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/predict", files={"file": (filename, data)}, timeout=60)
        if r.status_code == 422:
            raise InvalidImageError(r.json()["detail"])
        r.raise_for_status()
        res = r.json()
        res["gradcam_overlay"] = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["gradcam_png_base64"]))))
        return res
    return get_local_predictor().predict(data)


def page_analyse():
    st.title("🫁 MedVision AI — Analyse")
    st.warning(DISCLAIMER)
    uploaded = st.file_uploader("Chargez une radiographie thoracique (PNG / JPG)", type=["png", "jpg", "jpeg"])
    if not uploaded:
        st.info("Astuce : utilisez une image du jeu de test (voir notebook 04, qui en exporte quelques-unes).")
        return

    data = uploaded.getvalue()
    try:
        gray = load_image(data)
        with st.spinner("Analyse en cours..."):
            res = run_prediction(data, uploaded.name)
    except InvalidImageError as e:
        st.error(f"Image refusée : {e}")
        return

    label = res["label"]
    color = {"Normal": "green", "Pneumonia": "red", "Incertain": "orange"}[label]
    st.markdown(f"## Résultat : :{color}[{label}]")
    if label == "Incertain":
        st.write("La probabilité est trop proche du seuil de décision : le modèle ne tranche pas.")

    c1, c2, c3 = st.columns([1, 1, 1])
    c1.image(gray, caption="Image chargée", width="stretch")
    c2.image(res["gradcam_overlay"], caption="Grad-CAM (régions influentes)", width="stretch")
    with c3:
        p = res["probability_pneumonia"]
        st.metric("Probabilité Pneumonia (calibrée)", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        st.metric("Probabilité Normal", f"{1 - p:.1%}")
        st.caption(f"Seuil de décision : {res['threshold']:.3f} — zone d'incertitude : "
                   f"{res['uncertainty_band'][0]:.2f} à {res['uncertainty_band'][1]:.2f}")
        ratio = res.get("lung_focus_ratio")
        if ratio is not None:
            st.metric("Activation dans la zone pulmonaire (approx.)", f"{ratio:.0%}")
            if ratio < 0.6:
                st.warning("Le modèle s'appuie beaucoup sur des zones hors poumons : prédiction à interpréter avec prudence.")
    st.caption("Grad-CAM est une visualisation des zones qui influencent le score, pas une explication médicale.")


def page_performances():
    st.title("📊 Performances du modèle")
    if not C.METRICS_PATH.exists():
        st.info("Exécutez le notebook 03 pour générer les métriques.")
        return
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    final = metrics.get("test_final", {})
    cols = st.columns(5)
    for col, (k, name) in zip(cols, [("sensitivity", "Sensibilité"), ("specificity", "Spécificité"),
                                     ("precision", "Précision"), ("f1", "F1"), ("roc_auc", "AUC-ROC")]):
        col.metric(name, f"{final.get(k, 0):.3f}")

    if "comparison" in metrics:
        st.subheader("Comparaison des modèles (test, seuil 0,5)")
        st.table(metrics["comparison"])
    if "calibration" in metrics:
        st.subheader("Calibrage")
        st.json(metrics["calibration"])

    st.subheader("Figures")
    for name in ["confusion_matrix.png", "roc_pr_curves.png", "reliability_diagram.png",
                 "training_curves.png", "gradcam_cases.png", "shortcut_check.png"]:
        path = C.FIGURES_DIR / name
        if path.exists():
            st.image(str(path), caption=name, width="stretch")


def page_model_card():
    st.title("📄 Model Card")
    if C.MODEL_CARD_PATH.exists():
        st.markdown(C.MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("La Model Card est générée par le notebook 03.")


def page_about():
    st.title("ℹ️ À propos")
    st.error(DISCLAIMER)
    st.markdown("""
**Pipeline**

`Radiographie → validation de l'entrée → prétraitement (224×224, [-1,1]) → MobileNetV2 (transfer learning)
→ logit → temperature scaling → seuil (sensibilité ≥ 95 %) → Normal / Pneumonia / Incertain → Grad-CAM`

**Données :** PneumoniaMNIST (MedMNIST v3), dérivé du dataset de Kermany et al. —
radiographies **pédiatriques** (enfants de 1 à 5 ans) d'un seul centre hospitalier.

**Architecture logicielle :** 4 notebooks (exploration, préparation, entraînement/évaluation, serving),
code partagé dans `src/`, API FastAPI, dashboard Streamlit, conteneurs Docker.
""")
    st.markdown(f"Mode actuel : **{'API ' + API_URL if API_URL else 'modèle local'}**")


PAGES = {"Analyse": page_analyse, "Performances": page_performances,
         "Model Card": page_model_card, "À propos": page_about}
choice = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.caption(DISCLAIMER)
PAGES[choice]()
