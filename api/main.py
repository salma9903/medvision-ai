"""API REST MedVision AI (FastAPI).

Lancement local (depuis la racine du projet) :
    uvicorn api.main:app --reload --port 8000
Documentation interactive : http://localhost:8000/docs
"""
import base64
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src import config as C
from src.inference import DISCLAIMER, InvalidImageError, MedVisionPredictor, to_png_bytes

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Le modèle est chargé UNE fois au démarrage, pas à chaque requête
    state["predictor"] = MedVisionPredictor()
    yield
    state.clear()


app = FastAPI(
    title="MedVision AI API",
    version="1.0.0",
    description=f"Classification Normal / Pneumonia de radiographies thoraciques avec Grad-CAM. {DISCLAIMER}",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model-info")
def model_info():
    predictor: MedVisionPredictor = state["predictor"]
    metrics = {}
    if C.METRICS_PATH.exists():
        metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8")).get("test_final", {})
    return {"decision_config": predictor.cfg, "test_metrics": metrics, "disclaimer": DISCLAIMER}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  gradcam: bool = Query(True, description="Renvoyer la heatmap Grad-CAM (PNG base64)")):
    data = await file.read()
    try:
        result = state["predictor"].predict(data, with_gradcam=gradcam)
    except InvalidImageError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if gradcam:
        result["gradcam_png_base64"] = base64.b64encode(to_png_bytes(result.pop("gradcam_overlay"))).decode()
    result["filename"] = file.filename
    return result
