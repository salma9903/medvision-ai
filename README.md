# 🫁 MedVision AI

**Classification de radiographies thoraciques (Normal / Pneumonia) avec deep learning, calibrage et Grad-CAM**

> ⚠️ **Prototype académique d'analyse d'images. Ce n'est PAS un dispositif médical et il ne doit pas être utilisé pour un diagnostic.**

## Points clés

- **Transfer learning** MobileNetV2 (ImageNet), comparé à un CNN baseline entraîné à partir de zéro
- **Déséquilibre des classes** géré par class weights ; évaluation par sensibilité, spécificité, F1, AUC
- **Seuil de décision médical** : choisi sur la validation pour garantir une sensibilité ≥ 95 %
- **Probabilités calibrées** (temperature scaling) et sortie **« Incertain »** près du seuil
- **Grad-CAM** + vérification des raccourcis (le modèle regarde-t-il vraiment les poumons ?)
- **Serving** : prétraitement unique (pas de training/serving skew), API **FastAPI**, dashboard **Streamlit**, **Docker**, tests **pytest** et CI GitHub Actions

## Architecture

```
Radiographie → validation de l'entrée → prétraitement (224×224, [-1,1])
→ MobileNetV2 → logit → temperature scaling → seuil (sensibilité ≥ 95 %)
→ Normal / Pneumonia / Incertain + heatmap Grad-CAM
→ API FastAPI → Dashboard Streamlit
```

## Structure du projet

```
medvision-ai/
├── notebooks/
│   ├── 01_data_exploration.ipynb          # EDA : déséquilibre, intensités, raccourcis, doublons
│   ├── 02_data_preparation.ipynb          # contrôles, class weights, tf.data, augmentation, anti-skew
│   ├── 03_model_training_evaluation.ipynb # baseline, MobileNetV2, calibrage, seuil, test, Grad-CAM
│   └── 04_model_serving.ipynb             # anti-skew, tests, benchmark, TFLite, API
├── src/            # code partagé (config, données, prétraitement, modèles, calibrage, Grad-CAM, inférence)
├── api/main.py     # API REST FastAPI
├── app/app.py      # Dashboard Streamlit (4 pages)
├── tests/          # tests unitaires pytest
├── models/         # modèle final + decision_config.json + metrics.json
├── reports/figures # figures générées par les notebooks
├── Dockerfile, docker-compose.yml
└── environment.yml, requirements.txt
```

## Installation

```bash
git clone https://github.com/<votre-compte>/medvision-ai.git
cd medvision-ai
conda env create -f environment.yml
conda activate medvision
python -m ipykernel install --user --name medvision --display-name "Python 3 (medvision)"
```

## Utilisation

1. Exécuter les notebooks **dans l'ordre** : 01 → 02 → 03 → 04 (le 01 télécharge les données).
2. Lancer l'API et le dashboard :

```bash
uvicorn api.main:app --reload --port 8000     # http://localhost:8000/docs
streamlit run app/app.py                      # http://localhost:8501
```

3. Ou tout lancer avec Docker :

```bash
docker compose up --build
```

4. Tests :

```bash
pytest -q
```

## Résultats (jeu de test)

*À compléter après le notebook 03 (voir `models/metrics.json`).*

| Modèle | Sensibilité | Spécificité | F1 | AUC-ROC |
|---|---|---|---|---|
| Baseline CNN | | | | |
| MobileNetV2 (gelé) | | | | |
| MobileNetV2 (fine-tuné) | | | | |
| **Modèle final (seuil calibré)** | | | | |

## Limites

- Radiographies **pédiatriques** (1 à 5 ans) d'**un seul centre** : aucune validation externe, pas de généralisation aux adultes
- Grad-CAM est une visualisation, pas une explication causale
- La validation des entrées est heuristique
- Voir [`MODEL_CARD.md`](MODEL_CARD.md) (généré par le notebook 03)

## Données

PneumoniaMNIST — MedMNIST v3 (Yang et al., *Scientific Data*, 2023), dérivé de Kermany et al. (*Cell*, 2018). Licence CC BY 4.0. Les données ne sont pas versionnées : elles sont téléchargées automatiquement par le notebook 01.
