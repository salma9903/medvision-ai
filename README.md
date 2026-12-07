# 🫁 MedVision AI
![tests](https://github.com/salma9903/medvision-ai/actions/workflows/tests.yml/badge.svg)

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

Jeu de test : **621 images** (234 Normal, 387 Pneumonia), après suppression des doublons. Le test n'a servi qu'une seule fois, après toutes les décisions prises sur la validation.

| Modèle | Sensibilité | Spécificité | F1 | AUC-ROC |
|---|---|---|---|---|
| Baseline CNN (seuil 0,5) | 0,933 | 0,863 | 0,926 | 0,965 |
| MobileNetV2 gelé (seuil 0,5) | 0,979 | 0,739 | 0,917 | 0,965 |
| MobileNetV2 fine-tuné (seuil 0,5) | 0,987 | 0,778 | 0,931 | 0,979 |
| **Modèle final (seuil 0,822)** | **0,972** | **0,893** | **0,954** | **0,979** |

- **Seuil** choisi sur la validation pour garantir une sensibilité ≥ 95 % : 11 faux négatifs et 25 faux positifs sur le test.
- **Zone « Incertain »** : 4,3 % des images du test ; accuracy de 94,9 % sur les images où le modèle tranche.
- **Référence** : le benchmark MedMNIST v2 rapporte une AUC de 0,956 (ResNet-18) et de 0,962 (ResNet-50) en 224×224.

### Qualité des données
- 26 images retirées du train : 16 doublons internes et 10 copies d'images présentes aussi en validation (**fuite de données corrigée**).
- 3 doublons retirés du test.

### Performance du serving (CPU, 1 image)

| Étape | Latence |
|---|---|
| Version initiale (mode eager) | 2 992 ms |
| Compilation avec `tf.function` | 1 392 ms |
| **+ oneDNN désactivé** | **25 ms** (29 ms avec Grad-CAM) |
| TFLite quantifié (2,5 Mo au lieu de 21,7 Mo) | 54 ms |

Diagnostic détaillé dans le notebook 04 et dans `bench_onednn.py`.

## Limites

- Radiographies **pédiatriques** (1 à 5 ans) d'**un seul centre** : aucune validation externe, pas de généralisation aux adultes. Sur des radiographies d'adultes, le modèle peut rester très confiant (99,8 % observé) en s'appuyant sur un marqueur hors des poumons.
- La validation (même source que le train) est plus optimiste que le test : AUC de 0,996 contre 0,979.
- Les probabilités sont moins bien calibrées sur le test (ECE de 0,080) que sur la validation (0,019).
- Grad-CAM est une visualisation, pas une explication causale ; environ 7 % des images ont la majorité de l'activation hors de la zone centrale.
- La validation des entrées est heuristique.
- Voir [`MODEL_CARD.md`](MODEL_CARD.md).

## Données

PneumoniaMNIST — MedMNIST v3 (Yang et al., *Scientific Data*, 2023), dérivé de Kermany et al. (*Cell*, 2018). Licence CC BY 4.0. Les données ne sont pas versionnées : elles sont téléchargées automatiquement par le notebook 01.
