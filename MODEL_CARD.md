# Model Card — MedVision AI

> **Prototype académique. Ce n'est PAS un dispositif médical et il ne doit pas être utilisé pour un diagnostic.**

## Description
- **Tâche :** classification binaire de radiographies thoraciques : Normal / Pneumonia (+ sortie « Incertain »)
- **Modèle retenu :** MobileNetV2 (fine-tuné) (sélectionné sur l'AUC de validation)
- **Entrée :** image en niveaux de gris, redimensionnée en 224×224, normalisée dans [-1, 1]
- **Sortie :** probabilité calibrée (temperature scaling, T = 0.990), décision avec seuil 0.822 et zone d'incertitude ±0.1
- **Explicabilité :** Grad-CAM sur la couche `out_relu` (visualisation, pas une explication causale)

## Données
- PneumoniaMNIST (MedMNIST v3, 224×224), dérivé du dataset de Kermany et al. (2018), licence CC BY 4.0
- Splits officiels MedMNIST, après déduplication : 4 682 train / 524 validation / 621 test (26 images retirées du train, dont 10 présentes aussi en validation ; 3 doublons retirés du test)
- La validation provient de la même source que le train ; le test est un ensemble séparé avec une autre prévalence (62 % de Pneumonia contre 74 %)
- **Population : radiographies pédiatriques (enfants de 1 à 5 ans), un seul centre hospitalier**

## Performances (test, seuil 0.822)
| Métrique | Valeur |
|---|---|
| Sensibilité | 0.972 |
| Spécificité | 0.893 |
| Précision | 0.938 |
| F1 | 0.954 |
| AUC-ROC | 0.979 |
| ECE (calibrage) | 0.080 |
| Part de cas « Incertain » | 4.3% |

Faux négatifs : 11 — Faux positifs : 25

## Usage prévu
Démonstration pédagogique d'un pipeline complet de vision par ordinateur (données → modèle → API → interface).

## Usages non prévus
- Tout usage clinique, diagnostic ou de tri de patients
- Radiographies d'adultes, d'autres hôpitaux ou d'autres appareils
- Images qui ne sont pas des radiographies thoraciques de face

## Limites connues
- Population pédiatrique d'un seul centre : **aucune validation externe**
- Risque de raccourcis : en moyenne 71% de l'activation Grad-CAM est dans la zone pulmonaire approximative ; 8% des images analysées sont sous 60 %
- La validation des entrées est heuristique : une image en niveaux de gris qui n'est pas une radiographie peut passer
- Pas de distinction pneumonie bactérienne / virale
