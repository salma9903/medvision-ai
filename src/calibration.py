"""Calibrage (temperature scaling), choix du seuil et métriques. NumPy uniquement."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def binary_cross_entropy(p, y, eps=1e-7) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(logits, y, grid=None) -> float:
    """Cherche T qui minimise la log-loss de sigmoid(logits / T). À faire sur la VALIDATION."""
    logits, y = np.asarray(logits).ravel(), np.asarray(y).ravel()
    grid = np.linspace(0.25, 5.0, 476) if grid is None else grid
    losses = [binary_cross_entropy(sigmoid(logits / t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def expected_calibration_error(p, y, n_bins: int = 10) -> float:
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def reliability_curve(p, y, n_bins: int = 10):
    """Retourne (confiance moyenne, fréquence observée, effectif) par intervalle."""
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    conf, freq, count = [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        if mask.any():
            conf.append(p[mask].mean()); freq.append(y[mask].mean()); count.append(int(mask.sum()))
    return np.array(conf), np.array(freq), np.array(count)


def choose_threshold(p, y, target_sensitivity: float) -> float:
    """Seuil le plus haut qui garantit sensibilité >= cible. À faire sur la VALIDATION."""
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    pos = p[y == 1]
    if len(pos) == 0:
        raise ValueError("Aucun exemple positif.")
    # On garde au moins ceil(target * n_pos) positifs au-dessus du seuil
    k = int(np.ceil(target_sensitivity * len(pos)))
    return float(np.sort(pos)[::-1][k - 1])


def classification_metrics(y, p, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y),
        "sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def decide(prob: float, threshold: float, margin: float) -> str:
    """Décision à 3 issues."""
    if abs(prob - threshold) < margin:
        return "Incertain"
    return "Pneumonia" if prob >= threshold else "Normal"
