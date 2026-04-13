from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (prob >= lo) & (prob < hi) if i < n_bins - 1 else (prob >= lo) & (prob <= hi)
        if mask.sum() == 0:
            continue
        conf = prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / len(y_true)) * abs(float(acc - conf))
    return float(ece)


def _ppv_npv(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    return float(ppv), float(npv)


def compute_binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, ece_bins: int = 10) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    y_pred = (prob >= threshold).astype(int)

    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "threshold": float(threshold),
    }

    if len(np.unique(y_true)) >= 2:
        out["auroc"] = float(roc_auc_score(y_true, prob))
        out["auprc"] = float(average_precision_score(y_true, prob))
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=ece_bins, strategy="uniform")
        out["calibration_curve_frac_pos"] = frac_pos.tolist()
        out["calibration_curve_mean_pred"] = mean_pred.tolist()
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
        out["calibration_curve_frac_pos"] = []
        out["calibration_curve_mean_pred"] = []

    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv, npv = _ppv_npv(y_true, y_pred)

    out["sensitivity"] = float(sens)
    out["specificity"] = float(spec)
    out["ppv"] = float(ppv)
    out["npv"] = float(npv)
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["brier"] = float(brier_score_loss(y_true, prob))
    out["ece"] = float(expected_calibration_error(y_true, prob, n_bins=ece_bins))
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return out


def bootstrap_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    alpha: float = 0.95,
    seed: int = 20260330,
    ece_bins: int = 10,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    keys = ["auroc", "auprc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "brier", "ece"]
    vals: dict[str, list[float]] = {k: [] for k in keys}

    n = len(y_true)
    if n == 0:
        return {k: {"low": float("nan"), "high": float("nan")} for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y_true[idx]
        pp = prob[idx]
        m = compute_binary_metrics(yy, pp, threshold=threshold, ece_bins=ece_bins)
        for k in keys:
            v = m.get(k, float("nan"))
            if isinstance(v, float) and np.isfinite(v):
                vals[k].append(v)

    low_q = (1 - alpha) / 2
    high_q = 1 - low_q
    out = {}
    for k in keys:
        if not vals[k]:
            out[k] = {"low": float("nan"), "high": float("nan")}
        else:
            out[k] = {
                "low": float(np.quantile(vals[k], low_q)),
                "high": float(np.quantile(vals[k], high_q)),
            }
    return out


def delong_auroc_ci(auroc: float, n_pos: int, n_neg: int, alpha: float = 0.95) -> tuple[float, float]:
    if n_pos <= 0 or n_neg <= 0:
        return float("nan"), float("nan")
    q1 = auroc / (2 - auroc)
    q2 = 2 * auroc * auroc / (1 + auroc)
    var = (auroc * (1 - auroc) + (n_pos - 1) * (q1 - auroc * auroc) + (n_neg - 1) * (q2 - auroc * auroc)) / (n_pos * n_neg)
    se = math.sqrt(max(var, 1e-12))
    z = stats.norm.ppf((1 + alpha) / 2)
    return max(0.0, auroc - z * se), min(1.0, auroc + z * se)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    idx = np.argsort(x)
    x_sorted = x[idx]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and x_sorted[j] == x_sorted[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1
        midranks[i:j] = mid
        i = j
    out = np.empty(n, dtype=float)
    out[idx] = midranks
    return out


def _fast_delong(predictions_sorted: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted.shape[1] - m
    pos = predictions_sorted[:, :m]
    neg = predictions_sorted[:, m:]

    k = predictions_sorted.shape[0]
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(float)
    pred_b = np.asarray(pred_b).astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds = np.vstack([pred_a, pred_b])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count=label_1_count)
    diff = np.array([[1, -1]], dtype=float)
    var = float(diff @ cov @ diff.T)
    if var <= 0:
        return float("nan")
    z = float(np.abs(np.diff(aucs)) / math.sqrt(var))
    return float(2 * (1 - stats.norm.cdf(z)))
