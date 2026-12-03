"""
[10] Evaluation Metrics
=========================
Standard binary-classification evaluation of the fused-risk decision layer
against ground-truth TON-IoT labels, plus threshold-independent ranking
metrics (ROC-AUC, PR-AUC) computed directly on the continuous fused score.

Also provides Macro-F1 (class-balanced average of Normal-class and
Attack-class F1) since standard binary F1 only scores the positive class
and can look deceptively low/high under class imbalance.
"""

import json
import os
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              confusion_matrix, classification_report, roc_curve,
                              precision_recall_curve, balanced_accuracy_score)
from scipy.stats import ks_2samp


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray,
             results_dir: str = "results", tag: str = "aura_ctd"):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, scores) if len(set(y_true)) > 1 else float("nan"),
    }
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    os.makedirs(results_dir, exist_ok=True)
    out = {"tag": tag, "metrics": metrics, "confusion_matrix": cm, "report": report}
    with open(os.path.join(results_dir, f"metrics_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"[Evaluation:{tag}] " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics, cm


def get_roc_pr_curves(y_true: np.ndarray, scores: np.ndarray):
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return (fpr, tpr), (precision, recall)


def find_optimal_threshold(y_true: np.ndarray, scores: np.ndarray, metric: str = "macro_f1",
                            n_grid: int = None):
    """EXACT search (v4): evaluates `metric` at every distinct score value as the
    cut 'predict 1 if score >= t' and returns the best cut. O(n log n), no grid.
    n_grid is accepted for backward compatibility and ignored."""
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y); P = int(y.sum()); N = n - P
    if n == 0 or P == 0 or N == 0:
        return float(np.min(s)) if n else 0.0, 0.0
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy).astype(np.float64)
    fp = np.cumsum(1 - yy).astype(np.float64)
    idx = np.r_[np.nonzero(np.diff(ss))[0], n - 1]      # last index of each distinct value
    tp_i, fp_i = tp[idx], fp[idx]
    fn_i, tn_i = P - tp_i, N - fp_i
    eps = 1e-12
    if metric == "macro_f1":
        f1p = 2 * tp_i / np.maximum(2 * tp_i + fp_i + fn_i, eps)
        f1n = 2 * tn_i / np.maximum(2 * tn_i + fn_i + fp_i, eps)
        val = 0.5 * (f1p + f1n)
    elif metric == "f1":
        val = 2 * tp_i / np.maximum(2 * tp_i + fp_i + fn_i, eps)
    elif metric == "balanced_accuracy":
        val = 0.5 * (tp_i / P + tn_i / N)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    k = int(np.argmax(val))
    return float(ss[idx[k]]), float(val[k])

def reconstruction_distribution_overlap(scores: np.ndarray, y_true: np.ndarray):
    """Quantifies how well a 1D score separates the two classes,
    independent of any threshold: KS-statistic (0=identical distributions,
    1=perfectly separated) and Bhattacharyya coefficient (0=disjoint,
    1=identical) computed over a shared histogram binning."""
    normal_scores = scores[y_true == 0]
    attack_scores = scores[y_true == 1]

    ks_stat, ks_p = ks_2samp(normal_scores, attack_scores)

    bins = np.linspace(scores.min(), scores.max(), 50)
    p, _ = np.histogram(normal_scores, bins=bins, density=True)
    q, _ = np.histogram(attack_scores, bins=bins, density=True)
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    bhattacharyya = float(np.sum(np.sqrt(p * q)))

    return {"ks_statistic": float(ks_stat), "ks_pvalue": float(ks_p),
            "bhattacharyya_coefficient": bhattacharyya,
            "normal_mean": float(normal_scores.mean()), "attack_mean": float(attack_scores.mean()),
            "normal_std": float(normal_scores.std()), "attack_std": float(attack_scores.std())}
