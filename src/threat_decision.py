"""
[9] Threat Decision Layer
============================
Converts the continuous fused risk score into actionable decisions.

Two calibration modes are supported:

  * `fit_thresholds_unsupervised` (legacy): fixed percentile cutoffs on the
    validation score distribution. Simple, requires no labels, but
    structurally caps recall at (1 - percentile) regardless of the true
    attack rate -- do not use this when validation labels are available.

  * `fit_thresholds_supervised` (recommended, default in the improved
    protocol): sweeps candidate thresholds against the *validation labels*
    and picks the one that maximizes Macro-F1 (or another target metric).
    This is standard train/val/test practice -- the threshold is a learned
    parameter fit on val and then frozen and applied to test.
"""

import numpy as np
from src.evaluation import find_optimal_threshold


def fit_thresholds_unsupervised(val_scores: np.ndarray, suspicious_pct: float = 90.0,
                                 malicious_pct: float = 97.5):
    """Legacy percentile-based calibration (no labels required, but biased
    when the assumed contamination rate doesn't match reality)."""
    t_suspicious = float(np.percentile(val_scores, suspicious_pct))
    t_malicious = float(np.percentile(val_scores, malicious_pct))
    return {"suspicious": t_suspicious, "malicious": t_malicious}


def fit_thresholds_supervised(val_scores: np.ndarray, y_val: np.ndarray,
                               primary_metric: str = "macro_f1",
                               malicious_pct_of_range: float = 0.97):
    """Fits the 'Suspicious' cutoff by directly optimizing `primary_metric`
    (default Macro-F1) on labeled validation data. The 'Malicious' (high
    severity) tier is then placed further along the score range for SOC
    triage purposes, without affecting the binary decision."""
    t_suspicious, best_score = find_optimal_threshold(y_val, val_scores, metric=primary_metric)
    t_malicious = float(np.percentile(val_scores[val_scores >= t_suspicious], 50)) \
        if (val_scores >= t_suspicious).any() else t_suspicious
    t_malicious = max(t_malicious, t_suspicious)
    return {"suspicious": t_suspicious, "malicious": t_malicious,
            f"val_{primary_metric}": best_score}


# Backwards-compatible alias used by earlier pipeline versions.
def fit_thresholds(val_scores: np.ndarray, suspicious_pct: float = 90.0,
                    malicious_pct: float = 97.5):
    return fit_thresholds_unsupervised(val_scores, suspicious_pct, malicious_pct)


def decide(scores: np.ndarray, thresholds: dict):
    tiers = np.array(["Normal"] * len(scores), dtype=object)
    tiers[scores >= thresholds["suspicious"]] = "Suspicious"
    tiers[scores >= thresholds["malicious"]] = "Malicious"

    binary_pred = (scores >= thresholds["suspicious"]).astype(int)
    return binary_pred, tiers
