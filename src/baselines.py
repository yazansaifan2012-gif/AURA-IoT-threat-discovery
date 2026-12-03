"""
Comparative Baselines for AURA
==================================
All hand-written baseline approximations have been REMOVED per the
project's zero-tolerance benchmark policy. This includes
EnergyOODBaseline, ContinualMEGABaseline, DINOSaurMemoryBaseline, AND
MahalanobisOODBaseline (removed on the same grounds as the other three:
a hand-written, single-Gaussian approximation of Lee et al. 2018's
method, not the paper's full algorithm -- see the project's baseline
audit report).

The benchmark section now contains ONLY three baselines, all from
src/official_baselines.py:
  1. DIF   -- official DeepOD implementation (Xu et al., TKDE 2023)
  2. ECOD  -- official PyOD implementation (Li et al., TKDE 2022)
  3. DAGMM -- faithful reproduction; no official code exists (Zong et
              al., ICLR 2018) -- see src/official_baselines.py for the
              full disclosure and citations.

Fairness philosophy (see src/official_baselines.py for the current
baselines' calling convention): baselines are run on the SAME raw
preprocessed tabular features as AURA sees before its own encoder, not on
AURA's latent embeddings -- no algorithm's architecture is forced to
share AURA's components.

Remaining in this file
--------------------------
This file now contains ONLY shared, algorithm-agnostic metric utilities
used by run_comparison.py and the analysis scripts: fpr_at_95_tpr,
detection_error, make_task_indices, static_snapshots,
compute_task_performance_matrix, continual_learning_metrics. No baseline
classes remain here -- all three current baselines live in
src/official_baselines.py.
"""

import numpy as np
from sklearn.metrics import roc_curve, f1_score


# ==========================================================================
# OOD metrics not covered by evaluation.py
# ==========================================================================
def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """False Positive Rate at the point where True Positive Rate first
    reaches 95%. Lower is better."""
    if len(set(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(tpr, 0.95)
    if idx >= len(tpr):
        return float(fpr[-1])
    return float(fpr[idx])


def detection_error(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Minimum achievable average of False Positive Rate and False
    Negative Rate over all thresholds: min_t 0.5*(FPR(t) + FNR(t)).
    Standard OOD-detection error metric. Lower is better."""
    if len(set(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    err = 0.5 * (fpr + fnr)
    return float(err.min())


# ==========================================================================
# Continual-learning task evaluation
# ==========================================================================
def make_task_indices(timestamps, n_tasks: int) -> list:
    """Chronologically orders `timestamps` (a pandas Series or array-like)
    and splits the resulting order into n_tasks contiguous index groups,
    simulating a sequential task/data stream for continual evaluation."""
    ts_values = timestamps.values if hasattr(timestamps, "values") else np.asarray(timestamps)
    order = np.argsort(ts_values)
    return np.array_split(order, n_tasks)


def static_snapshots(model, n_tasks: int) -> list:
    """Wraps a single, already-fitted STATIC model (AURA+++, EnergyOOD,
    MahalanobisOOD -- none of which are retrained per task) as a list of
    n_tasks identical snapshots, so it can be evaluated through the same
    task-performance-matrix machinery as the continual baselines. This is
    what makes 'Forgetting' trivially 0 and 'Drift Resilience' reduce to
    'Average CL-F1' for static methods -- both are the mathematically
    correct degenerate cases, not special-cased shortcuts."""
    return [model for _ in range(n_tasks)]


def compute_task_performance_matrix(snapshots: list, task_chunks: list, score_fn, threshold: float) -> np.ndarray:
    """
    snapshots: list of T model snapshots (index l = state after training
    on tasks 0..l; for static models, all T entries are the same model).
    task_chunks: list of T (X_or_Z, y) evaluation chunks, chronologically
    ordered, index i = task i.
    score_fn(snapshot, X_or_Z) -> raw anomaly scores (already oriented so
    higher = more anomalous).
    threshold: a SINGLE fixed decision threshold (calibrated once, on
    validation, using the final/most current model) applied to every
    snapshot's scores. This deliberately measures whether a fixed
    operating threshold remains valid as the model/memory evolves --
    recalibrating a threshold after every task update would be unrealistic
    in a streaming deployment, and would hide exactly the kind of
    score-scale drift 'Stability Score' below is meant to surface.

    Returns an (T, T) matrix a[l, i] = Macro-F1 of snapshot l evaluated on
    task i.
    """
    T = len(snapshots)
    matrix = np.full((T, T), np.nan)
    for l, snap in enumerate(snapshots):
        for i, (X_i, y_i) in enumerate(task_chunks):
            if len(X_i) == 0 or len(set(y_i)) < 1:
                continue
            scores_i = score_fn(snap, X_i)
            pred_i = (scores_i >= threshold).astype(int)
            matrix[l, i] = f1_score(y_i, pred_i, average="macro", zero_division=0)
    return matrix


def continual_learning_metrics(matrix: np.ndarray) -> dict:
    """
    Derives the four continual-learning metrics from an (T, T) task
    performance matrix a[l, i] (snapshot l evaluated on task i):

      - Average CL-F1: mean of the FINAL snapshot's Macro-F1 across all
        tasks (a[T-1, :]) -- overall final performance across the whole
        task stream.
      - Forgetting (Lopez-Paz & Ranzato, 2017 style): mean over tasks
        i < T-1 of [max_{l<T-1} a[l,i] - a[T-1,i]] -- how much performance
        on EARLIER tasks degraded by the time the LAST task was reached.
        0 for static (single-snapshot-repeated) models by construction:
        nothing changes, so nothing can be forgotten.
      - Stability Score: 1 - std(a[T-1, :]), clipped to [0,1] -- how
        CONSISTENT the final model's performance is across the task
        stream. Applicable uniformly to static and continual methods.
      - Drift Resilience: mean of the diagonal a[i, i] -- how well each
        task was handled AT THE TIME it was first encountered (adaptation
        quality to distribution shift, distinct from retention). For
        static models this reduces to Average CL-F1 (correct degenerate
        case, since a[i,i] == a[T-1,i] for all i when every snapshot is
        the same model).
    """
    T = matrix.shape[0]
    final_row = matrix[-1, :]
    avg_cl_f1 = float(np.nanmean(final_row))

    if T > 1:
        forgetting_terms = []
        for i in range(T - 1):
            col = matrix[:T - 1, i]
            if np.all(np.isnan(col)) or np.isnan(matrix[-1, i]):
                continue
            forgetting_terms.append(np.nanmax(col) - matrix[-1, i])
        forgetting = float(np.nanmean(forgetting_terms)) if forgetting_terms else 0.0
    else:
        forgetting = 0.0

    stability = float(np.clip(1.0 - np.nanstd(final_row), 0.0, 1.0))
    diagonal = np.array([matrix[i, i] for i in range(T)])
    drift_resilience = float(np.nanmean(diagonal))

    return {
        "average_cl_f1": avg_cl_f1,
        "forgetting": forgetting,
        "stability_score": stability,
        "drift_resilience": drift_resilience,
    }
