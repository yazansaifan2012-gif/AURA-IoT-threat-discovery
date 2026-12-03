"""
[3] Reconstruction Error
=========================
Computes per-sample reconstruction error (MSE between input and AE output),
which serves as the primary anomaly-scoring signal: traffic patterns the
autoencoder has never seen (i.e. attacks) tend to reconstruct poorly.

Also houses generic score-normalization AND score-orientation utilities
shared by every risk component (r, c, and the Threat Discovery score) --
this module already served as the common "score utilities" home via
normalize_scores(), so the new orientation-calibration functions live here
too rather than introducing a new file.

Diagnosis this addresses
--------------------------
Symptom: ROC-AUC near 0.50-0.56 while Macro-F1 is a much healthier
0.68-0.75. This combination is the classic signature of a SIGN/DIRECTION
problem, not a signal-quality problem: `find_optimal_threshold()`
(evaluation.py, unchanged here) sweeps every possible cut-point and keeps
whichever partitions the data best for Macro-F1 -- it can still land on a
locally useful threshold even when a component's *global* rank-ordering
is wrong or only weakly related to the label, because it doesn't require
monotonic separation, only ONE good cut-point. ROC-AUC has no such
escape hatch: it scores the FULL ranking, so a genuinely inverted or
near-random component collapses it toward 0.5 immediately. This mismatch
(healthy threshold-based F1, near-random ranking) is what to look for
whenever you suspect a component is inverted or uninformative, even
before checking individual component means/AUCs.

Audit performed on every component in this codebase (see calibrate_
score_orientation below for the automatic version of this check):
  - reconstruction_error: MSE, always >= 0, higher = worse reconstruction
    = more anomalous. Sign correct by construction.
  - cluster_distance: Euclidean distance to nearest centroid, always
    >= 0, higher = farther = more anomalous. Sign correct by construction.
  - threat_discovery: energy = -log p(z) (higher = lower density = more
    anomalous), Mahalanobis distance (higher = farther under covariance =
    more anomalous), uncertainty = 1 - trust_margin (higher = more
    ambiguous = more anomalous). All three sub-signals correct by
    construction, combined with positive weights.
  - normalize_scores() below is a strictly monotonic increasing transform
    (percentile min-max), so it cannot introduce or hide a sign flip.

No inversion bug was found in the SOURCE of any component under this
audit. However, real data can still produce components that are only
weakly informative, or informative in the *inverted* sense relative to
what their construction intends (e.g. if TON-IoT's "normal" behavioral
clusters happen to be more diffuse/high-entropy than its attack
clusters, cluster-distance-to-nearest-centroid could end up NEGATIVELY
correlated with the attack label on this particular dataset even though
its sign is "correct" in the abstract). The safe, general fix -- and the
one requested -- is to stop assuming direction and instead TEST it
empirically per component on validation, every run.
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def compute_reconstruction_error(model, X: np.ndarray, device: str,
                                  batch_size: int = 512) -> np.ndarray:
    model.eval()
    errors = []
    for i in range(0, len(X), batch_size):
        batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
        recon, _ = model(batch)
        mse = torch.mean((batch - recon) ** 2, dim=1)
        errors.append(mse.cpu().numpy())
    return np.concatenate(errors)


def normalize_scores(scores: np.ndarray, ref_scores: np.ndarray = None) -> np.ndarray:
    """Min-max normalize scores to [0, 1] using reference (e.g. validation)
    statistics to avoid test-time leakage. Strictly monotonic -- cannot
    change score direction."""
    ref = ref_scores if ref_scores is not None else scores
    lo, hi = np.percentile(ref, 1), np.percentile(ref, 99)
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    normed = (scores - lo) / (hi - lo)
    return np.clip(normed, 0.0, 1.0)


def calibrate_score_orientation(scores_val: np.ndarray, y_val: np.ndarray,
                                 component_name: str = "component") -> dict:
    """
    Empirically determines whether a [0,1]-normalized score is oriented
    correctly (higher score = more anomalous / label 1) by comparing
    ROC-AUC of the score AS-IS against ROC-AUC of (1 - score) on labeled
    validation data, and picking whichever orientation ranks better.

    This directly implements checks (1), (2), and (4) from the diagnostic
    protocol: "are higher scores always more anomalous", "should this
    component be inverted", and "AUC for score vs. AUC for (1-score)".

    The decision (and both AUC values, plus per-class means for check (3))
    is returned for logging/auditing -- MUST be computed on validation
    only, then frozen and applied identically to test via
    apply_orientation() to avoid test-label leakage.
    """
    result = {
        "component": component_name,
        "invert": False,
        "auc_as_is": float("nan"),
        "auc_inverted": float("nan"),
        "normal_mean": float(scores_val[y_val == 0].mean()) if (y_val == 0).any() else float("nan"),
        "attack_mean": float(scores_val[y_val == 1].mean()) if (y_val == 1).any() else float("nan"),
    }
    if len(set(y_val)) < 2:
        return result  # can't calibrate direction without both classes present

    auc_as_is = roc_auc_score(y_val, scores_val)
    auc_inverted = roc_auc_score(y_val, 1.0 - scores_val)
    result["auc_as_is"] = float(auc_as_is)
    result["auc_inverted"] = float(auc_inverted)
    result["invert"] = bool(auc_inverted > auc_as_is)
    return result


def apply_orientation(scores: np.ndarray, invert: bool) -> np.ndarray:
    """Applies a previously-decided orientation flip (from
    calibrate_score_orientation, computed on validation). Always freeze
    the decision on validation and apply the SAME decision to test --
    never re-decide per split, which would leak test labels into a
    pipeline design choice."""
    return (1.0 - scores) if invert else scores
