"""
AURA+++ — [4] Adaptive Risk Fusion
=====================================================
Backward compatibility: `adaptive_risk_fusion()` and
`fit_fusion_weights_supervised()` are UNCHANGED in behavior from v2 and
remain fully usable on their own (any existing caller keeps working).

Diagnosis note (why direction calibration upstream matters here)
--------------------------------------------------------------------
`fit_fusion_weights_supervised()` grid-searches weights on the simplex
{w_r + w_c + w_e = 1, all >= 0} -- it can never assign a NEGATIVE weight.
If a component's raw ranking is inverted relative to the label (higher
score correlates with NORMAL instead of ATTACK), the only thing this
non-negative search can do with that component is drive its weight to 0
-- it can't "flip" it to make use of the (real, but backwards) signal it
carries. This is almost certainly why `w_evolution` / `w_discovery` has
been observed collapsing to 0 in earlier runs even when the underlying
component wasn't actually uninformative, just possibly mis-oriented.

Fixing this belongs UPSTREAM of fusion (see main.py's use of
reconstruction_error.calibrate_score_orientation / apply_orientation,
applied to r, c, and e before they ever reach this module) -- by the time
signals arrive here they should already be oriented so "higher = more
anomalous" holds for all three, which is what makes the non-negative
weight search valid in the first place. This module's fusion logic itself
is UNCHANGED; what's added below is diagnostic instrumentation
(per-component AUC and per-class means, requirements 3 and 4 from the
diagnostic protocol) so any remaining orientation/separability issue is
immediately visible in the fusion step's own log output, not just
inferred indirectly from the final Macro-F1/ROC-AUC gap.

New in v2 (unchanged from the previous revision): two additional,
still-lightweight and fully interpretable fusion strategies:

  * `confidence_gated_fusion` (default, recommended): closed-form adaptive
    gating -- NO trained parameters. Each of the three [0,1]-normalized
    signals is scaled, PER SAMPLE, by an analytic confidence proxy (how
    far that sample's score sits from the maximally-ambiguous midpoint
    0.5). A signal near 0 or 1 is a confident vote either way; a signal
    near 0.5 carries little information for that specific sample and is
    down-weighted for it, without ever being hidden -- every component,
    gate, and effective weight is returned for full transparency. Global
    base weights (interpretable, from fit_fusion_weights_supervised) set
    the overall importance of each component; gating only modulates them
    per-sample.

  * `fit_logistic_fusion` / `apply_logistic_fusion` ("tiny MLP" candidate,
    kept for backward compatibility, no longer the default behavior of
    mode="logistic" -- see FUSION STUDY note below): a 3-input logistic
    regression fit with its OWN coefficients over (r, c, e). Still
    available as a function, just not wired to --fusion_mode logistic
    anymore.

FUSION STUDY (gated vs. linear vs. logistic ablation)
----------------------------------------------------------
Added: `sigmoid_fusion()`. --fusion_mode logistic now means EXACTLY
F = sigmoid(w_r*r + w_c*c + w_e*e), using the SAME base_weights as
--fusion_mode linear (from fit_fusion_weights_supervised) -- NOT a
separately-fit classifier with its own coefficients (that behavior is
still available via fit_logistic_fusion/apply_logistic_fusion directly,
just no longer the default dispatch for mode="logistic").

This redefinition is deliberate and is the whole point of the fusion
study: sigmoid() is a strictly monotonic increasing function, so
sigmoid(linear_combination) preserves the RANK ORDER of samples exactly.
This makes 'logistic' mode mathematically a monotonic reparameterization
of 'linear' mode -- ROC-AUC, PR-AUC, FPR@95TPR, and Detection Error
(all rank-based / threshold-sweep metrics) are theoretically IDENTICAL
between 'linear' and 'logistic' up to floating-point/threshold-grid
resolution noise. Only Macro-F1 (evaluated at ONE specific threshold) can
differ at all, and only by a negligible amount from grid discretization.

That is precisely what makes this three-way split diagnostic: if 'gated'
mode's ROC-AUC/FPR@95TPR are meaningfully WORSE than BOTH 'linear' AND
'logistic' (which should closely match each other), that isolates the
cause to gated fusion's PER-SAMPLE, NON-MONOTONIC reweighting
specifically -- not to "using a nonlinear/probabilistic combination" in
general, since sigmoid is nonlinear too but still monotonic and therefore
still ranking-preserving. See fusion_study.py for the experiment that
runs all three modes under identical weights/thresholds and reports this
comparison directly.

Both preserve the "keep risk components visible" requirement: no fusion
mode here ever discards r, c, or e -- they're always returned alongside
the fused score for inspection/logging/plotting.
"""

import numpy as np
from itertools import product


# ==========================================================================
# Diagnostics (NEW): per-component separability report
# ==========================================================================
def component_separability_report(r: np.ndarray, c: np.ndarray, e: np.ndarray,
                                    y_val: np.ndarray) -> dict:
    """
    Reports, per component, ROC-AUC and per-class means -- requirements
    (3) and (4) of the diagnostic protocol -- computed on whatever
    orientation the components arrive in (they should already be
    direction-calibrated by the time they reach fusion; see main.py).
    An AUC noticeably below 0.5 here, even after upstream calibration,
    would indicate the calibration step itself was skipped or mis-applied
    for that component -- this report exists so that failure mode is
    immediately visible rather than only showing up in the final metrics.
    """
    from sklearn.metrics import roc_auc_score

    report = {}
    for name, x in (("reconstruction", r), ("cluster_distance", c), ("evolution_or_discovery", e)):
        entry = {
            "normal_mean": float(x[y_val == 0].mean()) if (y_val == 0).any() else float("nan"),
            "attack_mean": float(x[y_val == 1].mean()) if (y_val == 1).any() else float("nan"),
        }
        if len(set(y_val)) > 1:
            entry["roc_auc"] = float(roc_auc_score(y_val, x))
        else:
            entry["roc_auc"] = float("nan")
        report[name] = entry

    print("[Risk Fusion] Component separability report (validation, post-orientation):")
    for name, entry in report.items():
        print(f"    {name}: ROC-AUC={entry['roc_auc']:.4f} | "
              f"normal_mean={entry['normal_mean']:.4f} | attack_mean={entry['attack_mean']:.4f}")
    return report


# ==========================================================================
# v1/v2 fusion mechanics — UNCHANGED
# ==========================================================================
def _entropy_weight(x: np.ndarray, eps: float = 1e-12) -> float:
    """Higher spread (normalized Shannon entropy of the histogram) => the
    signal is more discriminative in the current context => higher weight."""
    hist, _ = np.histogram(x, bins=20, range=(0, 1), density=False)
    p = hist / (hist.sum() + eps)
    p = p[p > 0]
    ent = -(p * np.log(p + eps)).sum()
    max_ent = np.log(len(p)) if len(p) > 1 else 1.0
    norm_ent = ent / (max_ent + eps)
    # informative signals have LOW entropy (concentrated, bimodal separation)
    # so weight = 1 - normalized_entropy
    return float(1.0 - norm_ent + eps)


def adaptive_risk_fusion(r: np.ndarray, c: np.ndarray, e: np.ndarray,
                          weights: dict = None):
    """
    All three inputs must already be normalized to [0, 1] AND correctly
    oriented (higher = more anomalous) -- see
    reconstruction_error.calibrate_score_orientation / apply_orientation,
    applied upstream in main.py. If `weights` is provided (e.g. from
    fit_fusion_weights_supervised) it is used directly; otherwise falls
    back to unsupervised entropy weighting.
    """
    if weights is None:
        w_r = _entropy_weight(r)
        w_c = _entropy_weight(c)
        w_e = _entropy_weight(e)
        total = w_r + w_c + w_e + 1e-12
        w_r, w_c, w_e = w_r / total, w_c / total, w_e / total
    else:
        w_r, w_c, w_e = weights["w_reconstruction"], weights["w_cluster_distance"], weights["w_evolution"]

    fused = w_r * r + w_c * c + w_e * e
    fused = np.clip(fused, 0.0, 1.0)
    return fused, {"w_reconstruction": w_r, "w_cluster_distance": w_c, "w_evolution": w_e}


ALL_FUSION_COMPONENTS = ("reconstruction", "cluster", "discovery")
_COMPONENT_WEIGHT_KEY = {"reconstruction": "w_reconstruction", "cluster": "w_cluster_distance",
                         "discovery": "w_evolution"}


def fit_fusion_weights_supervised(r: np.ndarray, c: np.ndarray, e: np.ndarray,
                                   y_val: np.ndarray, grid_step: float = 0.1,
                                   metric: str = "macro_f1", active_components=None):
    """Coarse grid search over the NON-NEGATIVE weight simplex
    {w_r + w_c + w_e = 1, all >= 0}, scoring each candidate fusion by the
    BEST achievable Macro-F1 at its own optimal threshold. NOTE: this
    search cannot assign negative weights, so it can only down-weight an
    inverted component to 0 -- it cannot flip it. Components MUST already
    be direction-calibrated (oriented so higher = more anomalous) before
    reaching this function for the search to be meaningful; see main.py.

    active_components: optional subset of {"reconstruction", "cluster",
    "discovery"} (any iterable, e.g. a list or tuple). Defaults to None,
    which means all three -- and produces OUTPUT IDENTICAL to the
    original three-component-only implementation of this function (same
    `steps` grid, same `product(steps, steps)` iteration order over
    (w_r, w_c) with w_e derived from the simplex constraint, same
    first-encountered-maximum tie-breaking), so every existing caller
    that does not pass this argument is completely unaffected.

    When active_components names fewer than three signals, this is NOT a
    different optimizer: it is the SAME grid-search procedure, over the
    SAME objective (find_optimal_threshold, unchanged), generalized so
    the free grid dimensions equal (number of active components - 1)
    instead of being hardcoded to 2 -- the same principle that makes
    (w_r, w_c) free and w_e = 1 - w_r - w_c derived in the three-component
    case, applied to however many signals are actually active. Any
    component NOT in active_components is fixed at weight exactly 0.0 and
    is never varied by the search -- it is excluded from optimization,
    not merely permitted to reach zero.
    """
    from itertools import product as _product
    from src.evaluation import find_optimal_threshold

    if active_components is None:
        active_components = ALL_FUSION_COMPONENTS
    active_components = list(active_components)
    invalid = [comp for comp in active_components if comp not in ALL_FUSION_COMPONENTS]
    if invalid or not (1 <= len(active_components) <= 3):
        raise ValueError(f"active_components must be a non-empty subset of {ALL_FUSION_COMPONENTS}, "
                          f"got {active_components!r}")
    inactive_components = [comp for comp in ALL_FUSION_COMPONENTS if comp not in active_components]

    signals = {"reconstruction": r, "cluster": c, "discovery": e}
    steps = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 2)
    n_active = len(active_components)

    if n_active == 1:
        candidates = [(1.0,)]
    else:
        candidates = []
        for combo in _product(steps, repeat=n_active - 1):
            last = round(1.0 - sum(combo), 2)
            if last < 0 or last > 1.0:
                continue
            candidates.append(combo + (last,))

    best = {"score": -1.0, "weights": {"w_reconstruction": 0.0, "w_cluster_distance": 0.0, "w_evolution": 0.0}}
    for combo in candidates:
        weights = {"w_reconstruction": 0.0, "w_cluster_distance": 0.0, "w_evolution": 0.0}
        fused = np.zeros_like(r)
        for comp, w in zip(active_components, combo):
            weights[_COMPONENT_WEIGHT_KEY[comp]] = float(w)
            fused = fused + float(w) * signals[comp]

        _, best_metric_val = find_optimal_threshold(y_val, fused, metric=metric)
        if best_metric_val > best["score"]:
            best = {"score": best_metric_val, "weights": weights}

    disabled_note = f" (disabled: {inactive_components})" if inactive_components else ""
    print(f"[Risk Fusion] Supervised weight search{disabled_note}: best {metric}={best['score']:.4f} "
          f"at weights={best['weights']}")
    return best["weights"], best["score"]


# ==========================================================================
# v2 — confidence-aware adaptive gating (default fusion mode) — UNCHANGED
# ==========================================================================
def _confidence_gate(x: np.ndarray) -> np.ndarray:
    """Per-sample analytic confidence: distance of the (already [0,1]-
    normalized) score from the maximally-ambiguous midpoint 0.5, rescaled
    to [0, 1]. Values near 0 or 1 = confident vote either way; values near
    0.5 = little discriminative information for THAT sample from THAT
    signal. No trained parameters -- purely a closed-form transform, so it
    stays fully interpretable and adds no model complexity."""
    return np.abs(x - 0.5) * 2.0


def confidence_gated_fusion(r: np.ndarray, c: np.ndarray, e: np.ndarray, base_weights: dict):
    """
    Adaptive gating fusion: each normalized signal is scaled per-sample by
    its own analytic confidence, combined with the supplied GLOBAL base
    weights (typically from fit_fusion_weights_supervised, so the overall
    relative importance of each component is still a single calibrated,
    reportable number), then renormalized per-sample so the fused score
    stays in [0, 1].

    Every intermediate quantity (gates, effective per-sample weights, mean
    effective weights) is returned for transparency -- no component of the
    risk score is ever hidden inside a black box.
    """
    g_r, g_c, g_e = _confidence_gate(r), _confidence_gate(c), _confidence_gate(e)
    w_r = base_weights["w_reconstruction"]
    w_c = base_weights["w_cluster_distance"]
    w_e = base_weights["w_evolution"]

    eff_r, eff_c, eff_e = w_r * g_r, w_c * g_c, w_e * g_e
    total = eff_r + eff_c + eff_e + 1e-12
    eff_r, eff_c, eff_e = eff_r / total, eff_c / total, eff_e / total

    fused = eff_r * r + eff_c * c + eff_e * e
    fused = np.clip(fused, 0.0, 1.0)

    diagnostics = {
        "mode": "confidence_gated",
        "base_weights": base_weights,
        "mean_effective_weights": {
            "w_reconstruction": float(eff_r.mean()),
            "w_cluster_distance": float(eff_c.mean()),
            "w_evolution": float(eff_e.mean()),
        },
    }
    return fused, diagnostics


# ==========================================================================
# v3 — FUSION STUDY: fixed-weight sigmoid fusion (new)
# ==========================================================================
def sigmoid_fusion(r: np.ndarray, c: np.ndarray, e: np.ndarray, weights: dict):
    """
    F = sigmoid(w_r*r + w_c*c + w_e*e), using the SAME fixed global
    weights as adaptive_risk_fusion (linear mode) -- deliberately NOT a
    separately-trained classifier. Because sigmoid() is strictly
    monotonic, this is a rank-order-preserving reparameterization of the
    linear combination: it exists specifically to test whether squashing
    the score into a bounded, probability-like range (without introducing
    any PER-SAMPLE reweighting) affects ranking metrics -- it should not,
    by construction. See the module docstring's "FUSION STUDY" note.
    """
    w_r = weights["w_reconstruction"]
    w_c = weights["w_cluster_distance"]
    w_e = weights["w_evolution"]

    z = w_r * r + w_c * c + w_e * e
    fused = 1.0 / (1.0 + np.exp(-z))
    return fused, {"w_reconstruction": w_r, "w_cluster_distance": w_c, "w_evolution": w_e}


# ==========================================================================
# v4 — rank_preserving fusion: blends linear (ranking-preserving) and
# gated (threshold-sharp) scores, with automatic lambda search on validation
# ==========================================================================
"""
RANK-PRESERVING FUSION -- rationale
--------------------------------------
Diagnosis (from the fusion study): confidence_gated_fusion improves
Macro-F1/Detection Error at ONE calibrated threshold, but its per-sample,
non-monotonic reweighting degrades global ranking metrics (ROC-AUC,
FPR@95TPR) relative to a plain linear combination -- confirmed by
comparing 'gated' against 'linear'/'logistic' (the latter two being
mathematically rank-equivalent to each other).

Rather than choosing ranking OR threshold-sharpness, rank_preserving_fusion
blends the two score types directly:

    score_linear = w_r*r + w_c*c + w_e*e            (pure linear -- best ranking)
    score_gated  = confidence_gated_fusion(...)       (existing gated fusion)
    final_score  = lambda * score_linear + (1 - lambda) * score_gated

lambda=1.0 recovers pure linear (best ranking, weaker threshold-level
performance); lambda=0.0 recovers pure gated (best threshold-level
performance, weaker ranking). Intermediate lambda trades off between them
CONTINUOUSLY, rather than forcing an all-or-nothing choice between the two
existing modes.

lambda is not fixed -- it is searched automatically on VALIDATION ONLY
over the candidate grid {0.3, 0.5, 0.7}, selecting whichever value
maximizes the composite objective:

    0.4*MacroF1 + 0.3*ROC_AUC + 0.2*PR_AUC + 0.1*(1 - DetectionError)

This composite explicitly balances threshold-level classification quality
(Macro-F1, weighted highest since it's the primary deployment metric) with
ranking quality (ROC-AUC, PR-AUC) and worst-case error tradeoff (Detection
Error), so the selected lambda reflects a genuine multi-metric balance
rather than optimizing any single number at the expense of the others.
"""

RANK_PRESERVING_LAMBDAS = (0.3, 0.5, 0.7)


def rank_preserving_fusion(r: np.ndarray, c: np.ndarray, e: np.ndarray,
                            weights: dict, lam: float):
    """
    final_score = lam * score_linear + (1 - lam) * score_gated

    score_linear = adaptive_risk_fusion(r, c, e, weights)  [monotonic, ranking-preserving]
    score_gated  = confidence_gated_fusion(r, c, e, weights)  [existing gated fusion]

    Both sub-scores use the SAME fixed global weights, so lambda is the
    ONLY thing varying between calls -- the ablation is clean.
    """
    score_linear, _ = adaptive_risk_fusion(r, c, e, weights=weights)
    score_gated, _ = confidence_gated_fusion(r, c, e, weights)

    final = lam * score_linear + (1.0 - lam) * score_gated
    final = np.clip(final, 0.0, 1.0)

    info = {"lambda": float(lam), "w_reconstruction": weights["w_reconstruction"],
            "w_cluster_distance": weights["w_cluster_distance"], "w_evolution": weights["w_evolution"]}
    return final, info


def _composite_objective(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> tuple:
    """0.4*MacroF1 + 0.3*ROC_AUC + 0.2*PR_AUC + 0.1*(1 - DetectionError),
    plus the individual metrics for logging/auditing."""
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
    from src.baselines import detection_error as _detection_error

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if len(set(y_true)) > 1:
        roc = float(roc_auc_score(y_true, scores))
        pr = float(average_precision_score(y_true, scores))
        det_err = float(_detection_error(y_true, scores))
    else:
        roc, pr, det_err = float("nan"), float("nan"), float("nan")

    composite = 0.4 * macro_f1 + 0.3 * roc + 0.2 * pr + 0.1 * (1.0 - det_err)
    metrics = {"macro_f1": macro_f1, "roc_auc": roc, "pr_auc": pr, "detection_error": det_err}
    return composite, metrics


def select_lambda_rank_preserving(r_val: np.ndarray, c_val: np.ndarray, e_val: np.ndarray,
                                   y_val: np.ndarray, weights: dict,
                                   lambdas: tuple = RANK_PRESERVING_LAMBDAS):
    """
    Searches lambda in `lambdas` (default {0.3, 0.5, 0.7}) on VALIDATION
    ONLY, selecting whichever maximizes the composite objective (see
    module docstring above). For each candidate lambda, a fresh operating
    threshold is fit via threat_decision.fit_thresholds_supervised
    (UNCHANGED Decision Layer, same methodology as every other fusion
    mode) on that lambda's validation score, since the score distribution
    shifts with lambda. Test data is never touched during this search.
    """
    from src.threat_decision import fit_thresholds_supervised, decide

    best = {"lambda": lambdas[0], "composite": -1.0, "metrics": None}
    search_log = []

    for lam in lambdas:
        fused_val, _ = rank_preserving_fusion(r_val, c_val, e_val, weights, lam)
        thresholds = fit_thresholds_supervised(fused_val, y_val)
        y_pred, _ = decide(fused_val, thresholds)
        composite, metrics = _composite_objective(y_val, y_pred, fused_val)

        search_log.append({"lambda": lam, "composite": composite, **metrics})
        if composite > best["composite"]:
            best = {"lambda": lam, "composite": composite, "metrics": metrics}

    print("[Risk Fusion] rank_preserving lambda search (validation only):")
    for entry in search_log:
        marker = "  <-- selected" if entry["lambda"] == best["lambda"] else ""
        print(f"    lambda={entry['lambda']:.1f}  composite={entry['composite']:.4f}  "
              f"macro_f1={entry['macro_f1']:.4f}  roc_auc={entry['roc_auc']:.4f}  "
              f"pr_auc={entry['pr_auc']:.4f}  detection_error={entry['detection_error']:.4f}{marker}")

    return best["lambda"], best["composite"], search_log


# ==========================================================================
# v2 — tiny interpretable logistic-regression fusion (kept, not the
# default dispatch for mode="logistic" anymore -- see sigmoid_fusion above)
# ==========================================================================
def fit_logistic_fusion(r: np.ndarray, c: np.ndarray, e: np.ndarray, y_val: np.ndarray):
    """A 3-input logistic regression (4 parameters: 3 coefficients + bias)
    over (r, c, e), with its OWN fitted coefficients (not necessarily
    equal to the linear/gated base weights). Still available directly for
    callers who want a separately-optimized fusion classifier; no longer
    what --fusion_mode logistic invokes by default (see sigmoid_fusion).
    Note: unlike the non-negative grid search above, logistic-regression
    coefficients CAN be negative, so this mode is naturally robust to a
    mis-oriented component even without upstream calibration -- useful as
    a cross-check.
    """
    from sklearn.linear_model import LogisticRegression

    X = np.column_stack([r, c, e])
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y_val)

    coefs = clf.coef_[0]
    abs_coefs = np.abs(coefs)
    norm_coefs = abs_coefs / (abs_coefs.sum() + 1e-12)
    weights = {"w_reconstruction": float(norm_coefs[0]),
               "w_cluster_distance": float(norm_coefs[1]),
               "w_evolution": float(norm_coefs[2])}
    print(f"[Risk Fusion] Tiny logistic fusion coefficients (normalized): {weights} "
          f"| raw signed coefficients: r={coefs[0]:.3f} c={coefs[1]:.3f} e={coefs[2]:.3f} "
          f"(a large negative raw coefficient here, after upstream orientation "
          f"calibration, would indicate that component is still inverted)")
    return clf, weights


def apply_logistic_fusion(clf, r: np.ndarray, c: np.ndarray, e: np.ndarray) -> np.ndarray:
    X = np.column_stack([r, c, e])
    return clf.predict_proba(X)[:, 1]


# ==========================================================================
# v2 — orchestrator used by main.py (keeps main.py's wiring to one call)
# ==========================================================================
def fit_and_apply_fusion(r_val, c_val, e_val, y_val, r_test, c_test, e_test,
                          mode: str = "gated", metric: str = "macro_f1", active_components=None):
    """
    mode:
      "linear"          -> fit_fusion_weights_supervised + adaptive_risk_fusion
                            (global static, non-negative weights).
      "gated"            -> same base weights + confidence_gated_fusion (default).
      "logistic"         -> same base weights + sigmoid_fusion: F = sigmoid(w_r*r
                             + w_c*c + w_e*e). A monotonic reparameterization of
                             'linear', included specifically to isolate whether
                             non-linearity alone (vs. gated's per-sample,
                             non-monotonic reweighting) affects ranking metrics.
      "rank_preserving"  -> same base weights + rank_preserving_fusion:
                             F = lambda*linear + (1-lambda)*gated, with lambda
                             auto-searched on validation over {0.3, 0.5, 0.7}
                             to maximize 0.4*MacroF1 + 0.3*ROC_AUC + 0.2*PR_AUC
                             + 0.1*(1-DetectionError). Blends gated's
                             threshold-level sharpness with linear's ranking
                             quality instead of choosing one or the other.

    active_components: optional subset of {"reconstruction", "cluster",
    "discovery"}, passed straight through to fit_fusion_weights_supervised
    (see that function's docstring). Defaults to None (all three,
    identical to every prior call site's behavior). This is the SAME
    top-level entry point Full AURA itself calls (main.py /
    run_comparison.py) -- feature-removal-style experiments that want to
    disable a component should call THIS function with active_components
    set, rather than any separate optimizer, so every experiment provably
    shares one unified adaptive optimization pipeline.

    Returns (fused_val, fused_test, info_dict). info_dict always contains
    a "weights" entry with the same {w_reconstruction, w_cluster_distance,
    w_evolution} schema regardless of mode, plus a "separability_report"
    entry (see component_separability_report above) for diagnostics.
    """
    separability_report = component_separability_report(r_val, c_val, e_val, y_val)

    base_weights, val_score = fit_fusion_weights_supervised(
        r_val, c_val, e_val, y_val, metric=metric, active_components=active_components)

    if mode == "linear":
        fused_val, weights = adaptive_risk_fusion(r_val, c_val, e_val, weights=base_weights)
        fused_test, _ = adaptive_risk_fusion(r_test, c_test, e_test, weights=base_weights)
        info = {"mode": "linear", "weights": weights, "val_score": val_score}

    elif mode == "logistic":
        fused_val, weights = sigmoid_fusion(r_val, c_val, e_val, base_weights)
        fused_test, _ = sigmoid_fusion(r_test, c_test, e_test, base_weights)
        info = {"mode": "logistic", "weights": weights, "val_score": val_score}

    elif mode == "rank_preserving":
        best_lambda, best_composite, search_log = select_lambda_rank_preserving(
            r_val, c_val, e_val, y_val, base_weights)
        fused_val, _ = rank_preserving_fusion(r_val, c_val, e_val, base_weights, best_lambda)
        fused_test, _ = rank_preserving_fusion(r_test, c_test, e_test, base_weights, best_lambda)
        info = {"mode": "rank_preserving", "weights": base_weights, "lambda": best_lambda,
                "val_composite_score": best_composite, "lambda_search_log": search_log,
                "val_score": val_score}

    else:  # "gated" (default)
        fused_val, diag = confidence_gated_fusion(r_val, c_val, e_val, base_weights)
        fused_test, _ = confidence_gated_fusion(r_test, c_test, e_test, base_weights)
        info = {"mode": "gated", "weights": base_weights,
                "mean_effective_weights": diag["mean_effective_weights"], "val_score": val_score}

    info["separability_report"] = separability_report
    return fused_val, fused_test, info
