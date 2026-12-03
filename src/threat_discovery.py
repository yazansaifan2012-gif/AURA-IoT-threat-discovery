"""
AURA+++ — [3] Threat Discovery Layer (v4: multi-method, MANDATORY auto-selection)
======================================================================================
Diagnosis: on Edge-IIoT, AURA+++ still trails DINOSaur (Macro-F1 0.82 vs
0.86, ROC-AUC 0.87 vs 0.93, PR-AUC 0.73 vs 0.83). Root cause identified:
Threat Discovery was defaulting to GMM because validation labels were
never reaching the method-selection step at the actual call site used by
the comparison pipeline -- an optional Z_val/y_val parameter with a
silent GMM fallback meant the "automatic selection" mechanism from the
previous revision was never actually exercised there. Separately, Adaptive
Risk Fusion's weight search was landing on reconstruction=0.9 /
cluster=0.0 / discovery=0.1, which -- given discovery was stuck on GMM,
often the weakest candidate on this dataset's latent geometry -- meant the
framework effectively collapsed into a bare autoencoder detector.

This revision makes automatic selection MANDATORY, not optional:
Z_val and y_val are now REQUIRED arguments to fit_threat_discovery_baseline
with no default value and no fallback path. If a caller doesn't supply
labeled validation data, the function raises immediately rather than
silently defaulting to GMM. This is a deliberate breaking change to the
previous (optional-parameter) signature specifically to close the gap that
let GMM be silently selected without ever being compared to alternatives.

Five candidate discovery mechanisms are fit on the same (mostly normal)
AE-training latents; whichever wins on validation is used:

  1. GMM             -- energy (-log p(z)) + Mahalanobis-to-nearest-mode +
                         trust-margin blend. Strong when normal behavior
                         is well-described by a handful of Gaussian modes.
  2. kNN density      -- mean distance to k nearest neighbors in a
                         reference set of normal latents. Strong for
                         irregular, non-Gaussian normal manifolds.
  3. LOF              -- Local Outlier Factor (Breunig et al., 2000),
                         novelty mode; local density-ratio based. Strong
                         when normal density varies across regions of
                         latent space (multi-scale density).
  4. Hybrid GMM+kNN   -- simple average of (1) and (2)'s normalized scores.
  5. Hybrid GMM+LOF   -- simple average of (1) and (3)'s normalized scores.

Selection objective (validation only, via the UNCHANGED Decision Layer for
threshold calibration):

    0.35*MacroF1 + 0.35*ROC_AUC + 0.20*PR_AUC + 0.10*(1 - DetectionError)

whichever candidate maximizes this composite is selected -- always, every
run, no default and no shortcut back to GMM.
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor

DISCOVERY_METHODS = ("gmm", "knn", "lof", "hybrid_gmm_knn", "hybrid_gmm_lof", "lunar")
RAW_METHODS = ("lunar_raw", "iforest_raw", "knn_raw")   # v5: second view, fitted on standardised inputs
# v4: "lunar_raw" is LUNAR fitted on the standardised INPUT features instead of the latent
# vectors. It is only available when the caller passes X_baseline / X_val / X; the legacy
# callers (main.py, run_comparison*.py) do not, and for them the pool is unchanged.
# Journal revision (Oct 2026): reference-set cap for the neighbourhood candidates
# raised from 5,000 to 50,000 latent points, and LUNAR (Goodge et al., AAAI 2022;
# official PyOD implementation) added as a sixth validation-selected candidate.
REFERENCE_CAP = 50_000
LUNAR_CAP = 100_000


def _percentile_minmax(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _internal_calibration_split(Z: np.ndarray, frac: float = 0.8, seed: int = 42):
    """Splits Z_baseline into a fit subset and a calibration subset, used
    ONLY for computing unbiased baseline percentile statistics for kNN/LOF
    (querying a model against its own exact training points is biased --
    the nearest neighbor of a training point is itself, at distance 0).
    GMM does not need this since evaluating a fitted density model on its
    own training data is standard/unbiased for that purpose."""
    n = len(Z)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_fit = max(2, int(n * frac))
    return Z[idx[:n_fit]], Z[idx[n_fit:]] if n_fit < n else Z[idx[:n_fit]]


# ==========================================================================
# Candidate 1: GMM (v2 mechanism, unchanged)
# ==========================================================================
def _fit_gmm(Z_baseline: np.ndarray, n_components: int, reg_covar: float, seed: int) -> dict:
    gmm = GaussianMixture(
        n_components=n_components, covariance_type="full",
        reg_covar=reg_covar, random_state=seed, n_init=3, max_iter=200,
    )
    gmm.fit(Z_baseline)

    baseline_energy = -gmm.score_samples(Z_baseline)
    baseline_maha = _mahalanobis_to_nearest(Z_baseline, gmm)

    return {
        "gmm": gmm,
        "energy_lo": float(np.percentile(baseline_energy, 1)),
        "energy_hi": float(np.percentile(baseline_energy, 99)),
        "maha_lo": float(np.percentile(baseline_maha, 1)),
        "maha_hi": float(np.percentile(baseline_maha, 99)),
        "n_components": n_components,
    }


def _mahalanobis_to_nearest(Z: np.ndarray, gmm: GaussianMixture) -> np.ndarray:
    """Distance-to-nearest-mode under each mode's OWN covariance (not a
    shared/isotropic metric) -- this is what makes it shape-aware rather
    than a copy of the Euclidean cluster-distance signal."""
    means = gmm.means_               # (k, d)
    precisions = gmm.precisions_     # (k, d, d) for covariance_type='full'
    n, k = Z.shape[0], means.shape[0]
    dists = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        diff = Z - means[j]                      # (n, d)
        m2 = np.einsum("ij,jk,ik->i", diff, precisions[j], diff)
        dists[:, j] = np.sqrt(np.clip(m2, 0, None))
    return dists.min(axis=1)


def _trust_margin(Z: np.ndarray, gmm: GaussianMixture) -> np.ndarray:
    """Gap between top-1 and top-2 posterior mixture-responsibilities.
    Returned already in [0, 1] -- no normalization needed."""
    resp = gmm.predict_proba(Z)
    if resp.shape[1] == 1:
        return np.ones(Z.shape[0])
    sorted_resp = np.sort(resp, axis=1)[:, ::-1]
    return sorted_resp[:, 0] - sorted_resp[:, 1]


def _gmm_score(Z: np.ndarray, info: dict,
               w_energy: float = 0.40, w_maha: float = 0.35, w_uncertainty: float = 0.25) -> dict:
    gmm = info["gmm"]
    energy_raw = -gmm.score_samples(Z)
    energy_norm = _percentile_minmax(energy_raw, info["energy_lo"], info["energy_hi"])

    maha_raw = _mahalanobis_to_nearest(Z, gmm)
    maha_norm = _percentile_minmax(maha_raw, info["maha_lo"], info["maha_hi"])

    trust_margin = _trust_margin(Z, gmm)
    uncertainty = 1.0 - trust_margin

    combined = w_energy * energy_norm + w_maha * maha_norm + w_uncertainty * uncertainty
    combined = np.clip(combined, 0.0, 1.0)
    return {"combined": combined, "energy_norm": energy_norm, "maha_norm": maha_norm,
            "trust_margin": trust_margin, "uncertainty": uncertainty}


# ==========================================================================
# Candidate 2: kNN density (new)
# ==========================================================================
def _fit_knn(Z_baseline: np.ndarray, k: int, seed: int, max_reference: int = REFERENCE_CAP) -> dict:
    rng = np.random.default_rng(seed)
    reference = Z_baseline
    if len(Z_baseline) > max_reference:
        idx = rng.choice(len(Z_baseline), max_reference, replace=False)
        reference = Z_baseline[idx]

    nn = NearestNeighbors(n_neighbors=k).fit(reference)

    fit_subset, calib_subset = _internal_calibration_split(reference, seed=seed)
    calib_nn = NearestNeighbors(n_neighbors=min(k, len(fit_subset))).fit(fit_subset)
    calib_dists, _ = calib_nn.kneighbors(calib_subset)
    baseline_density = calib_dists.mean(axis=1)

    return {
        "nn": nn, "k": k,
        "density_lo": float(np.percentile(baseline_density, 1)),
        "density_hi": float(np.percentile(baseline_density, 99)),
    }


def _knn_score(Z: np.ndarray, info: dict) -> dict:
    dists, _ = info["nn"].kneighbors(Z)
    density_raw = dists.mean(axis=1)
    density_norm = _percentile_minmax(density_raw, info["density_lo"], info["density_hi"])
    return {"combined": density_norm, "density_norm": density_norm}


# ==========================================================================
# Candidate 3: LOF (new)
# ==========================================================================
def _fit_lof(Z_baseline: np.ndarray, k: int, seed: int, max_reference: int = REFERENCE_CAP) -> dict:
    rng = np.random.default_rng(seed)
    reference = Z_baseline
    if len(Z_baseline) > max_reference:
        idx = rng.choice(len(Z_baseline), max_reference, replace=False)
        reference = Z_baseline[idx]

    lof = LocalOutlierFactor(n_neighbors=k, novelty=True)
    lof.fit(reference)

    fit_subset, calib_subset = _internal_calibration_split(reference, seed=seed)
    calib_lof = LocalOutlierFactor(n_neighbors=min(k, len(fit_subset) - 1), novelty=True)
    calib_lof.fit(fit_subset)
    baseline_anomaly = -calib_lof.score_samples(calib_subset)

    return {
        "lof": lof, "k": k,
        "anomaly_lo": float(np.percentile(baseline_anomaly, 1)),
        "anomaly_hi": float(np.percentile(baseline_anomaly, 99)),
    }


def _lof_score(Z: np.ndarray, info: dict) -> dict:
    anomaly_raw = -info["lof"].score_samples(Z)
    anomaly_norm = _percentile_minmax(anomaly_raw, info["anomaly_lo"], info["anomaly_hi"])
    return {"combined": anomaly_norm, "anomaly_norm": anomaly_norm}


# ==========================================================================
# Candidate 4: Hybrid GMM + kNN
# ==========================================================================
def _hybrid_gmm_knn_score(gmm_out: dict, knn_out: dict, w_gmm: float = 0.5, w_knn: float = 0.5) -> dict:
    combined = np.clip(w_gmm * gmm_out["combined"] + w_knn * knn_out["combined"], 0.0, 1.0)
    return {"combined": combined}


# ==========================================================================
# Candidate 5: Hybrid GMM + LOF (new)
# ==========================================================================
def _hybrid_gmm_lof_score(gmm_out: dict, lof_out: dict, w_gmm: float = 0.5, w_lof: float = 0.5) -> dict:
    combined = np.clip(w_gmm * gmm_out["combined"] + w_lof * lof_out["combined"], 0.0, 1.0)
    return {"combined": combined}


# ==========================================================================
# Automatic method selection (validation-driven)
# ==========================================================================
def _composite_objective_on_validation(raw_scores: np.ndarray, y_val: np.ndarray) -> tuple:
    """Calibrates a threshold via the UNCHANGED Decision Layer
    (threat_decision.fit_thresholds_supervised / decide) and scores
    0.35*MacroF1 + 0.35*ROC_AUC + 0.20*PR_AUC + 0.10*(1 - DetectionError)."""
    from src.threat_decision import fit_thresholds_supervised, decide
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
    from src.baselines import detection_error as _detection_error

    lo, hi = np.percentile(raw_scores, 1), np.percentile(raw_scores, 99)
    norm = _percentile_minmax(raw_scores, lo, hi)

    thresholds = fit_thresholds_supervised(norm, y_val)
    y_pred, _ = decide(norm, thresholds)

    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    roc = float(roc_auc_score(y_val, norm))
    pr = float(average_precision_score(y_val, norm))
    det_err = float(_detection_error(y_val, norm))

    composite = 0.35 * macro_f1 + 0.35 * roc + 0.20 * pr + 0.10 * (1.0 - det_err)
    metrics = {"macro_f1": macro_f1, "roc_auc": roc, "pr_auc": pr, "detection_error": det_err}
    return composite, metrics


# ==========================================================================
# Candidate 6: LUNAR (journal revision) -- official PyOD implementation
# ==========================================================================
def _fit_lunar(Z_baseline: np.ndarray, seed: int, max_reference: int = LUNAR_CAP) -> dict:
    """Fits pyod.models.lunar.LUNAR on (a subsample of) the latent baseline and
    calibrates its score range on an internal held-out split, exactly like the
    kNN/LOF candidates. Returns None if PyOD's LUNAR is unavailable."""
    try:
        from pyod.models.lunar import LUNAR
    except Exception as ex:  # pragma: no cover
        print(f"[Threat Discovery] LUNAR candidate unavailable ({ex}); skipped.")
        return None
    rng = np.random.default_rng(seed)
    reference = Z_baseline
    if len(Z_baseline) > max_reference:
        reference = Z_baseline[rng.choice(len(Z_baseline), max_reference, replace=False)]
    if len(reference) < 50:
        return None
    fit_subset, calib_subset = _internal_calibration_split(reference, seed=seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass
    model = LUNAR(n_neighbours=min(5, len(fit_subset) - 1), verbose=0)
    model.fit(fit_subset)
    calib = np.asarray(model.decision_function(calib_subset), dtype=float)
    return {"model": model,
            "score_lo": float(np.percentile(calib, 1)),
            "score_hi": float(np.percentile(calib, 99))}


def _lunar_score(Z: np.ndarray, info: dict) -> dict:
    if info is None:
        return {"combined": np.zeros(len(Z)), "lunar_norm": np.zeros(len(Z))}
    raw = np.asarray(info["model"].decision_function(Z), dtype=float)
    norm = _percentile_minmax(raw, info["score_lo"], info["score_hi"])
    return {"combined": norm, "lunar_norm": norm}


def _fit_iforest_raw(X_baseline: np.ndarray, seed: int) -> dict:
    from sklearn.ensemble import IsolationForest
    fit_subset, calib_subset = _internal_calibration_split(X_baseline, seed=seed)
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(fit_subset)
    calib = -m.score_samples(calib_subset)
    return {"model": m, "score_lo": float(np.percentile(calib, 1)), "score_hi": float(np.percentile(calib, 99))}


def _iforest_raw_score(X: np.ndarray, info: dict) -> dict:
    raw = -info["model"].score_samples(X)
    norm = _percentile_minmax(raw, info["score_lo"], info["score_hi"])
    return {"combined": norm}


def _select_best_raw_method(raw_infos: dict, X_val: np.ndarray, y_val: np.ndarray):
    """v5: pick the raw-space view by the same composite objective, on the same validation rows."""
    scores = {}
    if raw_infos.get("lunar_raw") is not None:
        scores["lunar_raw"] = _lunar_score(X_val, raw_infos["lunar_raw"])["combined"]
    if raw_infos.get("iforest_raw") is not None:
        scores["iforest_raw"] = _iforest_raw_score(X_val, raw_infos["iforest_raw"])["combined"]
    if raw_infos.get("knn_raw") is not None:
        scores["knn_raw"] = _knn_score(X_val, raw_infos["knn_raw"])["combined"]
    log, best, best_j = [], None, -1.0
    for name in RAW_METHODS:
        if name not in scores:
            continue
        j, met = _composite_objective_on_validation(scores[name], y_val)
        log.append({"method": name, "composite": j, **met})
        if j > best_j:
            best, best_j = name, j
    print("[Threat Discovery] Raw-view search (same objective):")
    for e in log:
        print(f"    {e['method']:<16} composite={e['composite']:.4f}  macro_f1={e['macro_f1']:.4f}  "
              f"roc_auc={e['roc_auc']:.4f}  pr_auc={e['pr_auc']:.4f}{'  <-- selected' if e['method'] == best else ''}")
    return best, best_j, log


def _select_best_discovery_method(gmm_info: dict, knn_info: dict, lof_info: dict,
                                   Z_val: np.ndarray, y_val: np.ndarray, lunar_info: dict = None):
    gmm_out = _gmm_score(Z_val, gmm_info)
    knn_out = _knn_score(Z_val, knn_info)
    lof_out = _lof_score(Z_val, lof_info)
    lunar_out = _lunar_score(Z_val, lunar_info)
    hybrid_gmm_knn_out = _hybrid_gmm_knn_score(gmm_out, knn_out)
    hybrid_gmm_lof_out = _hybrid_gmm_lof_score(gmm_out, lof_out)

    candidate_scores = {
        "gmm": gmm_out["combined"], "knn": knn_out["combined"], "lof": lof_out["combined"],
        "hybrid_gmm_knn": hybrid_gmm_knn_out["combined"], "hybrid_gmm_lof": hybrid_gmm_lof_out["combined"],
        "lunar": lunar_out["combined"],
    }

    search_log = []
    best_method, best_composite = None, -1.0
    for name in DISCOVERY_METHODS:
        if name == "lunar" and lunar_info is None:
            continue
        composite, metrics = _composite_objective_on_validation(candidate_scores[name], y_val)
        search_log.append({"method": name, "composite": composite, **metrics})
        if composite > best_composite:
            best_method, best_composite = name, composite

    print("[Threat Discovery] Method search (validation, objective = "
          "0.35*MacroF1 + 0.35*ROC + 0.20*PR + 0.10*(1-DetectionError)):")
    for entry in search_log:
        marker = "  <-- selected" if entry["method"] == best_method else ""
        print(f"    {entry['method']:<16} composite={entry['composite']:.4f}  "
              f"macro_f1={entry['macro_f1']:.4f}  roc_auc={entry['roc_auc']:.4f}  "
              f"pr_auc={entry['pr_auc']:.4f}  detection_error={entry['detection_error']:.4f}{marker}")

    return best_method, best_composite, search_log


# ==========================================================================
# Public API (signatures preserved for backward compatibility with
# main.py / run_comparison.py / fusion_study.py)
# ==========================================================================
def fit_threat_discovery_baseline(Z_baseline: np.ndarray, Z_val: np.ndarray, y_val: np.ndarray,
                                   n_components: int = None, reg_covar: float = 1e-3,
                                   seed: int = 42, k_neighbors: int = 10,
                                   X_baseline: np.ndarray = None, X_val: np.ndarray = None) -> dict:
    """
    v4: when X_baseline and X_val (standardised input features) are given, a seventh
    candidate, LUNAR on the raw feature space, joins the pool.

    Fits all five candidate discovery mechanisms (GMM, kNN density, LOF,
    Hybrid GMM+kNN, Hybrid GMM+LOF) on Z_baseline (mostly-normal
    AE-training latents), then ALWAYS selects whichever candidate
    maximizes the composite validation objective (see module docstring).

    Z_val and y_val are REQUIRED, not optional -- there is no fallback to
    a fixed default method. y_val must contain both classes (0 and 1); if
    it does not, this raises a clear ValueError rather than silently
    picking an arbitrary method, since a meaningful selection is
    impossible without both classes present to score against.

    n_components: GMM component count (defaults to 4, capped by dataset size).
    k_neighbors: neighbor count shared by the kNN and LOF candidates.
    """
    if Z_val is None or y_val is None:
        raise ValueError(
            "[Threat Discovery] Z_val and y_val are required -- automatic method "
            "selection has no fallback and cannot run without labeled validation "
            "data. Pass the validation latents and labels explicitly."
        )
    if len(set(y_val)) < 2:
        raise ValueError(
            "[Threat Discovery] y_val must contain both classes (0 and 1) for "
            "automatic method selection to produce a meaningful choice; got "
            f"only {sorted(set(y_val))}. There is no fallback method -- fix the "
            "validation split rather than silently defaulting."
        )

    if n_components is None:
        n_components = 4
    n_components = max(1, min(n_components, len(Z_baseline) // 10 or 1))
    k_neighbors = max(1, min(k_neighbors, len(Z_baseline) - 1))

    gmm_info = _fit_gmm(Z_baseline, n_components, reg_covar, seed)
    knn_info = _fit_knn(Z_baseline, k_neighbors, seed)
    lof_info = _fit_lof(Z_baseline, k_neighbors, seed)
    lunar_info = _fit_lunar(Z_baseline, seed)

    selected_method, best_composite, search_log = _select_best_discovery_method(
        gmm_info, knn_info, lof_info, Z_val, y_val, lunar_info=lunar_info)

    # v5: second (raw-space) view, only when the caller provides the standardised inputs
    raw_infos, raw_method, raw_composite, raw_log = {}, None, float("nan"), []
    if X_baseline is not None and X_val is not None:
        raw_infos = {"lunar_raw": _fit_lunar(X_baseline, seed),
                     "iforest_raw": _fit_iforest_raw(X_baseline, seed),
                     "knn_raw": _fit_knn(X_baseline, k_neighbors, seed)}
        raw_method, raw_composite, raw_log = _select_best_raw_method(raw_infos, X_val, y_val)
        print(f"[Threat Discovery] Selected raw-view method: {raw_method} (composite={raw_composite:.4f})")

    print(f"[Threat Discovery] Selected method: {selected_method} "
          f"(composite={best_composite:.4f})")

    return {
        "method": selected_method,
        "gmm_info": gmm_info, "knn_info": knn_info, "lof_info": lof_info, "lunar_info": lunar_info,
        "raw_infos": raw_infos, "raw_method": raw_method, "raw_val_composite_score": raw_composite,
        "raw_search_log": raw_log,
        "n_components": n_components,   # preserved key: read directly by main.py's logging
        "k_neighbors": k_neighbors,
        "val_composite_score": best_composite,
        "search_log": search_log,
        # Backward-compat alias: some callers/diagnostics may still look for
        # baseline["gmm"] directly (the sub-dict is nested under gmm_info now).
        "gmm": gmm_info["gmm"],
    }


def compute_threat_discovery(Z: np.ndarray, baseline: dict, X: np.ndarray = None) -> dict:
    """
    Z must be latent embeddings from the (unchanged) Autoencoder. `baseline`
    comes from fit_threat_discovery_baseline(). Returns
    'threat_discovery_score' (the SELECTED method's score -- the only key
    read by main.py / run_comparison.py / fusion_study.py) plus every
    candidate method's individual score for inspection/diagnostics.
    """
    gmm_out = _gmm_score(Z, baseline["gmm_info"])
    knn_out = _knn_score(Z, baseline["knn_info"])
    lof_out = _lof_score(Z, baseline["lof_info"])
    lunar_out = _lunar_score(Z, baseline.get("lunar_info"))
    raw_view = None
    rm = baseline.get("raw_method")
    if rm is not None:
        if X is None:
            raise ValueError("[Threat Discovery] raw-view method selected but X was not passed to compute_threat_discovery")
        info = baseline["raw_infos"][rm]
        raw_view = (_lunar_score(X, info) if rm == "lunar_raw" else
                    _iforest_raw_score(X, info) if rm == "iforest_raw" else _knn_score(X, info))["combined"]
    hybrid_gmm_knn_out = _hybrid_gmm_knn_score(gmm_out, knn_out)
    hybrid_gmm_lof_out = _hybrid_gmm_lof_score(gmm_out, lof_out)

    scores_by_method = {
        "gmm": gmm_out["combined"], "knn": knn_out["combined"], "lof": lof_out["combined"],
        "hybrid_gmm_knn": hybrid_gmm_knn_out["combined"], "hybrid_gmm_lof": hybrid_gmm_lof_out["combined"],
        "lunar": lunar_out["combined"],
    }

    threat_discovery_score = scores_by_method[baseline["method"]]

    return {
        "threat_discovery_score": threat_discovery_score,
        "raw_discovery_score": raw_view,           # v5 second view (None for legacy callers)
        "selected_method": baseline["method"], "selected_raw_method": rm,
        "gmm_score": gmm_out["combined"], "knn_score": knn_out["combined"],
        "lof_score": lof_out["combined"], "lunar_score": lunar_out["combined"],
        "hybrid_gmm_knn_score": hybrid_gmm_knn_out["combined"],
        "hybrid_gmm_lof_score": hybrid_gmm_lof_out["combined"],
        # Legacy GMM sub-signal keys, kept for backward-compat diagnostics:
        "energy_score": gmm_out["energy_norm"], "mahalanobis_distance": gmm_out["maha_norm"],
        "trust_margin": gmm_out["trust_margin"], "uncertainty": gmm_out["uncertainty"],
    }
