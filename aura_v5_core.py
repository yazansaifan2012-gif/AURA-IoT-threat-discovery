r"""
aura_v4_core.py
===============
Shared core for the AURA v4 study (journal revision, Oct 2026). v4 = v3 pool +
  (a) SELECTION / CALIBRATION SPLIT. The validation window is split once per seed
      into V_sel (all attack rows + half of the benign rows) and V_cal (the other
      benign half). Orientation, detector selection, cluster refinement, fusion
      weights and the AURA-S threshold are fitted on V_sel ONLY; the conformal
      references A and B are the two halves of V_cal. The score function is
      therefore fixed independently of the calibration rows, which is what the
      split-conformal validity argument requires.
  (b) STOUFFER COMBINATION as a second p-value merging rule (E_k = Phi^{-1}(1-p_k)),
      searched with the same composite weights, reported beside the Fisher-type sum.
  (c) PER-SEED DUMPS of p_T and labels on every test window (alpha-vs-FPR curve),
      and of the selected detector, K, orientations and weights.

Two changes to AURA, both motivated by diagnosed weaknesses and both fitted on
validation data only:

  (1) COMPOSITE-OBJECTIVE FUSION WEIGHTS.
      v1 selects the Threat Discovery detector with the composite objective
          J = 0.35*MacroF1 + 0.35*ROC-AUC + 0.20*PR-AUC + 0.10*(1 - DetectionError)
      but fits the fusion weights on Macro-F1 alone. v2 fits the weights on the
      SAME J, so detector selection and evidence weighting optimise one objective.
      (Macro-F1 inside J uses the exact best validation threshold.)

  (2) CONFORMAL, BENIGN-ANCHORED CALIBRATION.
      Every evidence score s_k is turned into a split-conformal p-value against
      held-out benign validation flows,  p_k(x) = (1 + #{benign ref >= s_k(x)}) / (n + 1),
      fused as  T(x) = sum_k w_k * (-log p_k(x))  (weighted Fisher-type statistic),
      and T is converted again to a conformal p-value p_T against a SECOND,
      disjoint benign split. An alarm is raised when p_T <= alpha with alpha fixed
      in advance (0.05 and 0.01), which bounds the benign false-alarm rate
      without reference to which attack families were seen in validation.
      Re-calibration under drift needs only recent traffic, no labels: the two
      benign reference sets are rebuilt from an unlabelled recent window.

Variants produced per seed (all from ONE trained representation):
  V0_B3         v1 AURA exactly as in the paper revision (normalised space,
                Macro-F1 weights, supervised Macro-F1 threshold) -- replica check.
  V1_comp       normalised space, composite-objective weights, supervised threshold.
  V2_conf_S     conformal space, composite weights, supervised threshold on T.
  V2_conf_C05   conformal space, composite weights, conformal threshold alpha=0.05.
  V2_conf_C01   same, alpha = 0.01.
Ablation under V1 and V2 (no retraining needed): w/o reconstruction, w/o
cluster distance, w/o threat discovery, equal weights, best single component.
Oracle diagnostic: best Macro-F1 achievable with a threshold chosen ON TEST
(reported as an upper bound only, never as a result).

Nothing in this file looks at test labels except the final metric computation
and the clearly labelled oracle diagnostic.
"""
import itertools
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             f1_score, recall_score, precision_score, balanced_accuracy_score)
from scipy.stats import norm as _norm

from src.autoencoder import train_autoencoder
from src.reconstruction_error import (compute_reconstruction_error, normalize_scores,
                                      calibrate_score_orientation, apply_orientation)
from src.latent_extraction import extract_latent
from src.cluster_distance import compute_cluster_distance
from src.threat_discovery import compute_threat_discovery
from src.risk_fusion import fit_and_apply_fusion, adaptive_risk_fusion
from src.threat_decision import fit_thresholds_supervised, decide
from src.baselines import fpr_at_95_tpr, detection_error

COMPONENTS = ("r", "c", "d", "x")     # reconstruction, cluster distance, latent discovery, raw-view discovery (v5)
V0_COMPONENTS = ("r", "c", "d")       # the previous three-signal fusion (replica row)
W_KEYS = {"r": "w_reconstruction", "c": "w_cluster_distance", "d": "w_evolution"}
ALPHAS = (0.05, 0.01)
COMPOSITE = (0.35, 0.35, 0.20, 0.10)  # identical to the Threat Discovery selection objective


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def best_macro_f1(y, s):
    """Exact best Macro-F1 over all thresholds 'predict 1 if s >= t'. O(n log n)."""
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    n = len(y); P = int(y.sum()); N = n - P
    if P == 0 or N == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    idx = np.r_[np.nonzero(np.diff(ss))[0], n - 1]
    tp_i, fp_i = tp[idx].astype(float), fp[idx].astype(float)
    fn_i, tn_i = P - tp_i, N - fp_i
    f1p = 2 * tp_i / np.maximum(2 * tp_i + fp_i + fn_i, 1e-12)
    f1n = 2 * tn_i / np.maximum(2 * tn_i + fn_i + fp_i, 1e-12)
    mf = 0.5 * (f1p + f1n)
    k = int(np.argmax(mf))
    mf_none = 0.5 * (2 * N / (2 * N + P))   # predict all normal
    if mf_none > mf[k]:
        return float(mf_none), float(np.inf)
    return float(mf[k]), float(ss[idx[k]])


def composite(y, s):
    """J = 0.35*bestMacroF1 + 0.35*ROC + 0.20*PR + 0.10*(1-DE), all on (y, s)."""
    a, b, c, d = COMPOSITE
    mf, _ = best_macro_f1(y, s)
    roc = roc_auc_score(y, s)
    pr = average_precision_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    de = float(np.min(0.5 * (fpr + 1 - tpr)))
    return a * mf + b * roc + c * pr + d * (1 - de)


def full_metrics(y, score, pred):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(int)
    two = len(set(y.tolist())) > 1
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if two else float("nan"),
        "roc_auc": roc_auc_score(y, score) if two else float("nan"),
        "pr_auc": average_precision_score(y, score) if two else float("nan"),
        "fpr_at_95_tpr": fpr_at_95_tpr(y, score) if two else float("nan"),
        "detection_error": detection_error(y, score) if two else float("nan"),
        "alarm_rate": float(pred.mean()),
        "benign_fpr": float(pred[y == 0].mean()) if (y == 0).any() else float("nan"),
        "oracle_macro_f1": best_macro_f1(y, score)[0] if two else float("nan"),
    }


# ----------------------------------------------------------------------------
# signals
# ----------------------------------------------------------------------------
def raw_signals(model, device, km, discovery, X):
    recon = compute_reconstruction_error(model, X, device)
    Z = extract_latent(model, X, device)
    clus, _ = compute_cluster_distance(km, Z)
    out = compute_threat_discovery(Z, discovery, X=X)
    disc = out["threat_discovery_score"]
    rawv = out["raw_discovery_score"]
    if rawv is None:
        raise ValueError("v5 core needs the raw-view discovery score; pass X_baseline/X_val when fitting")
    return {"r": np.asarray(recon, float), "c": np.asarray(clus, float), "d": np.asarray(disc, float),
            "x": np.asarray(rawv, float)}


def orientation_from_val(raw_val, y_val):
    """Same rule as the paper: invert a component if its normalised score ranks
    validation attacks below normals. Decided once on validation, frozen."""
    inv = {}
    for k in COMPONENTS:
        nv = normalize_scores(raw_val[k], raw_val[k])
        inv[k] = bool(calibrate_score_orientation(nv, y_val, component_name=k)["invert"])
    return inv


def normalised_space(raw, raw_val_ref, inv):
    return {k: apply_orientation(normalize_scores(raw[k], raw_val_ref[k]), inv[k]) for k in COMPONENTS}


class ConformalSpace:
    """Benign references for split-conformal p-values. refA: per-component
    references; refB: reference for the fused statistic T (disjoint from refA)."""

    def __init__(self, raw_ref, inv, idx_a, idx_b, transform="fisher"):
        self.inv = inv
        self.transform = transform
        self.refA = {k: np.sort(self._oriented(raw_ref[k], k)[idx_a]) for k in COMPONENTS}
        self.idx_b = idx_b
        self._raw_b = {k: raw_ref[k][idx_b] for k in COMPONENTS}
        self.refB = None

    def _oriented(self, x, k):
        return -x if self.inv[k] else x

    @staticmethod
    def pvalue(x, ref_sorted):
        n = len(ref_sorted)
        ge = n - np.searchsorted(ref_sorted, x, side="left")
        return (1.0 + ge) / (n + 1.0)

    def _ev(self, p):
        if self.transform == "fisher":
            return -np.log(p)
        # Stouffer: p = 1 (below every reference) would give -inf; clip to the resolution of the reference
        return _norm.isf(np.minimum(p, 1.0 - 1e-6))

    def evidence(self, raw):
        """Evidence per component: -log p (fisher) or Phi^{-1}(1-p) (stouffer); higher = more anomalous."""
        return {k: self._ev(self.pvalue(self._oriented(raw[k], k), self.refA[k])) for k in COMPONENTS}

    def fit_T(self, w):
        eb = self.evidence(self._raw_b)
        self.refB = np.sort(fuse(eb, w))
        return self

    def p_T(self, T):
        return self.pvalue(T, self.refB)


def sel_cal_split(y_val, seed):
    """v4: V_cal = a random half of the benign validation rows (conformal references);
    V_sel = everything else (all attacks + the other benign half). Fixed per seed."""
    y = np.asarray(y_val)
    ben = np.where(y == 0)[0]
    rng = np.random.default_rng(30_000 + seed)
    ben = rng.permutation(ben)
    cal = np.sort(ben[: len(ben) // 2])
    sel = np.sort(np.setdiff1d(np.arange(len(y)), cal))
    return sel, cal


def benign_split(y_ref, seed, unlabeled=False):
    """Split the reference window's benign rows (or ALL rows if unlabeled=True,
    for label-free re-calibration on mostly-benign recent traffic) in half."""
    idx = np.arange(len(y_ref)) if unlabeled else np.where(np.asarray(y_ref) == 0)[0]
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.permutation(idx)
    h = len(idx) // 2
    return np.sort(idx[:h]), np.sort(idx[h:])


# ----------------------------------------------------------------------------
# fusion and weight search
# ----------------------------------------------------------------------------
def fuse(sig, w):
    return sum(w[k] * sig[k] for k in COMPONENTS if w.get(k, 0.0) != 0.0) if any(w.get(k, 0.0) for k in COMPONENTS) \
        else np.zeros_like(next(iter(sig.values())))


def simplex_grid(active, step=0.1):
    m = int(round(1 / step))
    out = []
    for combo in itertools.product(range(m + 1), repeat=len(active)):
        if sum(combo) == m:
            w = {k: 0.0 for k in COMPONENTS}
            for k, v in zip(active, combo):
                w[k] = v / m
            out.append(w)
    return out


def _subsample(y, cap, seed):
    n = len(y)
    if cap is None or n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(20_000 + seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    kp = max(1, int(round(cap * len(pos) / n)))
    return np.sort(np.r_[rng.choice(pos, min(kp, len(pos)), replace=False),
                         rng.choice(neg, min(cap - kp, len(neg)), replace=False)])


def search_weights(sig_val, y_val, active=COMPONENTS, objective="composite", seed=0, cap=200_000):
    """Grid search over the simplex (step 0.1) on validation. objective:
    'composite' (v2) or 'macro_f1' (v1-style objective, used for reference)."""
    sel = _subsample(np.asarray(y_val), cap, seed)
    yv = np.asarray(y_val)[sel]
    sv = {k: sig_val[k][sel] for k in COMPONENTS}
    best, best_w = -np.inf, None
    for w in simplex_grid(list(active)):
        s = fuse(sv, w)
        val = composite(yv, s) if objective == "composite" else best_macro_f1(yv, s)[0]
        if val > best + 1e-12:
            best, best_w = val, w
    return best_w, float(best)


def equal_weights(active=COMPONENTS):
    return {k: (1.0 / len(active) if k in active else 0.0) for k in COMPONENTS}


# ----------------------------------------------------------------------------
# one full evaluation of all variants for a (val, [test sets...]) setting
# ----------------------------------------------------------------------------
def evaluate_variants(raw_val, y_val, tests, seed, recal=None, with_ablation=True, cal_idx=None):
    """
    raw_val : dict of raw component scores on the calibration window (labelled)
    y_val   : labels of the calibration window
    tests   : dict name -> (raw_dict, y)            evaluation windows
    recal   : optional (raw_dict_recal, y_recal_or_None, tests_after)  -- label-free
              re-calibration: conformal references rebuilt from ALL rows of the
              recal window (labels ignored), weights kept, evaluated on tests_after.
    Returns list of result rows (dicts).
    """
    rows = []
    y_all = np.asarray(y_val)
    if cal_idx is None:
        sel_idx, cal_idx = sel_cal_split(y_all, seed)
    else:
        cal_idx = np.asarray(cal_idx); sel_idx = np.setdiff1d(np.arange(len(y_all)), cal_idx)
    assert (y_all[cal_idx] == 0).all(), "calibration rows must be benign"
    # everything selected or fitted below uses V_sel only
    raw_sel = {k: raw_val[k][sel_idx] for k in COMPONENTS}
    y_val = y_all[sel_idx]
    inv = orientation_from_val(raw_sel, y_val)
    dumps = {}

    # ---------- V0: v1 replica (normalised space, Macro-F1 weights, supervised threshold)
    nv = normalised_space(raw_sel, raw_sel, inv)
    ntest = {t: normalised_space(r, raw_sel, inv) for t, (r, _) in tests.items()}
    any_t = next(iter(ntest))
    fv0, _, info0 = fit_and_apply_fusion(nv["r"], nv["c"], nv["d"], y_val,
                                         ntest[any_t]["r"], ntest[any_t]["c"], ntest[any_t]["d"], mode="linear")
    w0 = {"r": info0["weights"]["w_reconstruction"], "c": info0["weights"]["w_cluster_distance"],
          "d": info0["weights"]["w_evolution"], "x": 0.0}
    # AURA-S thresholds are chosen on the WHOLE validation window (as every baseline's threshold is);
    # only orientation, selection and weights are restricted to V_sel. The conformal rule never uses them.
    nv_all = normalised_space(raw_val, raw_sel, inv)
    ev_all = None  # filled once the conformal space exists
    thr0 = fit_thresholds_supervised(fuse(nv_all, w0), y_all)

    def emit(variant, space, w, score_fn, pred_fn, extra=None):
        for t, (r, yt) in tests.items():
            sc = score_fn(t)
            m = full_metrics(yt, sc, pred_fn(sc))
            rows.append({"variant": variant, "space": space, "test": t, "seed": seed,
                         "w_r": w["r"], "w_c": w["c"], "w_d": w["d"], "w_x": w.get("x", 0.0), **(extra or {}), **m})

    emit("V0_B3", "normalised", w0, lambda t: fuse(ntest[t], w0), lambda s: decide(s, thr0)[0])

    # ---------- V1: normalised space, composite weights
    def v1_block(active, tag):
        w, j = search_weights(nv, y_val, active=active, objective="composite", seed=seed)
        thr = fit_thresholds_supervised(fuse(nv_all, w), y_all)
        emit(tag, "normalised", w, lambda t: fuse(ntest[t], w), lambda s: decide(s, thr)[0], {"val_J": j})
        return w

    w1 = v1_block(COMPONENTS, "V1_comp")

    # ---------- V2: conformal space; references = the two halves of V_cal (benign, never used for selection)
    rng = np.random.default_rng(10_000 + seed)
    cal_perm = rng.permutation(cal_idx); h = len(cal_perm) // 2
    ia, ib = np.sort(cal_perm[:h]), np.sort(cal_perm[h:])
    cs = ConformalSpace(raw_val, inv, ia, ib)
    ev = cs.evidence(raw_sel); ev_all = cs.evidence(raw_val)
    etest = {t: cs.evidence(r) for t, (r, _) in tests.items()}
    cs_st = ConformalSpace(raw_val, inv, ia, ib, transform="stouffer")
    ev_st = cs_st.evidence(raw_sel); ev_st_all = cs_st.evidence(raw_val)
    etest_st = {t: cs_st.evidence(r) for t, (r, _) in tests.items()}

    def v2_block(active, tag, weights=None, space=None, dump=False):
        _cs, _ev, _et, sp, _ev_all = (cs, ev, etest, "conformal", ev_all) if space is None else space
        if weights is None:
            w, j = search_weights(_ev, y_val, active=active, objective="composite", seed=seed)
        else:
            w, j = weights, float("nan")
        thrS = fit_thresholds_supervised(fuse(_ev_all, w), y_all)
        emit(tag + "_S", sp, w, lambda t: fuse(_et[t], w), lambda s: decide(s, thrS)[0], {"val_J": j})
        _cs.fit_T(w)
        for a in ALPHAS:
            emit(f"{tag}_C{int(round(a * 100)):02d}", sp, w, lambda t: fuse(_et[t], w),
                 lambda s, a=a: (_cs.p_T(s) <= a).astype(int), {"val_J": j, "alpha": a})
        if dump:
            for t, (r, yt) in tests.items():
                T = fuse(_et[t], w)
                dumps[t] = {"T": T.astype(np.float32), "p_T": _cs.p_T(T).astype(np.float32), "y": np.asarray(yt).astype(np.int8)}
        return w

    w2 = v2_block(COMPONENTS, "V2_conf", dump=True)
    w2s = v2_block(COMPONENTS, "V2_stouffer", space=(cs_st, ev_st, etest_st, "conformal_stouffer", ev_st_all))

    # ---------- ablation under V1 and V2 (cheap: same representation, no retraining)
    if with_ablation:
        for drop in COMPONENTS:
            act = tuple(k for k in COMPONENTS if k != drop)
            v1_block(act, f"V1_wo_{drop}")
            v2_block(act, f"V2_wo_{drop}")
        v2_block(COMPONENTS, "V2_equal", weights=equal_weights())
        v2_block(COMPONENTS, "V2_stouffer_equal", weights=equal_weights(), space=(cs_st, ev_st, etest_st, "conformal_stouffer", ev_st_all))
        # v5: the previous three-signal design inside the new space (no raw view) -- the honest "what did the raw view add" row
        v2_block(V0_COMPONENTS, "V2_latent_only")
        wq = equal_weights()
        thrq = fit_thresholds_supervised(fuse(nv_all, wq), y_all)
        emit("V1_equal", "normalised", wq, lambda t: fuse(ntest[t], wq), lambda s: decide(s, thrq)[0])
        # best single component chosen on validation by J
        best_k = max(COMPONENTS, key=lambda k: composite(y_val, nv[k]))
        ws = {k: (1.0 if k == best_k else 0.0) for k in COMPONENTS}
        thrs = fit_thresholds_supervised(fuse(nv_all, ws), y_all)
        emit("V1_best_single", "normalised", ws, lambda t: fuse(ntest[t], ws), lambda s: decide(s, thrs)[0],
             {"best_single": best_k})
        v2_block(COMPONENTS, "V2_best_single", weights=ws)

    # ---------- label-free re-calibration (conformal references only; weights frozen)
    if recal is not None:
        raw_rc, _y_ignored, tests_after = recal
        # Label-free re-calibration with contamination trimming (rule fixed in
        # advance): the new benign references are the recent flows that the
        # CURRENT model does not flag at alpha = 0.05. Labels are never used.
        cs.fit_T(w2)
        keep = np.where(cs.p_T(fuse(cs.evidence(raw_rc), w2)) > 0.05)[0]
        rng = np.random.default_rng(10_000 + seed)
        keep = rng.permutation(keep); h = len(keep) // 2
        ja, jb = np.sort(keep[:h]), np.sort(keep[h:])
        cs2 = ConformalSpace(raw_rc, inv, ja, jb).fit_T(w2)
        e_after = {t: cs2.evidence(r) for t, (r, _) in tests_after.items()}
        for a in ALPHAS:
            for t, (r, yt) in tests_after.items():
                sc = fuse(e_after[t], w2)
                m = full_metrics(yt, sc, (cs2.p_T(sc) <= a).astype(int))
                rows.append({"variant": f"V2_conf_C{int(round(a * 100)):02d}_recal_unlabelled", "space": "conformal",
                             "test": t, "seed": seed, "w_r": w2["r"], "w_c": w2["c"], "w_d": w2["d"], "w_x": w2["x"],
                             "alpha": a, **m})
    return rows, {"inv": inv, "w0": w0, "w1": w1, "w2": w2, "w2_stouffer": w2s, "n_ref_A": int(len(ia)),
                  "n_ref_B": int(len(ib)), "n_sel": int(len(sel_idx)), "n_cal": int(len(cal_idx)), "dumps": dumps}


# ----------------------------------------------------------------------------
# baselines under the same operating-point rules (fairness)
# ----------------------------------------------------------------------------
def baseline_rules(name, s_val, y_val, tests, seed, recal=None, cal_idx=None):
    """A single-score baseline evaluated with (a) the paper's supervised threshold
    and (b) the same conformal alpha rule as AURA-C, plus optional label-free
    re-calibration. Orientation decided on validation, as for AURA."""
    rows = []
    y_all = np.asarray(y_val)
    if cal_idx is None:
        sel_idx, cal_idx = sel_cal_split(y_all, seed)
    else:
        cal_idx = np.asarray(cal_idx); sel_idx = np.setdiff1d(np.arange(len(y_all)), cal_idx)
    s_all = np.asarray(s_val, float)
    nv = normalize_scores(s_all[sel_idx], s_all[sel_idx])
    invert = bool(calibrate_score_orientation(nv, y_all[sel_idx], component_name=name)["invert"])
    o = (lambda x: -x) if invert else (lambda x: x)
    sv = o(s_all)
    thr = fit_thresholds_supervised(sv, y_all)      # same rule as AURA-S: whole validation window
    ref = np.sort(sv[cal_idx])
    for t, (st_, yt) in tests.items():
        sc = o(np.asarray(st_, float))
        rows.append({"variant": f"{name}_S", "test": t, "seed": seed, **full_metrics(yt, sc, decide(sc, thr)[0])})
        for a in ALPHAS:
            p = ConformalSpace.pvalue(sc, ref)
            rows.append({"variant": f"{name}_C{int(round(a * 100)):02d}", "test": t, "seed": seed, "alpha": a,
                         **full_metrics(yt, sc, (p <= a).astype(int))})
    if recal is not None:
        s_rc, tests_after = recal
        src = o(np.asarray(s_rc, float))
        # same trimming rule as AURA: keep recent flows not flagged at alpha=0.05
        keep = np.where(ConformalSpace.pvalue(src, ref) > 0.05)[0]
        ref2 = np.sort(src[keep])
        for t, (st_, yt) in tests_after.items():
            sc = o(np.asarray(st_, float))
            for a in ALPHAS:
                p = ConformalSpace.pvalue(sc, ref2)
                rows.append({"variant": f"{name}_C{int(round(a * 100)):02d}_recal_unlabelled", "test": t,
                             "seed": seed, "alpha": a, **full_metrics(yt, sc, (p <= a).astype(int))})
    return rows
