r"""
exp8_common.py
==============
Shared helpers for the AURA v6 runs "every detector under the same conformal rule"
(exp8_conformal_baselines.py, exp8_temporal_baselines.py). NEW file; nothing in the
release is modified. Copy it into the project root next to exp7_aura_v5.py and src\.

Contents
  * early_thread_limit()        --threads N is applied before NumPy/BLAS are imported
  * conformal counts/p-values   p(x) = (1 + #{b in ref : s(b) >= s(x)}) / (|ref| + 1)
  * single_score_rules()        one score -> validation threshold rule ("S") and the
                                split-conformal rule against reference B and A u B
  * signals_both()              AURA's four evidences computed ONCE, returned both as
                                the release computes them (d, x clipped to [0,1]) and
                                unclipped
  * aura_conformal_rows()       AURA-C / AURA-S, the four single evidences (two-stage
                                and one-stage) for one set of signals
  * make_baseline()             LUNAR / AE / IFOREST / ECOD / KNN / DIF / DAGMM / DEEPSVDD,
                                configured by the release's own wrapper classes
  * ResumableCSV, upsert_rows   crash-safe appending and resume

WHERE THE CLIPPING ENTERS THE CONFORMAL P-VALUES (the point of the "unclipped" run)
-----------------------------------------------------------------------------------
aura_v5_core.raw_signals() returns four evidences:
    r  reconstruction error      src/reconstruction_error.compute_reconstruction_error  -> raw MSE, NOT clipped
    c  cluster distance          src/cluster_distance.compute_cluster_distance          -> raw distance, NOT clipped
    d  latent discovery score    src/threat_discovery.compute_threat_discovery()["threat_discovery_score"]
    x  raw-view discovery score  src/threat_discovery.compute_threat_discovery()["raw_discovery_score"]
Every candidate detector in src/threat_discovery.py ends in
    _percentile_minmax(raw, lo, hi) = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
with lo / hi = the 1st / 99th percentile of the detector's score on an internal benign
hold-out of the TRAINING window (GMM: on the training latents themselves). The GMM score
is a clipped weighted sum of two clipped terms, and the two hybrids are clipped averages
of clipped scores. So d and x are already saturated at 1.0 for every flow whose score
exceeds the training-benign 99th percentile (and at 0.0 below the 1st percentile).
aura_v5_core.ConformalSpace then computes the split-conformal p-values of d and x on these
CLIPPED values:  p_k(x) = (1 + #{a in A : s_k(a) >= s_k(x)}) / (|A| + 1).
(src/reconstruction_error.normalize_scores(), the 1st/99th-percentile clip on VALIDATION
statistics, is NOT on the conformal path: it is used only for the orientation test, for the
normalised-space variants V0/V1 and for choosing the "best single" evidence.)

Consequence. Let m_A (m_B) be the number of benign reference flows of A (B) that sit at the
clip value. Every test flow at the clip value gets the SAME evidence p-value
(1 + m_A)/(|A| + 1), the smallest one available. For a single evidence (one-hot weights) the
fused statistic T = -log p_k therefore has its maximum shared by all those flows and by m_B
flows of B, so the smallest attainable final p-value is (1 + m_B)/(|B| + 1). If that exceeds
alpha, the rule can raise NO alarm at all. CICIoT2023 has |B| = 93, so m_B >= 4 already gives
5/94 = 0.053 > 0.05: zero alarms. That is the suspected cause of the five zero-alarm seeds of
V2_best_single_C05 on CICIoT2023. The fused AURA statistic is less exposed because the other
evidences break the ties, but its resolution is reduced in the same way.
A second, clipping-independent tie source exists for any ONE-HOT two-stage rule: every flow
above the maximum of A gets p_k = 1/(|A|+1), i.e. the same T. The columns n_ties_at_max,
n_ties_at_max_A and p_min_test of the output make both effects measurable.

"Unclipped" in this bundle means: identical fitted models and identical detector selection,
but d and x are the affine score (raw - lo)/(hi - lo) WITHOUT np.clip (GMM: unclipped
weighted sum of unclipped terms; hybrids: unclipped averages). Orientation, fusion weights,
the validation threshold and both conformal references are then re-derived from the
unclipped evidences by the same functions.
"""
import os
import sys


def early_thread_limit(argv=None):
    """--threads N (or --threads=N): cap BLAS/OpenMP threads. Must run before NumPy is imported."""
    argv = sys.argv if argv is None else argv
    n = None
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = argv[i + 1]
        elif a.startswith("--threads="):
            n = a.split("=", 1)[1]
    if n and str(n).isdigit() and int(n) > 0:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[v] = str(int(n))
    return int(n) if n and str(n).isdigit() and int(n) > 0 else None


_THREADS = early_thread_limit()

import gc
import json
import time
import traceback
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, balanced_accuracy_score

warnings.filterwarnings("ignore")

import torch

if _THREADS:
    try:
        torch.set_num_threads(_THREADS)
    except Exception:
        pass

import aura_v5_core as core
from src import threat_discovery as td
from src.reconstruction_error import (compute_reconstruction_error, normalize_scores,
                                      calibrate_score_orientation)
from src.latent_extraction import extract_latent
from src.cluster_distance import compute_cluster_distance
from src.threat_decision import fit_thresholds_supervised, decide
from src.official_baselines import DIFBaseline, ECODBaseline, DAGMMBaseline

COMPONENTS = core.COMPONENTS
BIG = float(np.finfo(np.float64).max) / 1e6   # stand-in for +/-inf so that sklearn metrics accept the score

RANK_KEYS = ("roc_auc", "pr_auc", "fpr_at_95_tpr", "detection_error", "oracle_macro_f1")
PRED_KEYS = ("macro_f1", "recall", "precision", "balanced_accuracy", "alarm_rate", "benign_fpr")

# one fixed column order for the main per-seed CSV (append mode needs a stable header)
COLUMNS = [
    "setting", "test", "seed", "group", "method", "family", "clip", "stages", "rule", "ref", "alpha", "variant",
    "macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr", "detection_error",
    "alarm_rate", "benign_fpr", "oracle_macro_f1",
    "n_ref", "n_ties_at_max", "n_unique_ref", "p_min_attainable", "p_min_test", "frac_test_at_p_min", "alpha_attainable",
    "n_ref_A", "n_ties_at_max_A",
    "n_test", "n_test_benign", "invert", "threshold",
    "w_r", "w_c", "w_d", "w_x", "val_J", "best_single", "discovery", "raw_discovery", "k_clusters",
    "n_nonfinite", "fit_s", "score_s", "device", "fit_scope", "quick",
]


# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed):
    """PyOD's LUNAR draws its internal validation split and its negative samples from NumPy's
    GLOBAL generator when random_state is None (which is how the release calls it), and the
    release never seeds that generator. Seeding it here makes every run of this bundle
    repeatable and independent of resume order; it does not change any algorithm."""
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def sanitize(s):
    """float64 copy; NaN -> most anomalous finite stand-in, +/-inf -> +/-BIG. Returns (array, n_nonfinite)."""
    s = np.asarray(s, dtype=np.float64).ravel().copy()
    bad = ~np.isfinite(s)
    n_bad = int(bad.sum())
    if n_bad:
        s[np.isnan(s)] = BIG
        s[np.isposinf(s)] = BIG
        s[np.isneginf(s)] = -BIG
    return s, n_bad


def ab_halves(cal_idx, seed):
    """The two benign reference halves A and B exactly as aura_v5_core.evaluate_variants builds them."""
    rng = np.random.default_rng(10_000 + seed)
    cal_perm = rng.permutation(np.asarray(cal_idx))
    h = len(cal_perm) // 2
    return np.sort(cal_perm[:h]), np.sort(cal_perm[h:])


def alpha_tag(a):
    """0.05 -> 'C05', 0.01 -> 'C01', 0.10 -> 'C10', 0.02 -> 'C02' (same naming as the release)."""
    return f"C{int(round(float(a) * 100)):02d}"


def parse_alphas(text):
    out = []
    for t in str(text).split(","):
        t = t.strip()
        if not t:
            continue
        a = float(t)
        if not (0.0 < a < 1.0):
            raise SystemExit(f"--alphas: {t!r} is not in (0, 1)")
        out.append(a)
    if not out:
        raise SystemExit("--alphas is empty")
    return out


# ----------------------------------------------------------------------------
# conformal counts and p-values
# ----------------------------------------------------------------------------
def conformal_ge(scores, ref_sorted):
    """#{b in ref : s(b) >= s(x)} for every x. ref_sorted must be ascending."""
    n = len(ref_sorted)
    return (n - np.searchsorted(ref_sorted, scores, side="left")).astype(np.int64)


def conformal_p(scores, ref_sorted):
    """p(x) = (1 + #{b in ref : s(b) >= s(x)}) / (|ref| + 1); identical to core.ConformalSpace.pvalue."""
    return (1.0 + conformal_ge(scores, ref_sorted)) / (len(ref_sorted) + 1.0)


def ref_stats(ref_sorted):
    n = int(len(ref_sorted))
    if n == 0:
        return {"n_ref": 0, "n_ties_at_max": 0, "n_unique_ref": 0, "p_min_attainable": 1.0}
    return {"n_ref": n,
            "n_ties_at_max": int(np.sum(ref_sorted == ref_sorted[-1])),
            "n_unique_ref": int(len(np.unique(ref_sorted))),
            "p_min_attainable": 1.0 / (n + 1.0)}


# ----------------------------------------------------------------------------
# metrics (the release's own formulas; ranking metrics computed once per score)
# ----------------------------------------------------------------------------
def pred_metrics(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    two = len(set(y.tolist())) > 1
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if two else float("nan"),
        "alarm_rate": float(pred.mean()),
        "benign_fpr": float(pred[y == 0].mean()) if (y == 0).any() else float("nan"),
    }


class ScoreEval:
    """Metrics of several alarm rules on ONE score vector: threshold-free metrics are
    computed once through core.full_metrics (the release function), the others per rule."""

    def __init__(self, y, score):
        self.y = np.asarray(y).astype(int)
        self.score = np.asarray(score, dtype=np.float64)
        self._rank = None

    def metrics(self, pred):
        if self._rank is None:
            m = core.full_metrics(self.y, self.score, pred)
            self._rank = {k: m[k] for k in RANK_KEYS}
            return {k: m[k] for k in PRED_KEYS + RANK_KEYS}
        return {**pred_metrics(self.y, pred), **self._rank}


def _base_row(setting, test, seed, group, method, family, clip, stages, extra):
    r = {c: np.nan for c in COLUMNS}
    r.update({"setting": setting, "test": test, "seed": int(seed), "group": group, "method": method,
              "family": family, "clip": clip, "stages": int(stages)})
    r.update(extra or {})
    return r


def _conformal_fields(p, ref_sorted, alpha):
    st = ref_stats(ref_sorted)
    pmin = float(np.min(p)) if len(p) else float("nan")
    st.update({"p_min_test": pmin,
               "frac_test_at_p_min": float(np.mean(p == pmin)) if len(p) else float("nan"),
               "alpha_attainable": bool(st["p_min_attainable"] <= alpha)})
    return st


# ----------------------------------------------------------------------------
# one score -> S rule + conformal rule against B and A u B
# ----------------------------------------------------------------------------
def orientation_single(s_val, y_val, sel_idx, name="score"):
    """Same test as core.baseline_rules: invert if the normalised score ranks V_sel attacks below benign."""
    s = np.asarray(s_val, dtype=np.float64)
    y = np.asarray(y_val)
    nv = normalize_scores(s[sel_idx], s[sel_idx])
    return bool(calibrate_score_orientation(nv, y[sel_idx], component_name=name)["invert"])


def single_score_rules(setting, seed, group, method, family, clip,
                       s_val, y_val, tests, sel_idx, cal_idx, ia, ib, alphas,
                       invert=None, extra=None):
    """
    s_val : raw score on the whole validation / calibration window (labelled y_val)
    tests : dict name -> (raw score, y)
    Rules  S        exact Macro-F1 threshold on the whole validation window (release rule)
           C, ref B same reference set as AURA's final step
           C, ref AB all benign calibration flows AURA uses (= V_cal; same label budget)
    Returns (rows, dumps) with dumps[test] = arrays for the per-seed npz.
    """
    s_val, nb_val = sanitize(s_val)
    y_all = np.asarray(y_val).astype(int)
    if invert is None:
        invert = orientation_single(s_val, y_all, sel_idx, name=method)
    o = (lambda v: -v) if invert else (lambda v: v)
    sv = o(s_val)
    thr = fit_thresholds_supervised(sv, y_all)
    refs = {"B": np.sort(sv[ib]), "AB": np.sort(sv[cal_idx])}
    rows, dumps = [], {}
    for t, (st_, yt) in tests.items():
        sc, nb_t = sanitize(st_)
        sc = o(sc)
        yt = np.asarray(yt).astype(int)
        ev = ScoreEval(yt, sc)
        common = {"invert": bool(invert), "n_test": int(len(yt)), "n_test_benign": int((yt == 0).sum()),
                  "n_nonfinite": int(nb_val + nb_t), **(extra or {})}
        r = _base_row(setting, t, seed, group, method, family, clip, 1, common)
        r.update({"rule": "S", "ref": "val", "variant": f"{method}_S", "threshold": float(thr["suspicious"]),
                  **ev.metrics(decide(sc, thr)[0])})
        rows.append(r)
        d = {"score": sc.astype(np.float32), "y": yt.astype(np.int8)}
        for rn, ref in refs.items():
            ge = conformal_ge(sc, ref)
            p = (1.0 + ge) / (len(ref) + 1.0)
            d[f"ge_{rn}"] = ge.astype(np.int32)
            d[f"n_{rn}"] = np.int64(len(ref))
            for a in alphas:
                r = _base_row(setting, t, seed, group, method, family, clip, 1, common)
                r.update({"rule": "C", "ref": rn, "alpha": float(a), "variant": f"{method}_{alpha_tag(a)}_{rn}",
                          **_conformal_fields(p, ref, a), **ev.metrics((p <= a).astype(int))})
                rows.append(r)
        dumps[t] = d
    return rows, dumps


# ----------------------------------------------------------------------------
# AURA signals: released (clipped) and unclipped from ONE scoring pass
# ----------------------------------------------------------------------------
def _affine(x, lo, hi):
    """src/threat_discovery._percentile_minmax WITHOUT the final np.clip."""
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    return (x - lo) / (hi - lo)


def _clip01(u):
    return np.clip(u, 0.0, 1.0)


def _gmm_pair(Z, info, w_energy=0.40, w_maha=0.35, w_unc=0.25):
    gmm = info["gmm"]
    e_u = _affine(-gmm.score_samples(Z), info["energy_lo"], info["energy_hi"])
    m_u = _affine(td._mahalanobis_to_nearest(Z, gmm), info["maha_lo"], info["maha_hi"])
    unc = 1.0 - td._trust_margin(Z, gmm)
    clipped = _clip01(w_energy * _clip01(e_u) + w_maha * _clip01(m_u) + w_unc * unc)   # == td._gmm_score(...)["combined"]
    unclipped = w_energy * e_u + w_maha * m_u + w_unc * unc
    return clipped, unclipped


def _knn_pair(Z, info):
    dists, _ = info["nn"].kneighbors(Z)
    u = _affine(dists.mean(axis=1), info["density_lo"], info["density_hi"])
    return _clip01(u), u


def _lof_pair(Z, info):
    u = _affine(-info["lof"].score_samples(Z), info["anomaly_lo"], info["anomaly_hi"])
    return _clip01(u), u


def _lunar_pair(Z, info):
    if info is None:
        z = np.zeros(len(Z))
        return z, z.copy()
    u = _affine(np.asarray(info["model"].decision_function(Z), dtype=float), info["score_lo"], info["score_hi"])
    return _clip01(u), u


def _iforest_pair(X, info):
    u = _affine(-info["model"].score_samples(X), info["score_lo"], info["score_hi"])
    return _clip01(u), u


def _latent_pair(Z, disc):
    m = disc["method"]
    if m == "gmm":
        return _gmm_pair(Z, disc["gmm_info"])
    if m == "knn":
        return _knn_pair(Z, disc["knn_info"])
    if m == "lof":
        return _lof_pair(Z, disc["lof_info"])
    if m == "lunar":
        return _lunar_pair(Z, disc.get("lunar_info"))
    if m in ("hybrid_gmm_knn", "hybrid_gmm_lof"):
        gc_, gu = _gmm_pair(Z, disc["gmm_info"])
        oc, ou = _knn_pair(Z, disc["knn_info"]) if m == "hybrid_gmm_knn" else _lof_pair(Z, disc["lof_info"])
        return _clip01(0.5 * gc_ + 0.5 * oc), 0.5 * gu + 0.5 * ou
    raise ValueError(f"unknown latent discovery method {m!r}")


def _raw_pair(X, disc):
    rm = disc.get("raw_method")
    if rm is None:
        raise ValueError("no raw-view method selected (fit_threat_discovery_baseline was called without X_baseline/X_val)")
    info = disc["raw_infos"][rm]
    if rm == "lunar_raw":
        return _lunar_pair(X, info)
    if rm == "iforest_raw":
        return _iforest_pair(X, info)
    if rm == "knn_raw":
        return _knn_pair(X, info)
    raise ValueError(f"unknown raw-view method {rm!r}")


def signals_both(model, device, km, disc, X):
    """Returns (released, unclipped): two dicts r/c/d/x. `released` equals core.raw_signals()
    (checked by selfcheck_signals); only the SELECTED latent and raw detectors are scored,
    whereas the release scores every candidate and keeps one."""
    recon = np.asarray(compute_reconstruction_error(model, X, device), float)
    Z = extract_latent(model, X, device)
    clus = np.asarray(compute_cluster_distance(km, Z)[0], float)
    d_c, d_u = _latent_pair(Z, disc)
    x_c, x_u = _raw_pair(X, disc)
    rel = {"r": recon, "c": clus, "d": np.asarray(d_c, float), "x": np.asarray(x_c, float)}
    n_bad = 0
    unc = {"r": recon, "c": clus}
    for k, v in (("d", d_u), ("x", x_u)):
        unc[k], nb = sanitize(v)
        n_bad += nb
    return rel, unc, n_bad


def selfcheck_signals(model, device, km, disc, X, n_rows=2000, seed=0, rtol=1e-5, atol=1e-7):
    """Compares signals_both()[0] with the release's core.raw_signals() on a row sample.
    Returns (ok, max_abs_diff)."""
    n = len(X)
    idx = np.sort(np.random.default_rng(777 + seed).choice(n, size=min(n_rows, n), replace=False))
    Xs = X[idx]
    ref = core.raw_signals(model, device, km, disc, Xs)
    mine = signals_both(model, device, km, disc, Xs)[0]
    worst, ok = 0.0, True
    for k in COMPONENTS:
        d = float(np.max(np.abs(ref[k] - mine[k]))) if len(idx) else 0.0
        worst = max(worst, d)
        ok = ok and bool(np.allclose(ref[k], mine[k], rtol=rtol, atol=atol))
    return ok, worst


# ----------------------------------------------------------------------------
# AURA under the conformal rule (lean re-statement of core.evaluate_variants' V2 block,
# built from the core's own functions; cross-checked against it by the caller)
# ----------------------------------------------------------------------------
def aura_conformal_rows(setting, seed, raw_val, y_val, tests, sel_idx, cal_idx, ia, ib, alphas,
                        clip, extra=None, one_stage=True):
    """
    raw_val : dict r/c/d/x on the whole validation window; tests: name -> (raw dict, y)
    clip    : "clipped" (release) or "unclipped" -- only a label, the dicts decide
    Emits   AURA[_unclipped]                fused, weights searched on V_sel (V2_conf)
            EV2_k[_unclipped]               one-hot on evidence k, two-stage A then B (V2_best_single form)
            AURA_best_single[_unclipped]    = EV2_k for the k the release would choose
            EV1_k[_unclipped]               evidence k as a plain detector: S, C/B, C/AB (one stage)
    Returns rows, info (inv, w, best_k, J), dumps[test] for the npz.
    """
    suf = "" if clip == "clipped" else "_unclipped"
    y_all = np.asarray(y_val).astype(int)
    y_sel = y_all[sel_idx]
    raw_sel = {k: raw_val[k][sel_idx] for k in COMPONENTS}
    inv = core.orientation_from_val(raw_sel, y_sel)
    cs = core.ConformalSpace(raw_val, inv, ia, ib)
    ev_sel, ev_all = cs.evidence(raw_sel), cs.evidence(raw_val)
    ev_test = {t: cs.evidence(r) for t, (r, _) in tests.items()}
    w2, J = core.search_weights(ev_sel, y_sel, active=COMPONENTS, objective="composite", seed=seed)
    nv = core.normalised_space(raw_sel, raw_sel, inv)
    best_k = max(COMPONENTS, key=lambda k: core.composite(y_sel, nv[k]))   # the release's "best single" choice
    tiesA = {k: int(np.sum(cs.refA[k] == cs.refA[k][-1])) if len(cs.refA[k]) else 0 for k in COMPONENTS}
    rows, dumps = [], {t: {"y": np.asarray(yt).astype(np.int8)} for t, (_, yt) in tests.items()}

    def two_stage(method, w, valJ, dump_key=None, more=None):
        T_all = core.fuse(ev_all, w)
        thr = fit_thresholds_supervised(T_all, y_all)
        cs.fit_T(w)
        refB = cs.refB
        out = []
        for t, (_, yt) in tests.items():
            yt = np.asarray(yt).astype(int)
            T = core.fuse(ev_test[t], w)
            ev = ScoreEval(yt, T)
            common = {"n_test": int(len(yt)), "n_test_benign": int((yt == 0).sum()),
                      "w_r": w["r"], "w_c": w["c"], "w_d": w["d"], "w_x": w["x"], "val_J": valJ,
                      "n_ref_A": int(len(ia)), **(more or {}), **(extra or {})}
            r = _base_row(setting, t, seed, "AURA", method, "AURA", clip, 2, common)
            r.update({"rule": "S", "ref": "val", "variant": f"{method}_S", "threshold": float(thr["suspicious"]),
                      **ev.metrics(decide(T, thr)[0])})
            out.append(r)
            ge = conformal_ge(T, refB)
            p = (1.0 + ge) / (len(refB) + 1.0)
            for a in alphas:
                r = _base_row(setting, t, seed, "AURA", method, "AURA", clip, 2, common)
                r.update({"rule": "C", "ref": "B", "alpha": float(a), "variant": f"{method}_{alpha_tag(a)}_B",
                          **_conformal_fields(p, refB, a), **ev.metrics((p <= a).astype(int))})
                out.append(r)
            if dump_key:
                dumps[t][f"{dump_key}__T"] = T.astype(np.float32)
                dumps[t][f"{dump_key}__ge_B"] = ge.astype(np.int32)
                dumps[t][f"{dump_key}__n_B"] = np.int64(len(refB))
        return out

    rows += two_stage("AURA" + suf, w2, J, dump_key="AURA" + suf)
    for k in COMPONENTS:
        w = {c: (1.0 if c == k else 0.0) for c in COMPONENTS}
        ek = two_stage(f"EV2_{k}{suf}", w, float("nan"), more={"n_ties_at_max_A": tiesA[k], "invert": bool(inv[k])},
                       dump_key=("AURA_best_single" + suf) if k == best_k else None)
        rows += ek
        if k == best_k:
            for r in ek:
                r2 = dict(r)
                r2["method"] = "AURA_best_single" + suf
                r2["variant"] = r["variant"].replace(f"EV2_{k}{suf}", "AURA_best_single" + suf)
                r2["best_single"] = k
                rows.append(r2)
    if one_stage:
        for k in COMPONENTS:
            r1, _ = single_score_rules(setting, seed, "AURA", f"EV1_{k}{suf}", "evidence", clip,
                                       raw_val[k], y_all, {t: (r[k], yt) for t, (r, yt) in tests.items()},
                                       sel_idx, cal_idx, ia, ib, alphas, invert=bool(inv[k]),
                                       extra={"best_single": k if k == best_k else np.nan, **(extra or {})})
            rows += r1
    return rows, {"inv": {k: bool(v) for k, v in inv.items()}, "w": w2, "val_J": J, "best_single": best_k,
                  "ties_at_max_A": tiesA}, dumps


# ----------------------------------------------------------------------------
# baselines, configured by the release's own wrapper classes
# ----------------------------------------------------------------------------
BASELINES = ("LUNAR", "AE", "IFOREST", "ECOD", "ECOD_JOINT", "KNN", "DIF", "DAGMM", "DEEPSVDD")
_EXP1_CLASS = {"LUNAR": "LUNARWrapper", "AE": "PyodAutoEncoderWrapper", "IFOREST": "IForestWrapper",
               "DEEPSVDD": "DeepSVDDWrapper"}
_ALIASES = {"AUTOENCODER": "AE", "IFOR": "IFOREST", "IF": "IFOREST", "ISOLATIONFOREST": "IFOREST",
            "KNN-DISTANCE": "KNN", "DEEP_SVDD": "DEEPSVDD", "DSVDD": "DEEPSVDD", "ECODJ": "ECOD_JOINT",
            "ECOD-JOINT": "ECOD_JOINT"}
_exp1 = None
_exp1_error = None


def normalise_methods(text):
    out = []
    for m in str(text).split(","):
        m = m.strip().upper()
        if not m:
            continue
        m = _ALIASES.get(m, m)
        if m not in BASELINES:
            raise SystemExit(f"Unknown method {m!r}; supported: {', '.join(BASELINES)}")
        if m not in out:
            out.append(m)
    return out


def _load_exp1():
    """exp1_extended_baselines.py holds the configuration the paper's LUNAR / AutoEncoder /
    IForest / DeepSVDD rows were produced with; import its wrapper classes rather than copy them."""
    global _exp1, _exp1_error
    if _exp1 is None and _exp1_error is None:
        try:
            import exp1_extended_baselines as e1
            _exp1 = e1
        except Exception as ex:   # e.g. matplotlib missing: fall back to identical local definitions
            _exp1_error = f"{type(ex).__name__}: {ex}"
            print(f"[exp8] NOTE: could not import exp1_extended_baselines ({_exp1_error}); "
                  f"using the local copies of its wrapper configuration.")
    return _exp1


def _subsample_rows(X, n_max, seed):
    """exp1_extended_baselines._subsample"""
    if n_max is None or len(X) <= n_max:
        return X
    idx = np.random.default_rng(seed).choice(len(X), n_max, replace=False)
    return X[np.sort(idx)]


class _LocalLUNAR:      # copy of exp1_extended_baselines.LUNARWrapper (used only if exp1 cannot be imported)
    def __init__(self, seed, a):
        from pyod.models.lunar import LUNAR
        self.m = LUNAR(n_neighbours=5, n_epochs=min(200, 4 * a.deep_epochs), verbose=0)
        self.seed, self.cap = seed, a.max_train_lunar

    def fit(self, X, splits=None):
        self.m.fit(_subsample_rows(X, self.cap, self.seed)); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


class _LocalAE:         # copy of exp1_extended_baselines.PyodAutoEncoderWrapper
    def __init__(self, seed, a):
        from pyod.models.auto_encoder import AutoEncoder
        self.seed = seed
        kw = dict(epoch_num=a.deep_epochs, batch_size=256, verbose=0, random_state=seed)
        try:
            self.m = AutoEncoder(hidden_neuron_list=[128, 64], **kw)
        except TypeError:
            self.m = AutoEncoder(hidden_neurons=[128, 64, 64, 128], epochs=a.deep_epochs,
                                 batch_size=256, verbose=0, random_state=seed)
        self.cap = a.max_train_deep

    def fit(self, X, splits=None):
        self.m.fit(_subsample_rows(X, self.cap, self.seed)); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


class _LocalIForest:    # copy of exp1_extended_baselines.IForestWrapper
    def __init__(self, seed, a):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)

    def fit(self, X, splits=None):
        self.m.fit(X); return self

    def score(self, X):
        return -self.m.score_samples(X)


class _LocalDeepSVDD:   # copy of exp1_extended_baselines.DeepSVDDWrapper
    def __init__(self, seed, a):
        from pyod.models.deep_svdd import DeepSVDD
        self.seed, self.a, self.DeepSVDD, self.cap = seed, a, DeepSVDD, a.max_train_deep

    def fit(self, X, splits=None):
        Xf = _subsample_rows(X, self.cap, self.seed)
        try:
            self.m = self.DeepSVDD(n_features=Xf.shape[1], hidden_neurons=[128, 64], epochs=self.a.deep_epochs,
                                   batch_size=256, verbose=0, random_state=self.seed)
        except TypeError:
            self.m = self.DeepSVDD(hidden_neurons=[128, 64], epochs=self.a.deep_epochs, batch_size=256,
                                   verbose=0, random_state=self.seed)
        self.m.fit(Xf); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


_LOCAL_CLASS = {"LUNAR": _LocalLUNAR, "AE": _LocalAE, "IFOREST": _LocalIForest, "DEEPSVDD": _LocalDeepSVDD}


class _Exp1Adapter:
    def __init__(self, cls, seed, ns):
        self.w = cls(seed, ns)

    def fit(self, X):
        self.w.fit(X, None); return self

    def score(self, X):
        return np.asarray(self.w.score(X), dtype=np.float64)


class KNNDistance:
    """Mean distance to the k=10 nearest of <= 50,000 training rows: the release's own kNN
    candidate (src/threat_discovery._fit_knn) on the standardised inputs, score NOT clipped."""

    def __init__(self, seed, k=10):
        self.seed, self.k = seed, k

    def fit(self, X):
        self.info = td._fit_knn(X, max(1, min(self.k, len(X) - 1)), self.seed); return self

    def score(self, X):
        d, _ = self.info["nn"].kneighbors(X)
        return d.mean(axis=1).astype(np.float64)


class _Official:
    joint = False   # True: validation and test rows must be scored in ONE call (see make_baseline, ECOD_JOINT)

    def __init__(self, m, joint=False):
        self.m = m
        self.joint = joint

    def fit(self, X):
        self.m.fit(X); return self

    def score(self, X):
        return np.asarray(self.m.score(X), dtype=np.float64)


def make_baseline(name, args, seed):
    """Returns (detector with fit(X)/score(X), source string). Raw, unclipped anomaly scores.

    ECOD and ECOD_JOINT. pyod.models.ecod.ECOD.decision_function(X) re-estimates the per-feature
    ECDFs and skewness signs on  X_train u X  at every call, so the score of a flow depends on the
    batch it is scored with. The release scores the validation window and the test window in two
    calls (ECOD = that behaviour, reproduces the ECOD rows of standard_per_seed.csv exactly); the
    calibration scores and the test scores then come from two DIFFERENT score functions and the
    split-conformal guarantee does not apply to ECOD as run in the release. ECOD_JOINT is the same
    detector with validation and test rows scored in ONE call (one score function, symmetric in
    those rows, label-free), which restores exchangeability. Every other detector here scores each
    row independently of the batch."""
    ns = SimpleNamespace(deep_epochs=args.deep_epochs, max_train_lunar=args.max_train_lunar,
                         max_train_deep=args.max_train_deep)
    if name in _EXP1_CLASS:
        e1 = _load_exp1()
        if e1 is not None and hasattr(e1, _EXP1_CLASS[name]):
            return _Exp1Adapter(getattr(e1, _EXP1_CLASS[name]), seed, ns), "exp1_extended_baselines." + _EXP1_CLASS[name]
        return _Exp1Adapter(_LOCAL_CLASS[name], seed, ns), "exp8_common local copy of exp1 wrapper"
    if name == "ECOD":
        return _Official(ECODBaseline(contamination=args.ecod_contamination)), "src.official_baselines.ECODBaseline"
    if name == "ECOD_JOINT":
        return _Official(ECODBaseline(contamination=args.ecod_contamination), joint=True), \
            "src.official_baselines.ECODBaseline, validation and test scored in one call"
    if name == "DIF":
        return _Official(DIFBaseline(n_ensemble=args.dif_n_ensemble, n_estimators=args.dif_n_estimators, seed=seed), joint=True), \
            "src.official_baselines.DIFBaseline, validation and test scored in one call (batch-dependent scores)"
    if name == "DAGMM":
        return _Official(DAGMMBaseline(epochs=args.dagmm_epochs, batch_size=args.dagmm_batch_size, seed=seed)), \
            "src.official_baselines.DAGMMBaseline"
    if name == "KNN":
        return KNNDistance(seed), "src.threat_discovery._fit_knn (k=10, <=50,000 reference rows), unclipped"
    raise ValueError(name)


def preflight_baselines(names):
    """Import everything the requested baselines need NOW, so a missing package stops the run
    in the first seconds and not after hours. Returns list of error strings."""
    errs = []
    for n in names:
        try:
            if n == "LUNAR":
                from pyod.models.lunar import LUNAR  # noqa: F401
            elif n == "AE":
                from pyod.models.auto_encoder import AutoEncoder  # noqa: F401
            elif n == "DEEPSVDD":
                from pyod.models.deep_svdd import DeepSVDD  # noqa: F401
            elif n in ("ECOD", "ECOD_JOINT"):
                from pyod.models.ecod import ECOD  # noqa: F401
            elif n == "IFOREST":
                from sklearn.ensemble import IsolationForest  # noqa: F401
            elif n == "DIF":
                DIFBaseline()
        except Exception as ex:
            errs.append(f"{n}: {type(ex).__name__}: {ex}")
    if any(n in _EXP1_CLASS for n in names):
        _load_exp1()
    return errs


def add_baseline_args(p):
    p.add_argument("--deep_epochs", type=int, default=60,
                   help="exp1_extended_baselines default: AE epochs; LUNAR n_epochs = min(200, 4*deep_epochs)")
    p.add_argument("--max_train_lunar", type=int, default=200000)
    p.add_argument("--max_train_deep", type=int, default=None)
    p.add_argument("--ecod_contamination", type=float, default=0.1)
    p.add_argument("--dif_n_ensemble", type=int, default=50)
    p.add_argument("--dif_n_estimators", type=int, default=6)
    p.add_argument("--dagmm_epochs", type=int, default=200)
    p.add_argument("--dagmm_batch_size", type=int, default=1024)


# ----------------------------------------------------------------------------
# crash-safe output
# ----------------------------------------------------------------------------
def _retry_io(fn, what, tries=40, wait=15):
    for i in range(tries):
        try:
            return fn()
        except PermissionError as ex:   # Windows: the file is open in Excel
            print(f"[exp8] cannot write {what} ({ex}); close it in Excel/the viewer. Retrying in {wait}s "
                  f"({i + 1}/{tries}) ...", flush=True)
            time.sleep(wait)
    return fn()


def _atomic_write_csv(df, path):
    tmp = path + ".tmp"

    def go():
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    _retry_io(go, path)


class ResumableCSV:
    """Append-only per-seed CSV with a fixed header plus a '<name>_done.tsv' log. A group
    (setting, test-independent seed, group name) is logged as done only AFTER all its rows
    are flushed to disk, so an interrupted run never leaves a half-written group behind:
    at start-up, rows of groups that are not in the log are removed."""

    def __init__(self, path, columns):
        self.path, self.columns = path, list(columns)
        self.done_path = os.path.splitext(path)[0] + "_done.tsv"
        self.done = set()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(self.done_path):
            with open(self.done_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3 and parts[1].lstrip("-").isdigit():
                        self.done.add((parts[0], int(parts[1]), parts[2]))
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                df = pd.read_csv(path, on_bad_lines="skip")
            except Exception as ex:
                raise SystemExit(f"[exp8] cannot read the existing {path}: {ex}\n"
                                 f"       Move it away (and its _done.tsv) or use another --results_dir / --tag.")
            if list(df.columns) != self.columns:
                raise SystemExit(f"[exp8] {path} was written with a different column layout (other script version?).\n"
                                 f"       Move it away (and its _done.tsv) or use another --results_dir / --tag.")
            seed_num = pd.to_numeric(df["seed"], errors="coerce")
            keys = [(s, int(k) if np.isfinite(k) else None, g) for s, k, g in zip(df["setting"], seed_num, df["group"])]
            keep = np.array([k in self.done for k in keys], dtype=bool)
            present = set(k for k, kp in zip(keys, keep) if kp)
            if not keep.all():
                print(f"[exp8] resume: removing {int((~keep).sum())} rows of unfinished groups from {os.path.basename(path)}")
                _atomic_write_csv(df[keep], path)
            lost = self.done - present
            if lost:
                print(f"[exp8] resume: {len(lost)} groups are logged as done but have no rows; they will be re-run")
                self.done -= lost
                self._rewrite_done()
        elif self.done:
            print(f"[exp8] resume: {os.path.basename(self.done_path)} exists without its CSV; starting clean")
            self.done = set()
            self._rewrite_done()

    def _rewrite_done(self):
        def go():
            with open(self.done_path, "w", encoding="utf-8") as f:
                for s, k, g in sorted(self.done):
                    f.write(f"{s}\t{k}\t{g}\t-\n")
        _retry_io(go, self.done_path)

    def is_done(self, setting, seed, group):
        return (setting, int(seed), group) in self.done

    def append(self, setting, seed, group, rows):
        df = pd.DataFrame(rows).reindex(columns=self.columns)

        def go():
            new = (not os.path.exists(self.path)) or os.path.getsize(self.path) == 0
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                df.to_csv(f, index=False, header=new)
                f.flush()
                os.fsync(f.fileno())
        _retry_io(go, self.path)

        def log():
            with open(self.done_path, "a", encoding="utf-8") as f:
                f.write(f"{setting}\t{int(seed)}\t{group}\t{len(df)}\n")
                f.flush()
                os.fsync(f.fileno())
        _retry_io(log, self.done_path)
        self.done.add((setting, int(seed), group))

    def read(self):
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            return pd.read_csv(self.path)
        return pd.DataFrame(columns=self.columns)


def upsert_rows(path, rows, key_cols):
    """Replace the rows of `path` that share the key of the new rows, then write atomically.
    Used for the small release-format side files (idempotent under resume)."""
    new = pd.DataFrame(rows)
    if not len(new):
        return
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            old = pd.read_csv(path, on_bad_lines="skip")
            new_keys = set(map(tuple, new[key_cols].astype(str).values.tolist()))
            mask = [tuple(v) not in new_keys for v in old[key_cols].astype(str).values.tolist()]
            new = pd.concat([old[np.array(mask, dtype=bool)], new], ignore_index=True, sort=False)
        except Exception as ex:
            bak = path + f".unreadable_{int(time.time())}"
            print(f"[exp8] WARNING: could not merge into {path} ({ex}); the old file is kept as {bak}")
            try:
                os.replace(path, bak)
            except Exception:
                pass
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _atomic_write_csv(new, path)


def save_npz(path, arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def log_failure(results_dir, where, ex):
    msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {where}: {type(ex).__name__}: {ex}"
    print(f"[exp8] FAILED {msg}", flush=True)
    traceback.print_exc()
    try:
        with open(os.path.join(results_dir, "exp8_failures.log"), "a", encoding="utf-8") as f:
            f.write(msg + "\n" + traceback.format_exc() + "\n")
    except Exception:
        pass
    return msg


# ----------------------------------------------------------------------------
# portable paths (Windows workstation or Linux server)
# ----------------------------------------------------------------------------
from pathlib import Path

# folder names tried, in order, under --data_root (first existing one wins; case-insensitive match as fallback)
DATA_DIR_CANDIDATES = {
    "TON-IoT": ["TON-IoT", "TON_IoT", "ton-iot", "ton_iot", "TONIoT"],
    "Edge-IIoT": ["Edge-IIoT", "Edge_IIoT", "edge-iiot", "edge_iiot", "EdgeIIoT"],
    "CICIoT2023": ["CICIOT2023", "CICIoT2023", "ciciot2023", "CIC-IoT-2023"],
    "CICIDS2017": ["CICI20", "CICIDS2017", "cicids2017", "CIC-IDS2017"],
    "CICIDS2017_days": ["CICIDS2017_days", "cicids2017_days", "CICIDS2017-days", "MachineLearningCVE"],
}


def resolve_dataset_dir(data_root, name):
    """Path of dataset `name` under data_root, or None. Tries DATA_DIR_CANDIDATES, then a
    case-insensitive match of any candidate against the entries of data_root."""
    root = Path(data_root).expanduser()
    for cand in DATA_DIR_CANDIDATES.get(name, [name]):
        if (root / cand).exists():
            return root / cand
    if root.is_dir():
        low = {e.name.lower(): e for e in root.iterdir()}
        for cand in DATA_DIR_CANDIDATES.get(name, [name]):
            if cand.lower() in low:
                return low[cand.lower()]
    return None


def list_dir(path):
    p = Path(path).expanduser()
    return sorted(e.name for e in p.iterdir()) if p.is_dir() else []


def fmt_secs(s):
    s = float(s)
    return f"{s:.0f}s" if s < 120 else (f"{s / 60:.1f}min" if s < 7200 else f"{s / 3600:.1f}h")
