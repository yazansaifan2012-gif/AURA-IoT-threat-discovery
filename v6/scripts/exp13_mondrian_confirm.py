# -*- coding: utf-8 -*-
r"""
exp13_mondrian_confirm.py  --  AURA v6, part 5: is the Mondrian gain real, and is it AURA's?
===========================================================================================
NEW file; nothing in the release or in parts 1-4 of the bundle is modified (this script only
imports exp8_common, exp9_common, exp11_core and exp11_model_variants).

Question. exp11 (part 3) found that the cluster-conditional (Mondrian) final calibration
V3_mondrian_stouffer raises AURA's Macro-F1 at alpha = 0.05 on TON-IoT from 0.741 (pooled,
V3_smooth_stouffer) to 0.945, with realised FPR 0.044, on the single partition (split seed 42)
used during model development. Two reviewer objections must be answered before the paper may
headline it:
  (1) the gain was seen on the development partition only           -> new partitions
  (2) Mondrian calibration over AURA's latent K-means clusters can wrap any single detector
      (LUNAR, kNN), so the fair comparison is LUNAR+Mondrian vs AURA+Mondrian.

Design (per dataset x split seed x model seed; one preprocessing pass per partition, exactly as
exp9_partitions.py builds it: exp9_common.preprocess_partition, train-only statistics by default)
  AURA      one fit with exp11_model_variants.fit_and_score (= exp7.fit_representation, the
            exp11 fit), then with the exp11 functions themselves (exp11_core.PSpace,
            search_rule_weights, exp11_model_variants.emit_two_stage):
              AURA-Fisher   S, C_pooled (= V3_smooth),            C_mondrian_auraK (= V3_mondrian)
              AURA-Stouffer S, C_pooled (= V3_smooth_stouffer),   C_mondrian_auraK (= V3_mondrian_stouffer)
              both also C_mondrian_ownK (the categories of the baselines' own K-means, below)
  baselines LUNAR, KNN (k=10 mean distance) and optionally AE / IFOREST (release configuration,
            exp8_common.make_baseline), fitted on the benign training rows of the SAME partition,
            raw unclipped scores, orientation decided on V_sel (as every bundle script), rules
              S                 exact Macro-F1 threshold on the whole validation window
              C_pooled          smoothed split-conformal p-value, reference B or A u B (= V_cal)
              C_mondrian_auraK  smoothed Mondrian p-value with AURA's categories: the latent
                                K-means cluster of every reference and test flow under AURA's
                                fitted model, taxonomy fixed from the counts in A, clusters with
                                < --mondrian_min flows in A merged (exp11_core.mondrian_categories)
              C_mondrian_ownK   the same with K-means fitted on the RAW benign training features
                                (same K, same MiniBatchKMeans settings as the release), so the
                                comparison does not depend on AURA's representation
  The smoothing draws of the final p-value are those of AURA's final step
  (exp11_core.uniform_draws(seed, "final_test", "pT")) for every method: they are independent of
  the data, so sharing them keeps each rule exactly valid and removes draw noise from the
  method comparison (common random numbers).

Output  <out_root>/aura_v6/mondrian_confirm_per_run.csv   (+ _done.jsonl ledger, _config.json)
  one row per (setting, fit_scope, split_seed, seed, unit, method, rule, ref, alpha); key columns
  setting, split_seed, seed, method, rule (S / C_pooled / C_mondrian_auraK / C_mondrian_ownK), ref
  (val / B / AB), alpha, macro_f1, recall, precision, roc_auc, pr_auc, benign_fpr, alarm_rate,
  n_ref, n_categories, cat_fpr_max (max benign test FPR over AURA's categories with >= 30 benign
  test flows, the same partition of the test flows for every method; cat_fpr_max_ownK the same
  over the own-K categories).
  Units (resume granularity): AURA, then each baseline, per (setting, fit_scope, split, seed). The
  category assignments are cached after the AURA unit (<models_dir>/exp13_categories/*.npz) so a
  baseline unit resumes without refitting AURA; score vectors go to <models_dir>/exp13_scores/.
  Rows of a unit are written in one append + flush + fsync, then the ledger line; a rerun of the
  same command continues where it stopped (exp9_common.ResultLog).

Usage (project root, next to exp7_aura_v5.py and src/; needs exp8_common.py, exp9_common.py,
exp11_core.py, exp11_model_variants.py)
  python exp13_mondrian_confirm.py --data_root ~/data --out_root ~/runs --datasets TON-IoT --quick
  python exp13_mondrian_confirm.py --data_root ~/data --out_root ~/runs --datasets TON-IoT,Edge-IIoT,CICIoT2023
  python exp13_mondrian_confirm.py --data_root ~/data --out_root ~/runs --datasets CICIDS2017 --baselines LUNAR,KNN
  python exp13_mondrian_confirm.py ... --fit_scope all --split_seeds 42 --seeds 0,1 --crosscheck   (bridge to exp11)
  python exp13_mondrian_confirm.py ... --plan        (units and expected time, runs nothing)
"""
import exp8_common as c8          # first: applies --threads before NumPy / torch are imported
import exp9_common as C

import os
import sys
import json
import time
import argparse
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")

import aura_v5_core as core
import exp11_core as m
import exp11_model_variants as x11
from src.threat_decision import fit_thresholds_supervised, decide

BUNDLE_VERSION = "v6-part5-1.0"
DATASET_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIoT2023-v2", "CICIDS2017"]
BASELINE_CHOICES = ("LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT", "DIF")
JOINT_SCORING = ("ECOD", "ECOD_JOINT", "DIF")     # batch-dependent scores: validation + test in ONE call
RULE_SUFFIX = x11.RULE_SUFFIX                     # {"fisher": "", "stouffer": "_stouffer"}
AURA_METHOD = {"fisher": "AURA-Fisher", "stouffer": "AURA-Stouffer"}
CAT_MIN_BENIGN = 30                               # same as exp11_core.cluster_fpr_stats

KEY_FIELDS = ["setting", "fit_scope", "split_seed", "seed", "unit"]
METRICS = ["macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
           "benign_fpr", "alarm_rate"]
COLS = (KEY_FIELDS + ["method", "rule", "ref", "alpha", "pvals", "categories", "variant"] + METRICS +
        ["n_ref", "n_categories", "frac_test_merged", "n_unique_p",
         "cat_fpr_min", "cat_fpr_max", "cat_fpr_maxdev", "n_cat_eval",
         "cat_fpr_max_ownK", "cat_fpr_maxdev_ownK", "n_cat_eval_ownK",
         "k_clusters", "n_cat_auraK", "n_cat_ownK", "discovery", "raw_discovery",
         "w_r", "w_c", "w_d", "w_x", "val_J", "invert", "threshold", "n_nonfinite",
         "n_sel", "n_cal", "n_ref_A", "n_ref_B", "n_ae_train", "n_val", "n_test", "n_benign_test",
         "partition_hash", "fit_s", "seconds", "device", "quick"])

# Seconds per unit on the lab server (RTX 4000 Ada, 32 cores), from the server's own result files:
#   AURA  = exp11 fit_s (model_variants_per_seed.csv) + scoring + two weight searches + own K-means
#   LUNAR, AE = exp9 'seconds' (partitions_per_run*.csv);  KNN = exp8 fit_s + score_s
#   (conformal_baselines_per_seed.csv; CICIDS2017 KNN was never run there: estimate)
PLAN_SECONDS = {
    "TON-IoT":    {"AURA": 45, "LUNAR": 10.4, "KNN": 1.2, "AE": 21.5, "IFOREST": 2.0, "LOAD": 8},
    "Edge-IIoT":  {"AURA": 30, "LUNAR": 5.0, "KNN": 0.5, "AE": 9.8, "IFOREST": 1.7, "LOAD": 3},
    "CICIoT2023": {"AURA": 17, "LUNAR": 1.3, "KNN": 0.1, "AE": 1.1, "IFOREST": 1.4, "LOAD": 1},
    "CICIoT2023-v2": {"AURA": 45, "LUNAR": 11, "KNN": 1.2, "AE": 20, "IFOREST": 2.0, "LOAD": 8},
    "CICIDS2017": {"AURA": 660, "LUNAR": 287, "KNN": 150, "AE": 595, "IFOREST": 18, "LOAD": 25},
}


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="AURA v6 part 5: Mondrian calibration on new partitions, AURA vs LUNAR/KNN",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    C.add_root_args(p)
    p.set_defaults(datasets="TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017")
    p.add_argument("--split_seeds", type=str, default="42,101,202,303,404")
    p.add_argument("--seeds", type=str, default="0,1", help="model seeds, e.g. 0,1 or 0-1")
    p.add_argument("--fit_scope", default="train", choices=["train", "all"],
                   help="train = statistics of the training rows of each partition (exp9 default); "
                        "all = paper / exp11 setting (use with --split_seeds 42 for the bridge to exp11)")
    p.add_argument("--baselines", type=str, default="LUNAR,KNN,AE", help="comma list of " + ",".join(BASELINE_CHOICES))
    p.add_argument("--alphas", type=str, default="0.05,0.01")
    p.add_argument("--main_rules", type=str, default="fisher,stouffer")
    p.add_argument("--mondrian_min", type=int, default=100, help="as exp11: a cluster with >= this many flows in A is its own category")
    p.add_argument("--mondrian_fallback", choices=["merged", "pooled"], default="merged")
    p.add_argument("--crosscheck", action="store_true",
                   help="also run exp11_model_variants.run_groups(smooth, mondrian) on the same fit and require identical rows")
    p.add_argument("--no_save_scores", action="store_true")
    # AURA settings (names and defaults of exp7_aura_v5.py / exp11)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--no_global_seed", action="store_true", help="as exp11 (not recommended)")
    # baselines (release defaults, as exp8 / exp9)
    c8.add_baseline_args(p)
    # files / run control
    p.add_argument("--results_dir", type=str, default="aura_v6", help="relative to --out_root")
    p.add_argument("--models_dir", type=str, default="models_v6_part5", help="relative to --out_root")
    p.add_argument("--out_name", type=str, default="mondrian_confirm_per_run.csv")
    p.add_argument("--quick", action="store_true",
                   help="dry run: 20,000-row subsample, first split seed, seed 0, 3 epochs -> <results_dir>_quick")
    p.add_argument("--quick_rows", type=int, default=20000)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--retry_failed", action="store_true")
    p.add_argument("--allow_config_change", action="store_true")
    p.add_argument("--plan", action="store_true", help="print units and expected server time, run nothing")
    a = p.parse_args()
    a.split_seed_list = [int(x) for x in a.split_seeds.split(",") if x.strip()]
    a.seed_list = x11.parse_seeds(a.seeds)
    a.alpha_list = c8.parse_alphas(a.alphas)
    a.rule_list = [r.strip().lower() for r in a.main_rules.split(",") if r.strip()]
    for r in a.rule_list:
        if r not in RULE_SUFFIX:
            raise SystemExit(f"--main_rules: {r!r} not in {list(RULE_SUFFIX)}")
    a.baseline_list = []
    for b in a.baselines.split(","):
        b = b.strip().upper()
        if not b or b == "NONE":
            continue
        b = {"KNN-DISTANCE": "KNN", "AUTOENCODER": "AE", "IF": "IFOREST", "ECOD": "ECOD_JOINT"}.get(b, b)
        if b not in BASELINE_CHOICES:
            raise SystemExit(f"--baselines: unknown {b!r}; choose from {BASELINE_CHOICES}")
        if b not in a.baseline_list:
            a.baseline_list.append(b)
    if a.quick:
        a.results_dir = a.results_dir.rstrip("/\\") + "_quick"
        a.models_dir = a.models_dir.rstrip("/\\") + "_quick"
        a.split_seed_list = a.split_seed_list[:1]
        a.seed_list = a.seed_list[:1]
        a.epochs = min(a.epochs, 3)
        a.deep_epochs = min(a.deep_epochs, 3)
        a.crosscheck = True
    C.apply_out_root(a)
    a.datasets_map = C.parse_datasets(None, None, a.data_root, a.datasets) if not a.plan else \
        {n.strip(): None for n in a.datasets.split(",") if n.strip()}
    return a


def exp11_args(a):
    """The namespace exp11_model_variants.fit_and_score / run_groups / emit_two_stage read."""
    return SimpleNamespace(latent_dim=a.latent_dim, epochs=a.epochs, batch_size=a.batch_size, k_clusters=a.k_clusters,
                           discovery_components=a.discovery_components, discovery_reg_covar=a.discovery_reg_covar,
                           ae_contamination=a.ae_contamination, fit_scope=a.fit_scope, no_global_seed=a.no_global_seed,
                           alpha_list=list(a.alpha_list), rule_list=list(a.rule_list), mondrian_min=a.mondrian_min,
                           mondrian_fallback=a.mondrian_fallback, reduced=bool(a.quick), crosscheck=False)


# ----------------------------------------------------------------------------
# categories
# ----------------------------------------------------------------------------
def _predict_chunked(km, X, chunk=200_000):
    out = np.empty(len(X), dtype=np.int64)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = km.predict(X[i:i + chunk])
    return out


def fit_own_kmeans(X_ae, K, seed, art_dir):
    """K-means on the RAW (preprocessed) benign training features with AURA's K and the release's
    MiniBatchKMeans settings (src.clustering.fit_minibatch_kmeans: random_state=seed, n_init=10,
    batch_size=256)."""
    from src.clustering import fit_minibatch_kmeans
    return fit_minibatch_kmeans(np.asarray(X_ae), k=int(K), artifacts_dir=art_dir, seed=int(seed))


def categories_from_fit(F, X_ae, X_val, X_test, seed, art_dir):
    t0 = time.time()
    K = int(F["km"].n_clusters)
    km_own = fit_own_kmeans(X_ae, K, seed, art_dir)
    cats = {"K": np.int64(K), "a_val": F["S"]["val"][2].astype(np.int64), "a_test": F["S"]["test"][2].astype(np.int64),
            "o_val": _predict_chunked(km_own, np.asarray(X_val)), "o_test": _predict_chunked(km_own, np.asarray(X_test)),
            "ia": np.asarray(F["ia"]), "ib": np.asarray(F["ib"]), "sel_idx": np.asarray(F["sel_idx"]),
            "cal_idx": np.asarray(F["cal_idx"])}
    cats["own_kmeans_s"] = np.float64(time.time() - t0)
    return cats


def save_npz(path, d):
    c8.save_npz(path, {k: np.asarray(v) for k, v in d.items()})


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def taxonomy(assign_val, ia, K, n_min):
    """exp11's taxonomy: fixed from the counts in reference half A only."""
    cat_of, own = m.mondrian_categories(np.asarray(assign_val)[ia], int(K), n_min)
    n_cat = int(len(own) + (1 if (cat_of == -1).any() else 0))
    return cat_of, own, n_cat


def cat_stats(pred, y, cat_ids, alpha, min_benign=CAT_MIN_BENIGN):
    """Benign test FPR per category (categories with >= min_benign benign test flows)."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    vals = []
    for g in np.unique(cat_ids):
        mk = (cat_ids == g) & (y == 0)
        if mk.sum() >= min_benign:
            vals.append(float(pred[mk].mean()))
    if not vals:
        return np.nan, np.nan, np.nan, 0
    v = np.asarray(vals)
    dev = float(np.max(np.abs(v - alpha))) if alpha is not None and np.isfinite(alpha) else np.nan
    return float(v.min()), float(v.max()), dev, int(len(v))


def diag_fields(pred, y, cat_aura_test, cat_own_test, alpha):
    lo, hi, dev, n = cat_stats(pred, y, cat_aura_test, alpha)
    _, hi2, dev2, n2 = cat_stats(pred, y, cat_own_test, alpha)
    return {"cat_fpr_min": lo, "cat_fpr_max": hi, "cat_fpr_maxdev": dev, "n_cat_eval": n,
            "cat_fpr_max_ownK": hi2, "cat_fpr_maxdev_ownK": dev2, "n_cat_eval_ownK": n2}


# ----------------------------------------------------------------------------
# AURA unit
# ----------------------------------------------------------------------------
class _Collect:
    def __init__(self):
        self.rows = []

    def append(self, setting, seed, group, rows):
        self.rows += rows


def aura_unit(F, cats, y_val, y_test, setting, seed, a, a11, base, X_ae, X_val, mdir):
    """AURA rows from the exp11 functions on the exp11 fit F. Returns (rows, record, score arrays)."""
    S, sel_idx, ia, ib = F["S"], F["sel_idx"], F["ia"], F["ib"]
    km, disc = F["km"], F["disc"]
    K = int(km.n_clusters)
    val_u, test_u = S["val"][1], S["test"][1]
    a_val, a_test, o_val, o_test = cats["a_val"], cats["a_test"], cats["o_val"], cats["o_test"]
    y_all = np.asarray(y_val).astype(int)
    y_t = np.asarray(y_test).astype(int)
    y_sel = y_all[sel_idx]
    common = {"discovery": disc["method"], "raw_discovery": disc["raw_method"], "k_clusters": K,
              "fit_s": F["fit_s"], "device": str(F["device"]), "fit_scope": a.fit_scope, "quick": int(bool(a.quick)),
              "selection": "labels", "clip": "unclipped"}
    tests_y = {"test": y_t}
    ctx = x11.Ctx(setting, seed, y_all, sel_idx, ia, ib, tests_y, a_val, {"test": a_test}, a.alpha_list, common)
    ctx_own = x11.Ctx(setting, seed, y_all, sel_idx, ia, ib, tests_y, o_val, {"test": o_test}, a.alpha_list, common)
    cat_a, own_a, ncat_a = taxonomy(a_val, ia, K, a.mondrian_min)
    cat_o, own_o, ncat_o = taxonomy(o_val, ia, K, a.mondrian_min)
    mon_a = {"cat_of": cat_a, "own": own_a, "fallback": a.mondrian_fallback}
    mon_o = {"cat_of": cat_o, "own": own_o, "fallback": a.mondrian_fallback}
    cat_test_a, cat_test_o = cat_a[a_test], cat_o[o_test]
    # --- identical to exp11_model_variants.run_groups: orientation, smoothed PSpace on unclipped signals, weights
    inv_u = core.orientation_from_val({k: val_u[k][sel_idx] for k in m.COMPONENTS}, y_sel)
    sm = m.PSpace(val_u, inv_u, ia, "smooth", seed)
    pv_val = sm.pvals(val_u, "val")
    pv_test = {"test": sm.pvals(test_u, "test")}
    pv_sel = m.subset(pv_val, sel_idx)
    W = {rule: m.search_rule_weights(pv_sel, y_sel, rule, seed=seed) for rule in a.rule_list}
    rows, scores = [], {}
    n_check = 0
    for rule in a.rule_list:
        w, j = W[rule]
        T_val = m.combine(pv_val, rule, w)
        thr = fit_thresholds_supervised(T_val, y_all)
        specs = [("C_pooled", "none", "pooled", None, ctx, "V3_smooth" + RULE_SUFFIX[rule], True),
                 ("C_mondrian_auraK", "auraK", "mondrian", mon_a, ctx, "V3_mondrian" + RULE_SUFFIX[rule], False),
                 ("C_mondrian_ownK", "ownK", "mondrian", mon_o, ctx_own, "V3_mondrianOwnK" + RULE_SUFFIX[rule], False)]
        for rname, cname, final, mon, cx, stem, want_S in specs:
            kp = {}
            r11 = x11.emit_two_stage(cx, pv_val, pv_test, rule, w, j, "smooth", stem, "exp13", {"weights": "learned"},
                                     final=final, mondrian=mon, want_S=want_S, keep_p=kp)
            T, p = kp["test"]
            scores[f"T_{rule}"] = T.astype(np.float32)
            scores[f"p_{rule}_{cname}"] = p.astype(np.float32)
            for r in r11:
                is_S = r["rule"] == "S"
                al = np.nan if is_S else float(r["alpha"])
                pred = decide(T, thr)[0] if is_S else (p <= al).astype(int)
                if abs(c8.pred_metrics(y_t, pred)["macro_f1"] - float(r["macro_f1"])) > 1e-12:
                    raise RuntimeError(f"internal check: prediction of {r['variant']} not reproduced")
                n_check += 1
                row = {**base, "method": AURA_METHOD[rule], "rule": "S" if is_S else rname,
                       "ref": "val" if is_S else "B", "alpha": al, "pvals": "smooth",
                       "categories": "none" if is_S else cname, "variant": r["variant"],
                       **{k: r.get(k) for k in METRICS},
                       "n_ref": np.nan if is_S else int(len(ib)),
                       "n_categories": np.nan if is_S else (1 if final == "pooled" else r.get("n_categories")),
                       "frac_test_merged": r.get("frac_test_merged"), "n_unique_p": r.get("n_unique_pT"),
                       "k_clusters": K, "n_cat_auraK": ncat_a, "n_cat_ownK": ncat_o,
                       "discovery": disc["method"], "raw_discovery": disc["raw_method"],
                       "w_r": w["r"], "w_c": w["c"], "w_d": w["d"], "w_x": w["x"], "val_J": j,
                       "threshold": float(thr["suspicious"]) if is_S else np.nan,
                       "fit_s": F["fit_s"], "device": str(F["device"])}
                row.update(diag_fields(pred, y_t, cat_test_a, cat_test_o, al))
                rows.append(row)
    record = {"K": K, "discovery": disc["method"], "raw_discovery": disc["raw_method"],
              "inv_unclipped": {k: bool(v) for k, v in inv_u.items()},
              "weights": {r: {"w": W[r][0], "J": W[r][1]} for r in a.rule_list},
              "auraK_own_clusters": [int(g) for g in own_a], "ownK_own_clusters": [int(g) for g in own_o],
              "A_counts_auraK": np.bincount(a_val[ia], minlength=K).tolist(),
              "B_counts_auraK": np.bincount(a_val[ib], minlength=K).tolist(),
              "A_counts_ownK": np.bincount(o_val[ia], minlength=K).tolist(),
              "selfcheck_signals": F["selfcheck"], "n_prediction_checks": n_check}
    if a.crosscheck:
        record["crosscheck_exp11_run_groups"] = crosscheck_run_groups(F, rows, setting, seed, y_t, a11, X_ae, X_val, mdir)
    return rows, record, scores


def crosscheck_run_groups(F, rows, setting, seed, y_test, a11, X_ae, X_val, mdir):
    """Runs exp11's own orchestration (groups smooth + mondrian) on the same fit and compares."""
    col = _Collect()
    x11.run_groups(F, setting, seed, {"test": y_test}, ["smooth", "mondrian"], a11, col, X_ae, X_val, mdir)
    ref = {r["variant"]: r for r in col.rows}
    worst, n, missing = 0.0, 0, 0
    for r in rows:
        if r["categories"] == "ownK":
            continue
        q = ref.get(r["variant"])
        if q is None:
            missing += 1
            continue
        for k in METRICS + ["w_r", "w_c", "w_d", "w_x"]:
            a_, b_ = float(r[k]), float(q[k])
            if np.isnan(a_) and np.isnan(b_):
                continue
            worst = max(worst, abs(a_ - b_))
            n += 1
    ok = worst <= 1e-12 and missing == 0
    C.log(f"cross-check vs exp11_model_variants.run_groups(smooth, mondrian): {n} numbers, max|diff| = {worst:.2e}, "
          f"missing variants {missing} -> {'IDENTICAL' if ok else 'NOT IDENTICAL'}")
    if not ok:
        raise RuntimeError("AURA rows differ from exp11_model_variants.run_groups on the same fit")
    return {"n": n, "max_abs_diff": worst}


# ----------------------------------------------------------------------------
# baseline unit
# ----------------------------------------------------------------------------
def fit_score_baseline(name, seed, sp, a):
    C.seed_everything(seed)
    t0 = time.time()
    det, src = c8.make_baseline(name, a, seed)
    det.fit(sp["X_ae_train"])
    fit_s = time.time() - t0
    if name in JOINT_SCORING or getattr(det, "joint", False):
        s_all = det.score(np.vstack([sp["X_val"], sp["X_test"]]))
        nv = len(sp["X_val"])
        s_val, s_test = s_all[:nv], s_all[nv:]
    else:
        s_val, s_test = det.score(sp["X_val"]), det.score(sp["X_test"])
    s_val, nb1 = c8.sanitize(s_val)
    s_test, nb2 = c8.sanitize(s_test)
    secs = time.time() - t0
    del det
    c8.free_memory()
    if len(s_val) != len(sp["y_val"]) or len(s_test) != len(sp["y_test"]):
        raise RuntimeError(f"{name}: score length does not match the window length")
    return {"s_val": s_val, "s_test": s_test, "fit_s": fit_s, "seconds": secs, "n_nonfinite": nb1 + nb2, "source": src}


def baseline_unit(name, res, cats, y_val, y_test, seed, a, base):
    sel_idx, cal_idx, ia, ib = cats["sel_idx"], cats["cal_idx"], cats["ia"], cats["ib"]
    K = int(cats["K"])
    y_all = np.asarray(y_val).astype(int)
    y_t = np.asarray(y_test).astype(int)
    invert = c8.orientation_single(res["s_val"], y_all, sel_idx, name=name)
    sv = -res["s_val"] if invert else res["s_val"]
    st = -res["s_test"] if invert else res["s_test"]
    thr = fit_thresholds_supervised(sv, y_all)
    ev = c8.ScoreEval(y_t, st)
    cat_a, own_a, ncat_a = taxonomy(cats["a_val"], ia, K, a.mondrian_min)
    cat_o, own_o, ncat_o = taxonomy(cats["o_val"], ia, K, a.mondrian_min)
    tax = {"auraK": (cat_a, ncat_a, cats["a_val"], cats["a_test"]), "ownK": (cat_o, ncat_o, cats["o_val"], cats["o_test"])}
    cat_test_a, cat_test_o = cat_a[cats["a_test"]], cat_o[cats["o_test"]]
    u = m.uniform_draws(seed, "final_test", "pT", len(st))       # AURA's final-step draws (common random numbers)
    shared = {**base, "method": name, "pvals": "smooth", "k_clusters": K, "n_cat_auraK": ncat_a, "n_cat_ownK": ncat_o,
              "invert": int(bool(invert)), "n_nonfinite": res["n_nonfinite"], "fit_s": res["fit_s"]}
    rows = []
    pred = decide(st, thr)[0]
    r = {**shared, "rule": "S", "ref": "val", "alpha": np.nan, "categories": "none", "variant": f"{name}_S",
         "threshold": float(thr["suspicious"]), **ev.metrics(pred)}
    r.update(diag_fields(pred, y_t, cat_test_a, cat_test_o, np.nan))
    rows.append(r)
    out_p = {}
    for refname, ridx in (("B", ib), ("AB", cal_idx)):
        ref_sorted = np.sort(sv[ridx])
        variants = [("C_pooled", "none", m.final_p(st, ref_sorted, "smooth", u), 1, np.nan)]
        for cname, (cat_of, ncat, av, at) in tax.items():
            ct = cat_of[at]
            p = m.mondrian_p(st, ct, sv[ridx], cat_of[av[ridx]], "smooth", u, fallback=a.mondrian_fallback)
            variants.append((f"C_mondrian_{cname}", cname, p, ncat, float(np.mean(ct == -1))))
        for rname, cname, p, ncat, fmerged in variants:
            out_p[f"p_{cname}_{refname}"] = p.astype(np.float32)
            for al in a.alpha_list:
                pred = (p <= al).astype(int)
                r = {**shared, "rule": rname, "ref": refname, "alpha": float(al), "categories": cname,
                     "variant": f"{name}_{rname}_{refname}_{c8.alpha_tag(al)}", "n_ref": int(len(ridx)),
                     "n_categories": ncat, "frac_test_merged": fmerged, "n_unique_p": m.n_unique(p), **ev.metrics(pred)}
                r.update(diag_fields(pred, y_t, cat_test_a, cat_test_o, al))
                rows.append(r)
    return rows, out_p


# ----------------------------------------------------------------------------
# planning
# ----------------------------------------------------------------------------
def _ledger_done(a):
    """Finished units listed in the ledger of the output file (the plan skips them)."""
    path = os.path.splitext(os.path.join(a.results_dir, a.out_name))[0] + "_done.jsonl"
    done = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if d.get("status") == "ok":
                        done.add(tuple(str(x) for x in d["key"]))
                except Exception:
                    pass
    return done


def print_plan(a):
    C.log("PLAN (nothing is run). Seconds per unit measured on the lab server (RTX 4000 Ada, 32 cores) in the "
          "exp8 / exp9 / exp11 runs; CICIDS2017 KNN is an estimate. Units already in the ledger are skipped.")
    done = _ledger_done(a)
    total = 0.0
    for d in a.datasets_map:
        ps = PLAN_SECONDS.get(d, PLAN_SECONDS["TON-IoT"])
        units = ["AURA"] + a.baseline_list
        dsum, n_open, parts = 0.0, 0, set()
        for ss in a.split_seed_list:
            for seed in a.seed_list:
                for u in units:
                    if (d, a.fit_scope, str(ss), str(seed), u) in done:
                        continue
                    n_open += 1
                    parts.add(ss)
                    dsum += ps.get(u, 0.0) * (1.5 if (a.crosscheck and u == "AURA") else 1.0)
        dsum += ps["LOAD"] * len(parts)
        C.log(f"  {d}: {len(a.split_seed_list)} partitions x {len(a.seed_list)} seeds, units {units}: "
              f"{n_open} open unit(s) -> about {C.fmt_hms(dsum)}")
        total += dsum
    C.log(f"TOTAL about {C.fmt_hms(total)} sequential (allow +30% for a shared machine)")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    a = parse_args()
    if a.plan:
        print_plan(a)
        return 0
    os.makedirs(a.results_dir, exist_ok=True)
    C.set_log_file(os.path.join(a.results_dir, "exp13_log.txt"))
    C.log(f"exp13_mondrian_confirm {BUNDLE_VERSION} | " + " ".join(sys.argv[1:]))
    _, _, _, problems, _ = C.preflight(need_baselines=[b for b in a.baseline_list if b in ("LUNAR", "AE", "IFOREST")])
    errs = c8.preflight_baselines(a.baseline_list)
    if problems or errs:
        for e in errs:
            C.log("preflight PROBLEM: " + e)
        raise SystemExit("preflight failed; nothing was run")
    a11 = exp11_args(a)
    out_csv = os.path.join(a.results_dir, a.out_name)
    stem = os.path.splitext(out_csv)[0]
    config = {"bundle": BUNDLE_VERSION, "quick": bool(a.quick), "quick_rows": a.quick_rows if a.quick else None,
              "latent_dim": a.latent_dim, "epochs": a.epochs, "batch_size": a.batch_size, "k_clusters": a.k_clusters,
              "discovery_components": a.discovery_components, "discovery_reg_covar": a.discovery_reg_covar,
              "ae_contamination": a.ae_contamination, "no_global_seed": a.no_global_seed,
              "alphas": [float(x) for x in a.alpha_list], "main_rules": a.rule_list, "mondrian_min": a.mondrian_min,
              "mondrian_fallback": a.mondrian_fallback, "deep_epochs": a.deep_epochs,
              "max_train_lunar": a.max_train_lunar, "max_train_deep": a.max_train_deep,
              "ecod_contamination": a.ecod_contamination, "dif_n_ensemble": a.dif_n_ensemble,
              "dif_n_estimators": a.dif_n_estimators}
    if a.fresh and os.path.exists(stem + "_config.json"):
        os.remove(stem + "_config.json")
    C.check_run_config(stem + "_config.json", config, allow_change=a.allow_config_change)
    rl = C.ResultLog(out_csv, COLS, KEY_FIELDS, fresh=a.fresh, retry_failed=a.retry_failed)
    C.log(f"output {out_csv} | {rl.n_done()} unit(s) already finished | datasets {list(a.datasets_map)} | "
          f"splits {a.split_seed_list} | seeds {a.seed_list} | fit_scope {a.fit_scope} | baselines {a.baseline_list} | "
          f"alphas {a.alpha_list} | mondrian_min {a.mondrian_min} | device {c8.device_name()}")
    if a.quick:
        C.log("*** QUICK RUN: 20,000 rows, 3 epochs; the numbers only check the code ***")
    meta_path = os.path.join(a.results_dir, "mondrian_confirm_meta.jsonl")
    units_all = ["AURA"] + a.baseline_list
    failures, t_start = [], time.time()

    def key(d, ss, seed, u):
        return rl.key(setting=d, fit_scope=a.fit_scope, split_seed=ss, seed=seed, unit=u)

    def open_units(d, ss, seed):
        return [u for u in units_all if not rl.is_done(key(d, ss, seed, u))
                and not (rl.is_failed(key(d, ss, seed, u)) and not a.retry_failed)]

    for dname, dpath in a.datasets_map.items():
        if not any(open_units(dname, ss, s) for ss in a.split_seed_list for s in a.seed_list):
            C.log(f"{dname}: every unit is finished, dataset not loaded")
            continue
        try:
            df_raw, path_used, n_full = C.load_dataset(dpath, quick_rows=a.quick_rows if a.quick else None, quick_seed=0,
                                                       quick_dir=a.models_dir, name=dname)
        except Exception as ex:
            C.log(f"!!! FAILED loading {dname}: {C.format_exc(ex)}")
            failures.append((dname, "load", str(ex)))
            continue
        for ss in a.split_seed_list:
            if not any(open_units(dname, ss, s) for s in a.seed_list):
                continue
            art = os.path.join(a.models_dir, "partitions", dname.replace(" ", "_"), f"split{ss}_{a.fit_scope}")
            t0 = time.time()
            try:
                sp, meta = C.preprocess_partition(df_raw, art, split_seed=ss, fit_scope=a.fit_scope,
                                                  ae_contamination=a.ae_contamination, results_dir=None)
            except Exception as ex:
                C.log(f"!!! FAILED preprocessing {dname} split {ss}: {C.format_exc(ex)}")
                failures.append((dname, ss, "preprocess", str(ex)))
                continue
            C.log(f"{dname} split {ss} ({a.fit_scope}): preprocessing {time.time() - t0:.0f}s, partition {meta['partition_hash']}")
            with open(meta_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"setting": dname, **meta, "data_path": path_used, "quick": bool(a.quick)}) + "\n")
            X_ae, X_val, X_test = sp["X_ae_train"], sp["X_val"], sp["X_test"]
            y_val, y_test = np.asarray(sp["y_val"]).astype(int), np.asarray(sp["y_test"]).astype(int)
            for seed in a.seed_list:
                todo = open_units(dname, ss, seed)
                if not todo:
                    continue
                tag = f"{dname.replace(' ', '_')}_split{ss}_{a.fit_scope}_seed{seed}"
                mdir = os.path.join(art, "aura")
                cache_path = os.path.join(a.models_dir, "exp13_categories", tag + ".npz")
                score_dir = os.path.join(a.models_dir, "exp13_scores")
                sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
                ia, ib = c8.ab_halves(cal_idx, seed)
                base0 = {"setting": dname, "fit_scope": a.fit_scope, "split_seed": ss, "seed": seed,
                         "n_sel": int(len(sel_idx)), "n_cal": int(len(cal_idx)), "n_ref_A": int(len(ia)),
                         "n_ref_B": int(len(ib)), "n_ae_train": meta["n_ae_train"], "n_val": meta["n_val"],
                         "n_test": meta["n_test"], "n_benign_test": meta["n_benign_test"],
                         "partition_hash": meta["partition_hash"], "quick": int(bool(a.quick)), "device": c8.device_name()}
                cats = load_npz(cache_path) if os.path.exists(cache_path) else None
                if cats is not None and (len(cats["a_val"]) != len(y_val) or len(cats["a_test"]) != len(y_test)
                                         or not np.array_equal(cats["cal_idx"], cal_idx)):
                    C.log(f"category cache {cache_path} does not match this partition; it is rebuilt")
                    cats = None
                F = None
                for unit in todo:
                    C.log(f">>> {dname} | split {ss} | seed {seed} | {unit}   (elapsed {C.fmt_hms(time.time() - t_start)})")
                    t0 = time.time()
                    k = key(dname, ss, seed, unit)
                    try:
                        base = {**base0, "unit": unit}
                        if F is None and (unit == "AURA" or cats is None):
                            if unit != "AURA":
                                C.log("no category cache: refitting AURA's representation for the categories "
                                      "(same seeding; rows of the AURA unit are not rewritten)")
                            F = x11.fit_and_score(dname, seed, X_ae, X_val, y_val, {"test": (X_test, y_test)}, a11, mdir)
                            new = categories_from_fit(F, X_ae, X_val, X_test, seed, os.path.join(art, f"ownK_seed{seed}"))
                            if cats is not None and not (np.array_equal(cats["a_val"], new["a_val"])
                                                         and np.array_equal(cats["o_val"], new["o_val"])):
                                C.log("WARNING: the refit gave other cluster assignments than the cache (GPU "
                                      "non-determinism?); the new ones are used and cached")
                            cats = new
                            save_npz(cache_path, cats)
                        if unit == "AURA":
                            rows, rec, scores = aura_unit(F, cats, y_val, y_test, dname, seed, a, a11, base, X_ae, X_val, mdir)
                            rec.update({"setting": dname, "fit_scope": a.fit_scope, "split_seed": ss, "seed": seed,
                                        "partition_hash": meta["partition_hash"], "fit_s": F["fit_s"],
                                        "own_kmeans_s": float(cats.get("own_kmeans_s", np.nan))})
                            c8.write_json(os.path.join(a.results_dir, "per_seed", f"exp13_{tag}.json"), rec)
                        else:
                            res = fit_score_baseline(unit, seed, sp, a)
                            rows, scores = baseline_unit(unit, res, cats, y_val, y_test, seed, a, base)
                            scores["s_val"] = res["s_val"].astype(np.float32)
                            scores["s_test"] = res["s_test"].astype(np.float32)
                        if not a.no_save_scores:
                            save_npz(os.path.join(score_dir, f"{tag}_{unit}.npz"), scores)
                        secs = time.time() - t0
                        rows = [{c: r.get(c) for c in COLS} for r in rows]     # fixed schema (drops extra metric keys)
                        for r in rows:
                            r["seconds"] = round(secs, 2)
                        rl.append(k, rows, seconds=round(secs, 2))
                        show = [r for r in rows if r["rule"] != "S" and r["alpha"] == 0.05 and r["ref"] in ("B", "AB")
                                and r["method"] in ("AURA-Stouffer", unit)]
                        C.log(f"<<< {dname} split {ss} seed {seed} {unit}: {len(rows)} rows in {secs:.0f}s")
                        for r in show:
                            C.log(f"      {r['method']:14s} {r['rule']:17s} ref={r['ref']:2s} a=0.05  Macro-F1 {r['macro_f1']:.4f}  "
                                  f"FPR {r['benign_fpr']:.4f}  cat_fpr_max {r['cat_fpr_max']:.3f}  n_cat {r['n_categories']}")
                    except KeyboardInterrupt:
                        raise
                    except Exception as ex:
                        C.log(f"!!! FAILED {dname} split {ss} seed {seed} {unit}: {C.format_exc(ex)}")
                        rl.mark_failed(k, f"{type(ex).__name__}: {ex}")
                        failures.append((dname, ss, seed, unit, f"{type(ex).__name__}: {ex}"))
                        c8.free_memory()
                F = None
                c8.free_memory()
            del sp
        del df_raw
        c8.free_memory()
    C.log(f"finished in {C.fmt_hms(time.time() - t_start)}; {rl.n_done()} unit(s) in {out_csv}")
    summarise(out_csv)
    if failures:
        C.log(f"{len(failures)} unit(s) FAILED; they are skipped on a rerun unless --retry_failed is given:")
        for f_ in failures:
            C.log("   " + " | ".join(str(x) for x in f_))
        return 2
    C.log("[exp13] all requested units finished.")
    return 0


def summarise(csv_path):
    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
    except Exception as ex:
        C.log(f"summary skipped: {ex}")
        return
    d = df[(df.rule != "S") & np.isclose(df.alpha.fillna(-1), 0.05)]
    if not len(d):
        return
    d = d.assign(m=d.method + " " + d.rule + " " + d.ref)
    piv = d.pivot_table(index="m", columns="setting", values=["macro_f1", "benign_fpr"], aggfunc="mean")
    C.log("\nalpha = 0.05, mean over finished runs\n" + piv.round(4).to_string())


if __name__ == "__main__":
    sys.exit(main())
