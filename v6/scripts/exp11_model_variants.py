r"""
exp11_model_variants.py  --  Part 3 of the AURA v6 bundle (model variants that answer the reviewers)
=====================================================================================================
One AURA fit per (dataset, seed), with EXACTLY the split, preprocessing, V_sel / V_cal split, benign
reference halves A and B and fitted components of `exp7_aura_v5.py` (standard and temporal
protocols). Every variant below re-uses that fit; none retrains the autoencoder.

Variant groups (--variants, default: all that apply to the protocol)
  det       V3_det_clipped      release p-values on the release (clipped) signals   (== V2_conf of exp7)
            V3_det_unclipped    release p-values on unclipped candidate scores
  smooth    V3_smooth           smoothed (randomised) conformal p-values, components AND final step,
                                unclipped scores, learned Fisher weights (the proposed AURA v6 model)
            V3_smooth_stouffer  same p-values, learned Stouffer weights
  single    V3_single_{r,c,d,x} one evidence alone, two-stage, smoothed; V3_best_single = the one the
                                release would pick (composite J on V_sel)
  fuse      V3_fuse_{minp, minp_dx, minp_learned, cauchy, cauchy_learned, stouffer, stouffer_learned,
                     fisher_eq, fisher_learned}: fusion rules on the SAME smoothed component p-values,
                                every one re-conformalised on B (minp = CoFIDS-type minimum of the four;
                                minp_dx = minimum of the two detector evidences; minp_learned = weighted
                                Bonferroni, the MCDE form, weights by J; cauchy = ACAT)
  wo_r      V3_wo_r[_stouffer]  three evidences (c, d, x), learned weights: can the model drop r?
  U         V3_U[_stouffer]     AURA-U: detectors, orientations, K and weights chosen WITHOUT attack
                                labels, on surrogate anomalies built from benign V_sel rows only
  mondrian  V3_mondrian[_stouffer]  final step calibrated within latent K-means clusters (taxonomy fixed
                                from A; small clusters merged)
  temporal protocol only:
  release   REL_V2_conf_{S,C05,C01} and REL_V2_conf_C0x_recal_unlabelled from core.evaluate_variants
            (reproduces the temporal rows of the paper)
  recal     V3_recal[_stouffer] label-free re-calibration on Thursday (release trimming rule), smoothed
  aci       V3_aci_phiXX[_stouffer]  adaptive conformal inference over the chronological Thursday ->
            Friday stream, driven by a random audit of a fraction phi of the flows (USES THOSE LABELS)

Rules per variant: S (exact Macro-F1 threshold on the whole validation window, as every baseline)
and C at every --alphas (default 0.05, 0.01, 0.10).

Outputs (append + flush per (setting, seed, group); resume-safe: run the same command again)
  <out_root>/aura_v6/model_variants_per_seed<tag>.csv        standard protocol
  <out_root>/aura_v6/temporal_variants_per_seed<tag>.csv     day-ordered CICIDS2017
  ..._done.tsv resume logs, per_seed/<setting>_seed<k>_exp11.json (selections, weights), run_config_exp11<tag>.json
  (--quick writes to <out_root>/aura_v6_quick)

Usage (project root; needs exp8_common.py and exp11_core.py next to exp7_aura_v5.py)
  python exp11_model_variants.py --data_root data --out_root results_v2 --datasets TON-IoT --seeds 0 --quick
  python exp11_model_variants.py --data_root ~/data --out_root ~/aura_runs --datasets TON-IoT,Edge-IIoT,CICIoT2023 --seeds 0-9
  python exp11_model_variants.py --data_root ~/data --out_root ~/aura_runs --datasets CICIDS2017-temporal --seeds 0-4
"""
import exp8_common as c8          # must be first: applies --threads before NumPy is imported

import os
import sys
import glob
import json
import random
import time
import argparse
import warnings
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import aura_v5_core as core
import exp11_core as m
import exp7_aura_v5 as exp7
from src.data_preprocessing import run_preprocessing
from src.latent_extraction import extract_latent
from src.reconstruction_error import compute_reconstruction_error
from src.cluster_distance import compute_cluster_distance
from src.clustering import select_k, fit_minibatch_kmeans
from src.threat_decision import fit_thresholds_supervised, decide
from src import threat_discovery as td

COMPONENTS = core.COMPONENTS
TEMPORAL_NAME = "CICIDS2017-temporal"
DATASET_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017", TEMPORAL_NAME]
STANDARD_GROUPS = ["det", "smooth", "single", "fuse", "wo_r", "U", "mondrian"]
TEMPORAL_GROUPS = ["release", "det", "smooth", "mondrian", "recal", "aci"]
ALL_GROUPS = ["release", "det", "smooth", "single", "fuse", "wo_r", "U", "mondrian", "recal", "aci"]
RULE_SUFFIX = {"fisher": "", "stouffer": "_stouffer"}

COLUMNS = [
    # identification (the first block mirrors results/aura_v5/standard_per_seed.csv)
    "setting", "test", "seed", "method", "group", "variant", "rule", "alpha",
    "pvals", "clip", "fusion", "weights", "selection", "final_cal",
    # metrics: the same columns as standard_per_seed.csv
    "macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
    "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1",
    # model description
    "w_r", "w_c", "w_d", "w_x", "val_J", "best_single", "discovery", "raw_discovery", "k_clusters",
    # conformal diagnostics
    "n_ref_A", "n_ref_B", "n_unique_pT", "n_unique_T", "p_min_test", "frac_test_at_p_min", "threshold",
    "n_test", "n_test_benign",
    # Mondrian / per-cluster calibration
    "n_categories", "frac_test_merged", "cat_fpr_min", "cat_fpr_max", "cat_fpr_maxdev", "n_cat_eval",
    # ACI
    "phi", "gamma", "n_audited", "n_feedback", "alpha_end", "alpha_min_traj", "alpha_max_traj", "audit_fpr",
    # AURA-U
    "n_surr_benign", "n_surr_anom", "same_selection_as_labelled",
    # bookkeeping
    "fit_s", "group_s", "device", "fit_scope", "quick",
]


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_seeds(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6 part 3: model variants on one shared fit",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datasets", type=str, default=",".join(DATASET_ORDER),
                   help="comma list of " + ", ".join(DATASET_ORDER) + f" ({TEMPORAL_NAME} = day-ordered protocol)")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--out_root", type=str, default="results_v2")
    p.add_argument("--temporal_path", type=str, default=None, help="folder of the per-day CSVs (default <data_root>/CICIDS2017_days)")
    p.add_argument("--seeds", type=str, default=None, help="e.g. 0-9 or 0,3,5 (default 0-9 standard, 0-4 temporal)")
    p.add_argument("--temporal_seeds", type=str, default=None, help="seeds for the temporal protocol (default: --seeds, else 0-4)")
    p.add_argument("--variants", type=str, default="all", help="comma list of groups: " + ",".join(ALL_GROUPS))
    p.add_argument("--alphas", type=str, default="0.05,0.01,0.10")
    p.add_argument("--main_rules", type=str, default="fisher,stouffer",
                   help="learned fusion rules used by smooth/wo_r/U/mondrian/recal/aci (fisher = AURA as published)")
    p.add_argument("--mondrian_min", type=int, default=100, help="a cluster with >= this many flows in A is its own category")
    p.add_argument("--mondrian_fallback", choices=["merged", "pooled"], default="merged")
    p.add_argument("--aci_phis", type=str, default="0.01,0.05")
    p.add_argument("--aci_gammas", type=str, default="0.005")
    p.add_argument("--u_max_benign", type=int, default=20000, help="benign V_sel rows used to build the AURA-U surrogate set")
    p.add_argument("--u_tail_frac", type=float, default=0.25)
    p.add_argument("--quick", action="store_true", help="dry run: 20,000 rows (temporal: 3%% of each file), 3 epochs, -> aura_v6_quick")
    p.add_argument("--max_rows", type=int, default=None)
    p.add_argument("--sample_frac", type=float, default=None, help="temporal: uniform row subsample per file (testing only)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--no_global_seed", action="store_true")
    p.add_argument("--crosscheck", action="store_true",
                   help="standard protocol: also run core.evaluate_variants and check V3_det_clipped == V2_conf (temporal: always)")
    # temporal protocol: same names and defaults as exp7_aura_v5.py temporal
    p.add_argument("--mode", type=str, default="files", choices=["files", "timestamp"])
    p.add_argument("--train_days", type=str, default="monday,tuesday")
    p.add_argument("--cal_days", type=str, default="wednesday")
    p.add_argument("--test_days", type=str, default="thursday,friday")
    p.add_argument("--recal_days", type=str, default="thursday")
    # AURA settings: identical names and defaults to exp7_aura_v5.py
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--fit_scope", default="all", choices=["all", "train"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--models_dir", type=str, default=None, help="default <out_root>/models_v6_part3")
    p.add_argument("--results_dir", type=str, default=None, help="default <out_root>/aura_v6")
    a = p.parse_args()
    a.results_dir = str(Path(a.results_dir).expanduser()) if a.results_dir else str(Path(a.out_root).expanduser() / "aura_v6")
    a.models_dir = str(Path(a.models_dir).expanduser()) if a.models_dir else str(Path(a.out_root).expanduser() / "models_v6_part3")
    a.alpha_list = c8.parse_alphas(a.alphas)
    a.rule_list = [r.strip().lower() for r in a.main_rules.split(",") if r.strip()]
    for r in a.rule_list:
        if r not in RULE_SUFFIX:
            raise SystemExit(f"--main_rules: {r!r} not in {list(RULE_SUFFIX)}")
    a.phi_list = [float(x) for x in a.aci_phis.split(",") if x.strip()]
    a.gamma_list = [float(x) for x in a.aci_gammas.split(",") if x.strip()]
    want = ALL_GROUPS if a.variants.strip().lower() == "all" else [v.strip() for v in a.variants.split(",") if v.strip()]
    bad = [v for v in want if v not in ALL_GROUPS]
    if bad:
        raise SystemExit(f"--variants: unknown {bad}; choose from {ALL_GROUPS}")
    a.groups = want
    a.seed_list = parse_seeds(a.seeds) if a.seeds else list(range(10))
    a.temporal_seed_list = parse_seeds(a.temporal_seeds) if a.temporal_seeds else (parse_seeds(a.seeds) if a.seeds else list(range(5)))
    names = [x.strip() for x in a.datasets.split(",") if x.strip()]
    low = {n.lower(): n for n in DATASET_ORDER}
    ds = {}
    for n in names:
        if n.lower() not in low:
            raise SystemExit(f"--datasets: unknown {n!r}; available {DATASET_ORDER}")
        n = low[n.lower()]
        if n == TEMPORAL_NAME:
            r = Path(a.temporal_path).expanduser() if a.temporal_path else c8.resolve_dataset_dir(a.data_root, "CICIDS2017_days")
        else:
            r = c8.resolve_dataset_dir(a.data_root, n)
        ds[n] = str(r) if r is not None else str(Path(a.data_root).expanduser() / c8.DATA_DIR_CANDIDATES.get(n, [n])[0])
    a.dataset_map = ds
    for d in ("train_days", "cal_days", "test_days", "recal_days"):
        setattr(a, d + "_list", [x.strip().lower() for x in getattr(a, d).split(",") if x.strip()])
    if a.quick:
        a.max_rows = a.max_rows or 20000
        a.sample_frac = a.sample_frac or 0.03
        a.epochs = min(a.epochs, 3)
        a.results_dir = str(Path(a.results_dir)) + "_quick"
        a.models_dir = str(Path(a.models_dir)) + "_quick"
    a.reduced = bool(a.quick or a.max_rows or a.sample_frac)
    return a


# ----------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------
def subsample_splits(splits, max_rows, seed=42, min_benign=80):
    """Testing only: stratified subsample of every split (same rule as exp8_conformal_baselines)."""
    n_tot = (len(splits["X_val"]) + len(splits["X_test"])) / 0.4
    frac = min(1.0, max_rows / max(n_tot, 1.0))
    if frac >= 1.0:
        return splits
    rng = np.random.default_rng(seed)
    out = dict(splits)
    n_ae = max(200, int(round(frac * len(splits["X_ae_train"]))))
    idx = np.sort(rng.choice(len(splits["X_ae_train"]), size=min(n_ae, len(splits["X_ae_train"])), replace=False))
    out["X_ae_train"] = splits["X_ae_train"][idx]
    for part in ("val", "test"):
        y = np.asarray(splits[f"y_{part}"])
        keep = []
        for cls in (0, 1):
            ii = np.where(y == cls)[0]
            k = min(len(ii), max(int(round(frac * len(ii))), min_benign if cls == 0 else 20))
            keep.append(rng.choice(ii, size=k, replace=False))
        keep = np.sort(np.concatenate(keep))
        out[f"X_{part}"] = splits[f"X_{part}"][keep]
        out[f"y_{part}"] = y[keep]
    print(f"[exp11] SUBSAMPLE (testing only): AE-train {len(out['X_ae_train'])} | val {len(out['X_val'])} | test {len(out['X_test'])}")
    return out


def _chrono_file_key(name):
    """Within-day chronological rank of a CICIDS2017 MachineLearningCVE file (alphabetical order
    puts Afternoon before Morning and DDos before PortScan)."""
    n = name.lower()
    k = 0.0 if "morning" in n else (1.0 if "afternoon" in n else 0.5)
    if "portscan" in n:
        k += 0.1
    elif "ddos" in n:
        k += 0.2
    return k


def load_days_with_order(ns):
    """exp3_temporal_cicids2017.load_days (files mode), plus a chronological key per row.
    The frames are concatenated in the SAME order as load_days, so the encoded arrays are those
    of exp7; the key is used only to order the ACI stream."""
    import exp3_temporal_cicids2017 as tmod
    if ns.mode != "files":
        frames = tmod.load_days(ns)
        print("[exp11] WARNING: --mode timestamp: the ACI stream uses the row order of the files")
        return frames, {d: np.arange(len(f), dtype=np.float64) for d, f in frames.items()}
    paths = sorted(glob.glob(os.path.join(ns.data_path, "*.csv"))) if os.path.isdir(ns.data_path) else [ns.data_path]
    if not paths:
        raise SystemExit(f"No CSV files in {ns.data_path}")
    frames, keys = {}, {}
    for pth in paths:
        name = os.path.basename(pth).lower()
        day = next((d for d in tmod.DAYS if d in name), None)
        if day is None:
            print(f"[exp11] no weekday in file name, skipped: {os.path.basename(pth)}")
            continue
        df = tmod._read_csv(pth)
        if ns.sample_frac:
            df = df.sample(frac=ns.sample_frac, random_state=42)
        key = _chrono_file_key(name) * 1e9 + np.asarray(df.index, dtype=np.float64)
        print(f"[exp11] {day:9s} <- {os.path.basename(pth)} ({len(df)} rows, within-day rank {_chrono_file_key(name):.1f})")
        frames.setdefault(day, []).append(df)
        keys.setdefault(day, []).append(key)
    if not frames:
        raise SystemExit("No file name contained a weekday.")
    return ({d: pd.concat(v, ignore_index=True) for d, v in frames.items()},
            {d: np.concatenate(v) for d, v in keys.items()})


def seed_all(seed, args=None):
    """PyOD's LUNAR (and other library code) draws from the GLOBAL NumPy / Python / torch generators,
    which exp7 never seeds, so two identical exp7 runs can differ. Seed all three at the start of every
    (dataset, seed) fit and again at the start of every variant group. --no_global_seed turns it off."""
    if args is not None and getattr(args, "no_global_seed", False):
        return
    random.seed(int(seed))
    c8.seed_everything(seed)          # np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all


# ----------------------------------------------------------------------------
# signals
# ----------------------------------------------------------------------------
def signals_assign(model, device, km, disc, X):
    """(released, unclipped, cluster assignment, n_nonfinite). released == core.raw_signals()."""
    recon = np.asarray(compute_reconstruction_error(model, X, device), float)
    Z = extract_latent(model, X, device)
    clus, assign = compute_cluster_distance(km, Z)
    d_c, d_u = c8._latent_pair(Z, disc)
    x_c, x_u = c8._raw_pair(X, disc)
    rel = {"r": recon, "c": np.asarray(clus, float), "d": np.asarray(d_c, float), "x": np.asarray(x_c, float)}
    unc = {"r": recon, "c": np.asarray(clus, float)}
    nb = 0
    for k, v in (("d", d_u), ("x", x_u)):
        unc[k], b = c8.sanitize(v)
        nb += b
    return rel, unc, np.asarray(assign, dtype=np.int64), nb


def select_label_free(model, device, km, disc, X_ae, X_s, y_s, args, seed, mdir):
    """AURA-U: K, the latent and raw detectors re-chosen by the release's own criteria, with the
    surrogate set (benign H1 vs synthetic anomalies) in place of the labelled V_sel. The candidate
    detectors themselves are the already fitted ones (they never used attack labels)."""
    Z_tr = extract_latent(model, X_ae, device)
    Z_s = extract_latent(model, X_s, device)
    if args.k_clusters is None:
        kU, _ = select_k(Z_s, y_ref=y_s, seed=seed)
    else:
        kU = km.n_clusters
    if kU == km.n_clusters:
        km_U = km                       # MiniBatchKMeans with the same data, K and seed is the same fit
    else:
        km_U = fit_minibatch_kmeans(Z_tr, k=kU, artifacts_dir=os.path.join(mdir, f"seed_{seed}_U"), seed=seed)
    n_comp = args.discovery_components if args.discovery_components is not None else km_U.n_clusters
    n_comp = max(1, min(n_comp, len(Z_tr) // 10 or 1))
    gmm_info = disc["gmm_info"] if n_comp == disc["n_components"] else td._fit_gmm(Z_tr, n_comp, args.discovery_reg_covar, seed)
    lat, latJ, lat_log = td._select_best_discovery_method(gmm_info, disc["knn_info"], disc["lof_info"], Z_s, y_s,
                                                          lunar_info=disc.get("lunar_info"))
    if disc.get("raw_infos"):
        raw, rawJ, raw_log = td._select_best_raw_method(disc["raw_infos"], X_s, y_s)
    else:
        raw, rawJ, raw_log = None, float("nan"), []
    disc_U = dict(disc)
    disc_U.update({"method": lat, "raw_method": raw, "gmm_info": gmm_info, "gmm": gmm_info["gmm"], "n_components": n_comp,
                   "search_log": lat_log, "raw_search_log": raw_log, "val_composite_score": latJ,
                   "raw_val_composite_score": rawJ})
    same = (km_U is km) and lat == disc["method"] and raw == disc.get("raw_method") and gmm_info is disc["gmm_info"]
    return km_U, disc_U, {"k_U": int(km_U.n_clusters), "latent_U": lat, "raw_U": raw, "latent_J_surr": latJ,
                          "raw_J_surr": rawJ, "same_as_labelled": bool(same), "n_comp_U": int(n_comp)}


# ----------------------------------------------------------------------------
# evaluation of one fused statistic (S rule + C rule at every alpha)
# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, setting, seed, y_val, sel_idx, ia, ib, tests_y, assign_val, assign_test, alphas, common):
        self.setting, self.seed = setting, int(seed)
        self.y_all = np.asarray(y_val).astype(int)
        self.sel_idx, self.ia, self.ib = sel_idx, ia, ib
        self.y_sel = self.y_all[sel_idx]
        self.tests_y = {t: np.asarray(y).astype(int) for t, y in tests_y.items()}
        self.assign_val, self.assign_test = assign_val, assign_test
        self.alphas = alphas
        self.common = dict(common)


def _row(ctx, test, group, variant_stem, extra):
    r = {c: np.nan for c in COLUMNS}
    r.update({"setting": ctx.setting, "test": test, "seed": ctx.seed, "method": "AURA", "group": group})
    r.update(ctx.common)
    r.update(extra)
    r["variant_stem"] = variant_stem
    return r


def emit_two_stage(ctx, pv_val, pv_test, rule, w, valJ, mode, stem, group, desc, final="pooled",
                   mondrian=None, want_S=True, keep_p=None):
    """pv_val: component p-values of every validation row; pv_test: test -> component p-values.
    Final reference = T on B (rows ib of the validation window). Returns rows; if keep_p is a dict,
    stores keep_p[test] = (T, p_T) for later use (ACI, re-calibration)."""
    T_val = m.combine(pv_val, rule, w)
    thr = fit_thresholds_supervised(T_val, ctx.y_all)
    T_B = T_val[ctx.ib]
    refB = np.sort(T_B)
    if final == "mondrian":
        cat_of, own = mondrian["cat_of"], mondrian["own"]
        cat_B = cat_of[ctx.assign_val[ctx.ib]]
    wcols = {"w_" + k: float(w.get(k, 0.0)) for k in COMPONENTS}
    rows = []
    for t, yt in ctx.tests_y.items():
        T = m.combine(pv_test[t], rule, w)
        ev = c8.ScoreEval(yt, T)
        base = {**desc, **wcols, "val_J": valJ, "pvals": mode, "fusion": rule, "final_cal": final,
                "n_ref_A": int(len(ctx.ia)), "n_ref_B": int(len(ctx.ib)), "n_unique_T": m.n_unique(T),
                "n_test": int(len(yt)), "n_test_benign": int((yt == 0).sum())}
        if want_S:
            r = _row(ctx, t, group, stem, {**base, "variant": f"{stem}_S", "rule": "S", "threshold": float(thr["suspicious"])})
            r.update(ev.metrics(decide(T, thr)[0]))
            rows.append(r)
        u = m.uniform_draws(ctx.seed, "final_" + t, "pT", len(T)) if mode == "smooth" else None
        extra_c = {}
        if final == "mondrian":
            cat_t = cat_of[ctx.assign_test[t]]
            p = m.mondrian_p(T, cat_t, T_B, cat_B, mode, u, fallback=mondrian["fallback"])
            extra_c = {"n_categories": int(len(own) + (1 if (cat_of == -1).any() else 0)),
                       "frac_test_merged": float(np.mean(cat_t == -1))}
        else:
            p = m.final_p(T, refB, mode, u)
        if keep_p is not None:
            keep_p[t] = (T, p)
        pmin = float(p.min()) if len(p) else np.nan
        for a in ctx.alphas:
            pred = (p <= a).astype(int)
            r = _row(ctx, t, group, stem, {**base, **extra_c, "variant": f"{stem}_{c8.alpha_tag(a)}", "rule": "C",
                                           "alpha": float(a), "n_unique_pT": m.n_unique(p), "p_min_test": pmin,
                                           "frac_test_at_p_min": float(np.mean(p == pmin))})
            r.update(ev.metrics(pred))
            r.update(m.cluster_fpr_stats(pred, yt, ctx.assign_test[t], a))
            rows.append(r)
    return rows


def crosscheck_core(det_rows, val_c, y_val, test_c, tests_y, seed, cal_idx):
    """V3_det_clipped must reproduce the release's V2_conf rows (core.evaluate_variants) exactly."""
    core_rows, _ = core.evaluate_variants(val_c, y_val, {t: (test_c[t], tests_y[t]) for t in tests_y}, seed,
                                          recal=None, with_ablation=False, cal_idx=cal_idx)
    cmap = {(r["variant"], r["test"]): r for r in core_rows}
    worst, n = 0.0, 0
    for r in det_rows:
        if r["clip"] != "clipped":
            continue
        v = r["variant"].replace("V3_det_clipped", "V2_conf")
        if (v, r["test"]) not in cmap:
            continue
        for k in ("macro_f1", "recall", "precision", "roc_auc", "pr_auc", "benign_fpr", "w_r", "w_c", "w_d", "w_x"):
            worst = max(worst, abs(float(r[k]) - float(cmap[(v, r["test"])][k]))); n += 1
    print(f"[exp11] cross-check V3_det_clipped vs core.evaluate_variants V2_conf ({n} numbers): max|diff| = {worst:.2e}"
          + ("" if worst <= 1e-9 else "   <-- NOT IDENTICAL"))
    return worst


def finalize(rows, t0):
    dt = time.time() - t0
    for r in rows:
        r["group_s"] = dt
        r.pop("variant_stem", None)
    return rows


def print_rows(rows, alpha=0.05):
    for r in rows:
        if r["rule"] == "C" and abs(float(r["alpha"]) - alpha) < 1e-12:
            def _i(v):
                return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(int(v))
            print(f"      {r['variant']:34s} {r['test']:9s} MacroF1={float(r['macro_f1']):.4f} recall={float(r['recall']):.4f} "
                  f"benignFPR={float(r['benign_fpr']):.4f} uniq_pT={_i(r.get('n_unique_pT'))} |B|={_i(r.get('n_ref_B'))}")


# ----------------------------------------------------------------------------
# the shared fit and the variant groups
# ----------------------------------------------------------------------------
def fit_and_score(setting, seed, X_ae, X_val, y_val, tests_X, args, mdir, extra_X=None):
    sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
    ia, ib = c8.ab_halves(cal_idx, seed)
    y_val = np.asarray(y_val).astype(int)
    print(f"\n[exp11] {setting} seed {seed}: V_sel={len(sel_idx)} ({int(y_val[sel_idx].sum())} attacks) | "
          f"|A|={len(ia)} |B|={len(ib)}")
    seed_all(seed, args)
    t0 = time.time()
    model, device, km, disc = exp7.fit_representation(X_ae, X_val[sel_idx], y_val[sel_idx], args, seed, mdir)
    fit_s = time.time() - t0
    ok, dmax = c8.selfcheck_signals(model, device, km, disc, X_val, n_rows=2000, seed=seed)
    print(f"[exp11] signal self-check vs core.raw_signals: max|diff|={dmax:.2e} {'OK' if ok else 'MISMATCH'}")
    S = {"val": signals_assign(model, device, km, disc, X_val)}
    for t, (X, _) in tests_X.items():
        S[t] = signals_assign(model, device, km, disc, X)
    for t, X in (extra_X or {}).items():
        S[t] = signals_assign(model, device, km, disc, X)
    return {"model": model, "device": device, "km": km, "disc": disc, "fit_s": fit_s, "sel_idx": sel_idx,
            "cal_idx": cal_idx, "ia": ia, "ib": ib, "y_val": y_val, "S": S, "selfcheck": dmax}


def run_groups(F, setting, seed, tests_y, groups, args, out, X_ae, X_val, mdir, temporal=None):
    """Runs the requested variant groups on one fit F and appends each group's rows."""
    S, sel_idx, ia, ib, y_val = F["S"], F["sel_idx"], F["ia"], F["ib"], F["y_val"]
    km, disc = F["km"], F["disc"]
    tnames = list(tests_y)
    val_c, val_u, a_val, nb_v = S["val"]
    test_c = {t: S[t][0] for t in tnames}
    test_u = {t: S[t][1] for t in tnames}
    a_test = {t: S[t][2] for t in tnames}
    y_sel = y_val[sel_idx]
    common = {"discovery": disc["method"], "raw_discovery": disc["raw_method"], "k_clusters": int(km.n_clusters),
              "fit_s": F["fit_s"], "device": str(F["device"]), "fit_scope": args.fit_scope, "quick": int(args.reduced),
              "selection": "labels", "clip": "unclipped"}
    ctx = Ctx(setting, seed, y_val, sel_idx, ia, ib, tests_y, a_val, a_test, args.alpha_list, common)
    inv_c = core.orientation_from_val({k: val_c[k][sel_idx] for k in COMPONENTS}, y_sel)
    inv_u = core.orientation_from_val({k: val_u[k][sel_idx] for k in COMPONENTS}, y_sel)
    record = {"setting": setting, "seed": seed, "inv_clipped": inv_c, "inv_unclipped": inv_u,
              "discovery": disc["method"], "raw_discovery": disc["raw_method"], "k": int(km.n_clusters),
              "n_A": int(len(ia)), "n_B": int(len(ib)), "selfcheck": F["selfcheck"], "fit_s": F["fit_s"]}

    # smoothed space on unclipped signals: shared by several groups
    need_smooth = any(g in groups for g in ("smooth", "single", "fuse", "wo_r", "mondrian", "recal", "aci"))
    if need_smooth:
        sm = m.PSpace(val_u, inv_u, ia, "smooth", seed)
        pv_val = sm.pvals(val_u, "val")
        pv_test = {t: sm.pvals(test_u[t], t) for t in tnames}
        pv_sel = m.subset(pv_val, sel_idx)
        W = {}
        for rule in args.rule_list:
            W[rule] = m.search_rule_weights(pv_sel, y_sel, rule, seed=seed)
        record["w_smooth"] = {r: {"w": w, "J": j} for r, (w, j) in W.items()}

    def stem(base, rule):
        return base + RULE_SUFFIX[rule]

    def done(group, rows, t0):
        rows = finalize(rows, t0)
        out.append(setting, seed, group, rows)
        print_rows(rows)

    # ---- release rows (temporal: reproduces the paper's Table of the day-ordered protocol)
    if "release" in groups and temporal is not None:
        t0 = time.time()
        seed_all(seed, args)
        tests_c = {t: (test_c[t], tests_y[t]) for t in tnames}
        later = temporal["later"]
        recal = (S[temporal["recal_key"]][0], None, {t: tests_c[t] for t in later}) if later else None
        rel_rows, _ = core.evaluate_variants(val_c, y_val, tests_c, seed, recal=recal, with_ablation=False, cal_idx=F["cal_idx"])
        rows = []
        for rr in rel_rows:
            v = rr["variant"]
            if not (v.startswith("V2_conf_") and (v in ("V2_conf_S", "V2_conf_C05", "V2_conf_C01") or v.endswith("_recal_unlabelled"))):
                continue
            r = _row(ctx, rr["test"], "release", "REL", {"variant": "REL_" + v, "rule": "S" if v.endswith("_S") else "C",
                                                         "alpha": rr.get("alpha", np.nan), "pvals": "det", "clip": "clipped",
                                                         "fusion": "fisher", "weights": "learned",
                                                         "final_cal": "recal" if "recal" in v else "pooled",
                                                         "n_ref_A": int(len(ia)), "n_ref_B": int(len(ib))})
            for k in ("macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
                      "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1", "w_r", "w_c", "w_d", "w_x", "val_J"):
                r[k] = rr.get(k, np.nan)
            rows.append(r)
        done("release", rows, t0)

    # ---- det: release p-values on clipped and unclipped signals
    if "det" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        for clip, rv, rt, inv in (("clipped", val_c, test_c, inv_c), ("unclipped", val_u, test_u, inv_u)):
            ps = m.PSpace(rv, inv, ia, "det", seed)
            pvv = ps.pvals(rv, "val")
            pvt = {t: ps.pvals(rt[t], t) for t in tnames}
            w, j = m.search_rule_weights(m.subset(pvv, sel_idx), y_sel, "fisher", seed=seed)
            rows += emit_two_stage(ctx, pvv, pvt, "fisher", w, j, "det", f"V3_det_{clip}", "det",
                                   {"clip": clip, "weights": "learned"})
            record[f"w_det_{clip}"] = w
        if args.crosscheck or temporal is not None:
            record["crosscheck_det_clipped_vs_core"] = crosscheck_core(rows, val_c, y_val, test_c, tests_y, seed, F["cal_idx"])
        done("det", rows, t0)

    keep_pool = {}
    if "smooth" in groups or "aci" in groups or "recal" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        for rule in args.rule_list:
            kp = {}
            rows += emit_two_stage(ctx, pv_val, pv_test, rule, W[rule][0], W[rule][1], "smooth", stem("V3_smooth", rule),
                                   "smooth", {"weights": "learned"}, keep_p=kp)
            keep_pool[rule] = kp
        if "smooth" in groups:
            done("smooth", rows, t0)

    if "single" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        nv = core.normalised_space({k: val_u[k][sel_idx] for k in COMPONENTS}, {k: val_u[k][sel_idx] for k in COMPONENTS}, inv_u)
        best_k = max(COMPONENTS, key=lambda k: core.composite(y_sel, nv[k]))
        for k in COMPONENTS:
            rk = emit_two_stage(ctx, pv_val, pv_test, "fisher", m.one_hot(k), np.nan, "smooth", f"V3_single_{k}", "single",
                                {"weights": "one-hot", "best_single": k})
            rows += rk
            if k == best_k:
                for r in rk:
                    r2 = dict(r)
                    r2["variant"] = r["variant"].replace(f"V3_single_{k}", "V3_best_single")
                    rows.append(r2)
        record["best_single_unclipped"] = best_k
        done("single", rows, t0)

    if "fuse" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        eq4 = core.equal_weights()
        eq_dx = {"r": 0.0, "c": 0.0, "d": 0.5, "x": 0.5}
        specs = [("minp", "minp", eq4, "equal"), ("minp_dx", "minp", eq_dx, "equal"), ("cauchy", "cauchy", eq4, "equal"),
                 ("stouffer", "stouffer", eq4, "equal"), ("fisher_eq", "fisher", eq4, "equal")]
        for name, rule, w, wt in specs:
            rows += emit_two_stage(ctx, pv_val, pv_test, rule, w, np.nan, "smooth", f"V3_fuse_{name}", "fuse", {"weights": wt})
        fw = {}
        for name, rule in (("minp_learned", "minp"), ("cauchy_learned", "cauchy"), ("stouffer_learned", "stouffer"),
                           ("fisher_learned", "fisher")):
            w, j = W[rule] if rule in W else m.search_rule_weights(pv_sel, y_sel, rule, seed=seed)
            fw[name] = {"w": w, "J": j}
            rows += emit_two_stage(ctx, pv_val, pv_test, rule, w, j, "smooth", f"V3_fuse_{name}", "fuse", {"weights": "learned"})
        record["w_fuse"] = fw
        done("fuse", rows, t0)

    if "wo_r" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        for rule in args.rule_list:
            w, j = m.search_rule_weights(pv_sel, y_sel, rule, active=("c", "d", "x"), seed=seed)
            rows += emit_two_stage(ctx, pv_val, pv_test, rule, w, j, "smooth", stem("V3_wo_r", rule), "wo_r", {"weights": "learned"})
        done("wo_r", rows, t0)

    if "mondrian" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        cat_of, own = m.mondrian_categories(a_val[ia], int(km.n_clusters), args.mondrian_min)
        mon = {"cat_of": cat_of, "own": own, "fallback": args.mondrian_fallback}
        record["mondrian"] = {"own_clusters": [int(g) for g in own], "A_counts": np.bincount(a_val[ia], minlength=int(km.n_clusters)).tolist(),
                              "B_counts": np.bincount(a_val[ib], minlength=int(km.n_clusters)).tolist()}
        keep_mon = {}
        for rule in args.rule_list:
            kp = {}
            rows += emit_two_stage(ctx, pv_val, pv_test, rule, W[rule][0], W[rule][1], "smooth", stem("V3_mondrian", rule),
                                   "mondrian", {"weights": "learned"}, final="mondrian", mondrian=mon, keep_p=kp)
            keep_mon[rule] = kp
        done("mondrian", rows, t0)

    if "U" in groups:
        t0 = time.time()
        seed_all(seed, args)
        Xb = X_val[sel_idx][y_sel == 0]
        X_s, y_s, sinfo = m.make_surrogates(Xb, seed, max_benign=args.u_max_benign, tail_frac=args.u_tail_frac)
        km_U, disc_U, uinfo = select_label_free(F["model"], F["device"], km, disc, X_ae, X_s, y_s, args, seed, mdir)
        print(f"[exp11] AURA-U seed {seed}: surrogate {sinfo} -> K={uinfo['k_U']} latent={uinfo['latent_U']} raw={uinfo['raw_U']} "
              f"(labelled: K={km.n_clusters} {disc['method']} {disc['raw_method']})")
        if uinfo["same_as_labelled"]:
            vU, tU, aU = val_u, test_u, a_test
        else:
            sv = signals_assign(F["model"], F["device"], km_U, disc_U, X_val)
            vU = sv[1]
            tU, aU = {}, {}
            for t in tnames:
                st = signals_assign(F["model"], F["device"], km_U, disc_U, temporal["X"][t] if temporal else F["X_test"][t])
                tU[t], aU[t] = st[1], st[2]
        surr = signals_assign(F["model"], F["device"], km_U, disc_U, X_s)[1]
        inv_U = core.orientation_from_val(surr, y_s)
        smU = m.PSpace(vU, inv_U, ia, "smooth", seed)
        pvs = smU.pvals(surr, "surr")
        pvvU = smU.pvals(vU, "val")
        pvtU = {t: smU.pvals(tU[t], t) for t in tnames}
        ctxU = Ctx(setting, seed, y_val, sel_idx, ia, ib, tests_y, a_val, aU, args.alpha_list,
                   {**common, "discovery": disc_U["method"], "raw_discovery": disc_U["raw_method"],
                    "k_clusters": int(km_U.n_clusters), "selection": "surrogate",
                    "n_surr_benign": sinfo["n_benign"], "n_surr_anom": sinfo["n_perm"] + sinfo["n_tail"],
                    "same_selection_as_labelled": int(uinfo["same_as_labelled"])})
        rows = []
        record["U"] = {**uinfo, **sinfo, "inv_U": inv_U}
        for rule in args.rule_list:
            w, j = m.search_rule_weights(pvs, y_s, rule, seed=seed)
            record["U"][f"w_{rule}"] = w
            record["U"][f"J_surr_{rule}"] = j
            rows += emit_two_stage(ctxU, pvvU, pvtU, rule, w, j, "smooth", stem("V3_U", rule), "U", {"weights": "learned"})
        done("U", rows, t0)

    # ---- temporal only: smoothed label-free re-calibration and ACI
    if temporal is not None and "recal" in groups and temporal["later"]:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        rk = temporal["recal_key"]
        raw_rc = S[rk][1]
        for rule in args.rule_list:
            w = W[rule][0]
            # trimming rule of the release: keep recent flows the CURRENT model does not flag at 0.05
            T_rc = m.combine(sm.pvals(raw_rc, rk), rule, w)
            p_rc = m.final_p(T_rc, np.sort(m.combine(pv_val, rule, w)[ib]), "smooth", m.uniform_draws(seed, "final_" + rk, "pT", len(T_rc)))
            keep = np.where(p_rc > 0.05)[0]
            rng = np.random.default_rng(10_000 + seed)
            keep = rng.permutation(keep)
            h = len(keep) // 2
            ja, jb = np.sort(keep[:h]), np.sort(keep[h:])
            sm2 = m.PSpace(raw_rc, inv_u, ja, "smooth", seed)
            T_B2 = np.sort(m.combine(m.subset(sm2.pvals(raw_rc, "recalB_" + rk), jb), rule, w))
            for t in temporal["later"]:
                yt = tests_y[t]
                T = m.combine(sm2.pvals(test_u[t], t), rule, w)
                p = m.final_p(T, T_B2, "smooth", m.uniform_draws(seed, "final_" + t, "pT", len(T)))
                ev = c8.ScoreEval(yt, T)
                for a in args.alpha_list:
                    pred = (p <= a).astype(int)
                    r = _row(ctx, t, "recal", "V3_recal", {"variant": f"{stem('V3_recal', rule)}_{c8.alpha_tag(a)}", "rule": "C",
                                                           "alpha": float(a), "pvals": "smooth", "fusion": rule, "weights": "learned",
                                                           "final_cal": "recal", "n_ref_A": int(len(ja)), "n_ref_B": int(len(jb)),
                                                           "n_unique_pT": m.n_unique(p), "n_unique_T": m.n_unique(T),
                                                           "p_min_test": float(p.min()), "n_test": int(len(yt)),
                                                           "n_test_benign": int((yt == 0).sum()),
                                                           **{"w_" + k: w[k] for k in COMPONENTS}, "val_J": W[rule][1]})
                    r.update(ev.metrics(pred))
                    r.update(m.cluster_fpr_stats(pred, yt, a_test[t], a))
                    rows.append(r)
        done("recal", rows, t0)

    if temporal is not None and "aci" in groups:
        t0 = time.time()
        seed_all(seed, args)
        rows = []
        order = temporal["stream"]          # list of (test name, row index) in chronological order
        for rule in args.rule_list:
            kp = keep_pool[rule]
            p_stream = np.concatenate([kp[t][1][ix] for t, ix in order])
            y_stream = np.concatenate([tests_y[t][ix] for t, ix in order])
            for phi in args.phi_list:
                for gamma in args.gamma_list:
                    gtag = "" if len(args.gamma_list) == 1 else f"_g{gamma:g}"
                    base_name = f"V3_aci_phi{int(round(phi * 100)):02d}{gtag}" + RULE_SUFFIX[rule]
                    for a in args.alpha_list:
                        pred_s, st = m.aci_stream(p_stream, y_stream, a, gamma, phi, seed)
                        pos = 0
                        for t, ix in order:
                            pred_t = np.empty(len(ix), dtype=int)
                            pred_t[:] = pred_s[pos:pos + len(ix)]
                            pos += len(ix)
                            pred = np.empty(len(tests_y[t]), dtype=int)
                            pred[ix] = pred_t
                            yt = tests_y[t]
                            ev = c8.ScoreEval(yt, kp[t][0])
                            r = _row(ctx, t, "aci", base_name, {"variant": f"{base_name}_{c8.alpha_tag(a)}", "rule": "C",
                                                                 "alpha": float(a), "pvals": "smooth", "fusion": rule,
                                                                 "weights": "learned", "final_cal": "aci", "phi": phi, "gamma": gamma,
                                                                 "n_audited": st["n_audited"], "n_feedback": st["n_feedback"],
                                                                 "alpha_end": st["alpha_end"], "alpha_min_traj": st["alpha_min"],
                                                                 "alpha_max_traj": st["alpha_max"], "audit_fpr": st["audit_fpr"],
                                                                 "n_ref_A": int(len(ia)), "n_ref_B": int(len(ib)),
                                                                 "n_unique_pT": m.n_unique(kp[t][1]), "n_test": int(len(yt)),
                                                                 "n_test_benign": int((yt == 0).sum()),
                                                                 **{"w_" + k: W[rule][0][k] for k in COMPONENTS}})
                            r.update(ev.metrics(pred))
                            r.update(m.cluster_fpr_stats(pred, yt, a_test[t], a))
                            rows.append(r)
        done("aci", rows, t0)
    return record


# ----------------------------------------------------------------------------
# protocols
# ----------------------------------------------------------------------------
def run_standard(dname, dpath, args, out, failures):
    todo = [(s, g) for s in args.seed_list for g in args.std_groups if not out.is_done(dname, s, g)]
    if not todo:
        print(f"\n[exp11] {dname}: everything requested is done -- skipped.")
        return
    mdir = os.path.join(args.models_dir, "standard", dname.replace(" ", "_"))
    try:
        splits, _ = run_preprocessing(data_path=dpath, artifacts_dir=mdir, results_dir=args.results_dir,
                                      ae_contamination=args.ae_contamination, fit_scope=args.fit_scope)
        if args.max_rows:
            splits = subsample_splits(splits, args.max_rows)
    except Exception as ex:
        failures.append(c8.log_failure(args.results_dir, f"{dname} preprocessing", ex))
        return
    X_ae, X_val, X_test = splits["X_ae_train"], splits["X_val"], splits["X_test"]
    y_val, y_test = np.asarray(splits["y_val"]).astype(int), np.asarray(splits["y_test"]).astype(int)
    for seed in args.seed_list:
        groups = [g for g in args.std_groups if not out.is_done(dname, seed, g)]
        if not groups:
            continue
        try:
            F = fit_and_score(dname, seed, X_ae, X_val, y_val, {"test": (X_test, y_test)}, args, mdir)
            F["X_test"] = {"test": X_test}
            rec = run_groups(F, dname, seed, {"test": y_test}, groups, args, out, X_ae, X_val, mdir)
            c8.write_json(os.path.join(args.results_dir, "per_seed", f"{dname}_seed{seed}_exp11{args.tag}.json"), rec)
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"{dname} seed {seed}", ex))
        c8.free_memory()


def run_temporal(dpath, args, out, failures):
    import exp3_temporal_cicids2017 as tmod
    setting = TEMPORAL_NAME
    todo = [(s, g) for s in args.temporal_seed_list for g in args.tmp_groups if not out.is_done(setting, s, g)]
    if not todo:
        print(f"\n[exp11] {setting}: everything requested is done -- skipped.")
        return
    ns = SimpleNamespace(data_path=dpath, mode=args.mode, sample_frac=args.sample_frac,
                         train_days=args.train_days_list, cal_days=args.cal_days_list,
                         test_days=args.test_days_list, recal_days=args.recal_days_list)
    mdir = os.path.join(args.models_dir, "temporal")
    os.makedirs(mdir, exist_ok=True)
    try:
        frames, keys = load_days_with_order(ns)
        X_ae, enc = tmod.encode_split(frames, ns, mdir)
    except Exception as ex:
        failures.append(c8.log_failure(args.results_dir, f"{setting} loading", ex))
        return
    for d in enc:
        if d in keys and len(keys[d]) != len(enc[d][0]):
            raise SystemExit(f"[exp11] row count changed during cleaning on {d}: {len(keys[d])} -> {len(enc[d][0])}")
    X_cal, y_cal = tmod.stack(enc, ns.cal_days)
    tnames = [d for d in ns.test_days if d in enc]
    tests_X = {d: enc[d] for d in tnames}
    later = [d for d in tnames if tmod.DAYS.index(d) > max(tmod.DAYS.index(x) for x in ns.recal_days)] if ns.recal_days else []
    recal_key = "recal_window"
    extra_X = {recal_key: tmod.stack(enc, ns.recal_days)[0]} if later else {}
    stream = [(d, np.argsort(keys[d], kind="mergesort")) for d in tnames]
    for seed in args.temporal_seed_list:
        groups = [g for g in args.tmp_groups if not out.is_done(setting, seed, g)]
        if not groups:
            continue
        try:
            F = fit_and_score(setting, seed, X_ae, X_cal, y_cal, tests_X, args, mdir, extra_X=extra_X)
            temporal = {"later": later, "recal_key": recal_key, "stream": stream, "X": {d: tests_X[d][0] for d in tnames}}
            rec = run_groups(F, setting, seed, {d: np.asarray(tests_X[d][1]).astype(int) for d in tnames}, groups, args, out,
                             X_ae, X_cal, mdir, temporal=temporal)
            c8.write_json(os.path.join(args.results_dir, "per_seed", f"{setting}_seed{seed}_exp11{args.tag}.json"), rec)
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"{setting} seed {seed}", ex))
        c8.free_memory()


def summarise(path, label):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    d = pd.read_csv(path)
    d = d[(d.rule == "C") & ((d.alpha - 0.05).abs() < 1e-12)]
    if not len(d):
        return
    d["stem"] = d.variant.str.replace(r"_C05$", "", regex=True)
    print("\n" + "=" * 100 + f"\n{label}: alpha = 0.05, mean over seeds done so far\n" + "=" * 100)
    for metric in ("macro_f1", "benign_fpr", "n_unique_pT"):
        piv = d.pivot_table(index="stem", columns=["setting", "test"], values=metric, aggfunc="mean")
        print(f"\n{metric}\n" + piv.round(4).to_string())


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    args.std_groups = [g for g in args.groups if g in STANDARD_GROUPS]
    args.tmp_groups = [g for g in args.groups if g in TEMPORAL_GROUPS]
    paths = {"std": os.path.join(args.results_dir, f"model_variants_per_seed{args.tag}.csv"),
             "tmp": os.path.join(args.results_dir, f"temporal_variants_per_seed{args.tag}.csv"),
             "cfg": os.path.join(args.results_dir, f"run_config_exp11{args.tag}.json")}
    miss = [f"{n}: {p_}" for n, p_ in args.dataset_map.items() if not os.path.exists(p_)]
    if miss:
        raise SystemExit("[exp11] dataset path(s) not found:\n   " + "\n   ".join(miss) +
                         f"\n   --data_root {args.data_root} holds: {c8.list_dir(args.data_root)}")
    cfg = {k: v for k, v in vars(args).items() if k != "dataset_map"}
    cfg.update({"datasets": args.dataset_map, "device": c8.device_name(), "torch": c8.torch.__version__,
                "numpy": np.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    if os.path.exists(paths["cfg"]):
        try:
            with open(paths["cfg"], "r", encoding="utf-8") as f:
                old = json.load(f)
            diff = [k for k in ("epochs", "batch_size", "latent_dim", "fit_scope", "max_rows", "sample_frac", "k_clusters",
                                "alphas", "mondrian_min", "mondrian_fallback", "u_max_benign", "u_tail_frac", "aci_gammas")
                    if old.get(k) != cfg.get(k)]
            if diff:
                raise SystemExit(f"[exp11] {args.results_dir} holds exp11 results made with other settings: "
                                 + ", ".join(f"{k}: {old.get(k)} -> {cfg.get(k)}" for k in diff)
                                 + "\n        Use another --tag or --results_dir.")
        except (ValueError, OSError):
            pass
    c8.write_json(paths["cfg"], cfg)
    print(f"[exp11] device={c8.device_name()} datasets={list(args.dataset_map)} seeds={args.seed_list} "
          f"temporal seeds={args.temporal_seed_list} groups={args.groups} alphas={args.alpha_list} -> {args.results_dir}")
    if args.reduced:
        print("[exp11] *** QUICK / SUBSAMPLED RUN: numbers only check the installation ***")
    failures, t_start = [], time.time()
    out_std = c8.ResumableCSV(paths["std"], COLUMNS) if any(n != TEMPORAL_NAME for n in args.dataset_map) and args.std_groups else None
    out_tmp = c8.ResumableCSV(paths["tmp"], COLUMNS) if TEMPORAL_NAME in args.dataset_map and args.tmp_groups else None
    for dname, dpath in args.dataset_map.items():
        if dname == TEMPORAL_NAME:
            if out_tmp is not None:
                run_temporal(dpath, args, out_tmp, failures)
        elif out_std is not None:
            run_standard(dname, dpath, args, out_std, failures)
        print(f"[exp11] elapsed {c8.fmt_secs(time.time() - t_start)}")
    summarise(paths["std"], "STANDARD PROTOCOL")
    summarise(paths["tmp"], "TEMPORAL PROTOCOL")
    print(f"\n[exp11] total {c8.fmt_secs(time.time() - t_start)}")
    if failures:
        print(f"[exp11] {len(failures)} group(s) FAILED (see exp8_failures.log); run the same command again to retry:")
        for f_ in failures:
            print("   " + f_)
        sys.exit(1)
    print("[exp11] all requested groups finished.")


if __name__ == "__main__":
    main()
