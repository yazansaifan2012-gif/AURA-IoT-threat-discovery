"""
AURA — Comparative Evaluation Runner (5-seed protocol)
===========================================================
Compares AURA's fused risk score against three OFFICIAL baseline
implementations (DIF, ECOD, DAGMM) on real datasets.

============================================================================
PROTOCOL FIX (this version)
============================================================================
The previous version of this script ran a SINGLE random seed while
redesigned_ablation_study.py ran 5 seeds and reported the mean -- causing
numbers attributed to "AURA" in different parts of the same manuscript to
disagree (e.g. AURA on TON-IoT: 0.7775 from this script's old single-run
vs. 0.8041 from the 5-seed ablation mean, a genuine inconsistency, not a
rounding difference).

This version uses EXACTLY the same seed set and seed-threading pattern as
redesigned_ablation_study.py's fit_aura_layers(): SEEDS = (0, 1, 2, 3, 4),
passed to train_autoencoder(), fit_minibatch_kmeans(), select_k(), and
fit_threat_discovery_baseline() via their existing seed= parameters --
no new randomness mechanism, no algorithm change, only wrapping the
existing single-seed logic in a seed loop plus aggregation. AURA's fusion
algorithm, DIF/ECOD/DAGMM's own implementations, and the preprocessing
pipeline are byte-identical to before.

NO SYNTHETIC DATA: requires a real --data_path (comma-separated for
multiple datasets, matching redesigned_ablation_study.py's convention) or
auto-discovers real files in data/.

NO ARCHITECTURE SHARING: each baseline is fit and scored on the SAME RAW,
PREPROCESSED tabular feature matrix AURA's own encoder receives -- not on
AURA's latent embeddings.

Outputs (all now seed-aware):
  results/comparison_per_seed.csv       (dataset, method, seed, every metric)
  results/comparison_summary.csv        (dataset, method, <metric>_mean, <metric>_std)
  results/fusion_weights_per_seed.csv   (dataset, seed, weight_reconstruction,
                                          weight_cluster, weight_discovery, lambda)
  results/fusion_weights_summary.csv    (dataset, weight_*_mean, weight_*_std)
  results/selection_frequency.csv       (dataset, how many of 5 seeds gave each
                                          component a non-zero fusion weight)
  results/comparison_metrics.csv/.json  (BACKWARD-COMPATIBLE: same filename as
                                          before, now populated from the 5-seed
                                          MEANS rather than a single run, so
                                          cross_dataset_summary.py,
                                          generate_journal_package.py, evaluate.py,
                                          and run_four_experiments.py all keep
                                          working without modification and now
                                          receive the correct, seed-averaged numbers)
  results/fig_comp_*.png                (bar charts now include seed-to-seed
                                          error bars; ROC/PR curves use one
                                          representative seed, clearly labeled)
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc

from src.data_preprocessing import run_preprocessing, discover_datasets
from src.autoencoder import train_autoencoder
from src.reconstruction_error import (compute_reconstruction_error, normalize_scores,
                                       calibrate_score_orientation, apply_orientation)
from src.latent_extraction import extract_latent
from src.clustering import fit_minibatch_kmeans, cluster_purity, select_k
from src.cluster_distance import compute_cluster_distance
from src.threat_discovery import fit_threat_discovery_baseline, compute_threat_discovery
from src.risk_fusion import (fit_and_apply_fusion, adaptive_risk_fusion, confidence_gated_fusion,
                              sigmoid_fusion, rank_preserving_fusion)
from src.threat_decision import fit_thresholds_supervised, decide
from src.evaluation import evaluate, reconstruction_distribution_overlap
from src.baselines import fpr_at_95_tpr, detection_error
from src.official_baselines import DIFBaseline, ECODBaseline, DAGMMBaseline

plt.rcParams.update({
    "font.size": 11, "font.family": "serif", "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

SEEDS = (0, 1, 2, 3, 4)  # IDENTICAL to redesigned_ablation_study.py's SEEDS
METHOD_ORDER = ["AURA", "DIF", "ECOD", "DAGMM"]
METHOD_COLORS = {"AURA": "#C44E52", "DIF": "#4C72B0", "ECOD": "#55A868", "DAGMM": "#8172B2"}
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score", "macro_f1", "weighted_f1",
                   "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr", "detection_error",
                   "ks_statistic", "bhattacharyya_coefficient", "cluster_purity", "silhouette_score"]


def parse_args():
    p = argparse.ArgumentParser(description="AURA comparative evaluation, 5-seed protocol "
                                              "(matches redesigned_ablation_study.py)")
    p.add_argument("--data_path", type=str, default=None,
                    help="Comma-separated real dataset paths, one per dataset (matching "
                         "redesigned_ablation_study.py's convention). If omitted, auto-"
                         "discovers all real datasets present in data/. No synthetic fallback.")
    p.add_argument("--dataset_name", type=str, default=None,
                    help="Comma-separated labels matching --data_path order.")
    p.add_argument("--n_seeds", type=int, default=5,
                    help="Must stay 5 to match redesigned_ablation_study.py unless that "
                         "script is ALSO re-run with the same --n_seeds.")
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--fusion_mode", type=str, default="rank_preserving",
                    choices=["gated", "linear", "logistic", "rank_preserving"])
    p.add_argument("--dif_n_ensemble", type=int, default=50)
    p.add_argument("--dif_n_estimators", type=int, default=6)
    p.add_argument("--ecod_contamination", type=float, default=0.1)
    p.add_argument("--dagmm_epochs", type=int, default=200)
    p.add_argument("--dagmm_batch_size", type=int, default=1024)
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--results_dir", type=str, default="results")
    args = p.parse_args()

    if args.data_path:
        paths = [x.strip() for x in args.data_path.split(",") if x.strip()]
        for pth in paths:
            if not os.path.exists(pth):
                raise SystemExit(f"--data_path entry does not exist: {pth!r}. "
                                  f"No synthetic fallback exists.")
        if args.dataset_name:
            names = [x.strip() for x in args.dataset_name.split(",") if x.strip()]
            if len(names) != len(paths):
                raise SystemExit("--dataset_name must have the same number of entries as --data_path.")
        else:
            names = [os.path.splitext(os.path.basename(p.rstrip("/\\")))[0] for p in paths]
        args.datasets = dict(zip(names, paths))
    else:
        discovered = discover_datasets("data")
        if not discovered:
            raise SystemExit("No --data_path given and no real dataset auto-discovered in "
                              "data/. This project generates no synthetic data.")
        args.datasets = discovered

    return args


# ==========================================================================
# AURA Layers 2-4, per seed -- IDENTICAL pattern to
# redesigned_ablation_study.py::fit_aura_layers() (same functions, same
# seed= parameters, same call order)
# ==========================================================================
def build_aura_representation(splits, args, seed, models_dir):
    seed_models_dir = os.path.join(models_dir, f"seed_{seed}")
    os.makedirs(seed_models_dir, exist_ok=True)
    input_dim = splits["X_ae_train"].shape[1]

    model, history, device = train_autoencoder(
        splits["X_ae_train"], input_dim=input_dim, latent_dim=args.latent_dim,
        epochs=args.epochs, batch_size=args.batch_size, artifacts_dir=seed_models_dir, seed=seed)

    Z_train = extract_latent(model, splits["X_ae_train"], device)
    Z_val_probe = extract_latent(model, splits["X_val"], device)

    km = fit_minibatch_kmeans(Z_train, k=args.k_clusters, artifacts_dir=seed_models_dir, seed=seed)
    guided_k, _ = select_k(Z_val_probe, y_ref=splits["y_val"], seed=seed)
    if args.k_clusters is None and guided_k != km.n_clusters:
        km = fit_minibatch_kmeans(Z_train, k=guided_k, artifacts_dir=seed_models_dir, seed=seed)

    n_components = args.discovery_components if args.discovery_components is not None else km.n_clusters
    discovery_baseline = fit_threat_discovery_baseline(
        Z_train, Z_val_probe, splits["y_val"],
        n_components=n_components, reg_covar=args.discovery_reg_covar, seed=seed)

    return model, device, km, discovery_baseline, Z_train


def compute_aura_scores(model, device, km, discovery_baseline, splits, args):
    def build(X, val_ref=None):
        recon_err = compute_reconstruction_error(model, X, device)
        Z = extract_latent(model, X, device)
        clus_dist, assigned = compute_cluster_distance(km, Z)
        disc_out = compute_threat_discovery(Z, discovery_baseline)
        disc_raw = disc_out["threat_discovery_score"]

        ref_r = val_ref["r"] if val_ref else recon_err
        ref_c = val_ref["c"] if val_ref else clus_dist
        ref_d = val_ref["d"] if val_ref else disc_raw
        r = normalize_scores(recon_err, ref_r)
        c = normalize_scores(clus_dist, ref_c)
        d = normalize_scores(disc_raw, ref_d)
        return {"r": r, "c": c, "e": d, "Z": Z, "assigned": assigned,
                "raw": {"r": recon_err, "c": clus_dist, "d": disc_raw}}

    val_sig = build(splits["X_val"])
    val_ref = {"r": val_sig["raw"]["r"], "c": val_sig["raw"]["c"], "d": val_sig["raw"]["d"]}
    test_sig = build(splits["X_test"], val_ref=val_ref)

    orientation = {}
    for key in ("r", "c", "e"):
        res = calibrate_score_orientation(val_sig[key], splits["y_val"], component_name=key)
        orientation[key] = res["invert"]
        val_sig[key] = apply_orientation(val_sig[key], res["invert"])
        test_sig[key] = apply_orientation(test_sig[key], res["invert"])

    fused_val, fused_test, fusion_info = fit_and_apply_fusion(
        val_sig["r"], val_sig["c"], val_sig["e"], splits["y_val"],
        test_sig["r"], test_sig["c"], test_sig["e"], mode=args.fusion_mode)

    return {
        "val_scores": fused_val, "test_scores": fused_test,
        "Z_val": val_sig["Z"], "Z_test": test_sig["Z"],
        "assigned_val": val_sig["assigned"], "assigned_test": test_sig["assigned"],
        "fusion_info": fusion_info,
    }


def compute_method_row(name, val_scores_raw, test_scores_raw, y_val, y_test, results_dir, seed,
                        cluster_assign_fn=None, Z_test_for_cluster=None,
                        prenormalized=False):
    # FIX: AURA's fused score is already percentile-calibrated and
    # orientation-corrected inside compute_aura_scores(); re-normalizing it
    # here (double normalization) shifted threshold-dependent metrics.
    # Baselines (raw scores) still go through normalize + orientation.
    if prenormalized:
        val_final, test_final = val_scores_raw, test_scores_raw
    else:
        val_norm = normalize_scores(val_scores_raw)
        test_norm = normalize_scores(test_scores_raw, val_scores_raw)
        orient = calibrate_score_orientation(val_norm, y_val, component_name=name)
        val_final = apply_orientation(val_norm, orient["invert"])
        test_final = apply_orientation(test_norm, orient["invert"])

    thresholds = fit_thresholds_supervised(val_final, y_val)
    y_pred, _ = decide(test_final, thresholds)
    metrics, cm = evaluate(y_test, y_pred, test_final, results_dir=results_dir,
                            tag=f"comparison_{name.replace(' ', '_')}_seed{seed}")

    fpr95 = fpr_at_95_tpr(y_test, test_final)
    det_err = detection_error(y_test, test_final)
    overlap = reconstruction_distribution_overlap(test_final, y_test)

    if cluster_assign_fn is not None and Z_test_for_cluster is not None:
        from sklearn.metrics import silhouette_score
        cluster_labels = cluster_assign_fn(Z_test_for_cluster)
        purity = cluster_purity(cluster_labels, y_test)["weighted_purity"]
        try:
            n_unique = len(set(cluster_labels))
            if 2 <= n_unique < len(Z_test_for_cluster):
                sample_n = min(5000, len(Z_test_for_cluster))
                idx = np.random.default_rng(seed).choice(len(Z_test_for_cluster), sample_n, replace=False)
                sil = float(silhouette_score(Z_test_for_cluster[idx], cluster_labels[idx]))
            else:
                sil = float("nan")
        except Exception:
            sil = float("nan")
    else:
        purity, sil = float("nan"), float("nan")

    row = {
        "method": name, "seed": seed,
        "accuracy": metrics["accuracy"], "precision": metrics["precision"], "recall": metrics["recall"],
        "f1_score": metrics["f1_score"], "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"],
        "fpr_at_95_tpr": fpr95, "detection_error": det_err,
        "ks_statistic": overlap["ks_statistic"], "bhattacharyya_coefficient": overlap["bhattacharyya_coefficient"],
        "cluster_purity": purity, "silhouette_score": sil,
    }

    curve_fpr, curve_tpr, _ = roc_curve(y_test, test_final)
    curve_prec, curve_rec, _ = precision_recall_curve(y_test, test_final)
    curves = {"roc": (curve_fpr, curve_tpr, auc(curve_fpr, curve_tpr)),
              "pr": (curve_rec, curve_prec, metrics["pr_auc"])}

    return row, curves


# ==========================================================================
# One dataset, all 5 seeds, all 4 methods
# ==========================================================================
def run_one_dataset(dataset_name, data_path, args):
    print(f"\n{'=' * 74}\n[Comparison] Dataset: {dataset_name} ({data_path})\n{'=' * 74}")
    models_dir = os.path.join(args.models_dir, dataset_name.replace(" ", "_"))
    splits, _ = run_preprocessing(
        data_path=data_path, artifacts_dir=models_dir, results_dir=args.results_dir,
        ae_contamination=args.ae_contamination)

    method_rows, fusion_weight_rows = [], []
    curves_last_seed = {}

    for seed in range(args.n_seeds):
        print(f"\n[Comparison] {dataset_name} -- seed {seed}")
        model, device, km, discovery_baseline, Z_train = build_aura_representation(
            splits, args, seed, models_dir)
        aura = compute_aura_scores(model, device, km, discovery_baseline, splits, args)
        Z_test = aura["Z_test"]

        row, curves = compute_method_row(
            "AURA", aura["val_scores"], aura["test_scores"], splits["y_val"], splits["y_test"],
            args.results_dir, seed, cluster_assign_fn=lambda Z: km.predict(Z), Z_test_for_cluster=Z_test,
            prenormalized=True)
        row["dataset"] = dataset_name
        method_rows.append(row)
        curves_last_seed["AURA"] = curves

        w = aura["fusion_info"]["weights"]
        fusion_weight_rows.append({
            "dataset": dataset_name, "seed": seed,
            "weight_reconstruction": w["w_reconstruction"],
            "weight_cluster": w["w_cluster_distance"],
            "weight_discovery": w["w_evolution"],
            "lambda": aura["fusion_info"].get("lambda"),
        })

        print(f"[Comparison] Fitting DIF (seed {seed})...")
        dif = DIFBaseline(n_ensemble=args.dif_n_ensemble, n_estimators=args.dif_n_estimators, seed=seed)
        dif.fit(splits["X_ae_train"])
        row, curves = compute_method_row(
            "DIF", dif.score(splits["X_val"]), dif.score(splits["X_test"]),
            splits["y_val"], splits["y_test"], args.results_dir, seed)
        row["dataset"] = dataset_name
        method_rows.append(row)
        curves_last_seed["DIF"] = curves

        print(f"[Comparison] Fitting ECOD (seed {seed})...")
        ecod = ECODBaseline(contamination=args.ecod_contamination)  # deterministic, no seed needed
        ecod.fit(splits["X_ae_train"])
        row, curves = compute_method_row(
            "ECOD", ecod.score(splits["X_val"]), ecod.score(splits["X_test"]),
            splits["y_val"], splits["y_test"], args.results_dir, seed)
        row["dataset"] = dataset_name
        method_rows.append(row)
        curves_last_seed["ECOD"] = curves

        print(f"[Comparison] Fitting DAGMM (seed {seed})...")
        dagmm = DAGMMBaseline(epochs=args.dagmm_epochs, batch_size=args.dagmm_batch_size, seed=seed)
        dagmm.fit(splits["X_ae_train"])
        row, curves = compute_method_row(
            "DAGMM", dagmm.score(splits["X_val"]), dagmm.score(splits["X_test"]),
            splits["y_val"], splits["y_test"], args.results_dir, seed)
        row["dataset"] = dataset_name
        method_rows.append(row)
        curves_last_seed["DAGMM"] = curves

    return method_rows, fusion_weight_rows, curves_last_seed


# ==========================================================================
# Aggregation + export
# ==========================================================================
def aggregate_methods(per_seed_df):
    agg = per_seed_df.groupby(["dataset", "method"])[METRIC_COLUMNS].agg(["mean", "std"]).reset_index()
    agg.columns = ["dataset", "method"] + [f"{m}_{s}" for m in METRIC_COLUMNS for s in ("mean", "std")]
    return agg


def aggregate_fusion_weights(fw_df):
    cols = ["weight_reconstruction", "weight_cluster", "weight_discovery", "lambda"]
    agg = fw_df.groupby("dataset")[cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["dataset"] + [f"{c}_{s}" for c in cols for s in ("mean", "std")]
    return agg


def compute_selection_frequency(fw_df, n_seeds):
    rows = []
    for dataset in fw_df["dataset"].unique():
        d = fw_df[fw_df["dataset"] == dataset]
        rows.append({
            "dataset": dataset,
            "reconstruction_selected": f"{(d['weight_reconstruction'] > 0).sum()}/{n_seeds}",
            "cluster_selected": f"{(d['weight_cluster'] > 0).sum()}/{n_seeds}",
            "discovery_selected": f"{(d['weight_discovery'] > 0).sum()}/{n_seeds}",
        })
    return pd.DataFrame(rows)


def generate_figures(summary_df, curves_by_method, results_dir):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name in METHOD_ORDER:
        if name not in curves_by_method:
            continue
        fpr, tpr, auc_val = curves_by_method[name]["roc"]
        ax.plot(fpr, tpr, linewidth=2, color=METHOD_COLORS.get(name), label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Comparison — AURA vs. Official Baselines (seed=0, representative)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(os.path.join(results_dir, "fig_comp_roc_curves.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name in METHOD_ORDER:
        if name not in curves_by_method:
            continue
        rec, prec, auc_val = curves_by_method[name]["pr"]
        ax.plot(rec, prec, linewidth=2, color=METHOD_COLORS.get(name), label=f"{name} (AUC={auc_val:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Comparison — AURA vs. Official Baselines (seed=0, representative)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(os.path.join(results_dir, "fig_comp_pr_curves.png")); plt.close(fig)

    def bar_chart(col, title, ylabel, filename):
        df = summary_df.set_index("method").reindex(METHOD_ORDER).dropna(subset=[f"{col}_mean"])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = [METHOD_COLORS.get(m, "#888888") for m in df.index]
        ax.bar(df.index, df[f"{col}_mean"], yerr=df[f"{col}_std"], capsize=4, color=colors)
        ax.set_ylabel(ylabel); ax.set_title(f"{title} (mean ± std over {len(SEEDS)} seeds)")
        ax.set_xticks(range(len(df.index)))
        ax.set_xticklabels(df.index, rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(results_dir, filename)); plt.close(fig)

    bar_chart("macro_f1", "Macro-F1 Comparison", "Macro-F1", "fig_comp_macro_f1_bars.png")
    bar_chart("roc_auc", "ROC-AUC Comparison", "ROC-AUC", "fig_comp_roc_auc_bars.png")
    bar_chart("pr_auc", "PR-AUC Comparison", "PR-AUC", "fig_comp_pr_auc_bars.png")


# ==========================================================================
# Main
# ==========================================================================
def main():
    args = parse_args()
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    if args.n_seeds != 5:
        print(f"[Comparison] WARNING: --n_seeds={args.n_seeds} does not match "
              f"redesigned_ablation_study.py's default of 5. Numbers from this run will "
              f"NOT be directly comparable to the ablation tables unless that script is "
              f"also re-run with the same --n_seeds.")

    all_method_rows, all_fusion_rows = [], []
    curves_by_dataset = {}
    for dataset_name, data_path in args.datasets.items():
        method_rows, fusion_rows, curves = run_one_dataset(dataset_name, data_path, args)
        all_method_rows.extend(method_rows)
        all_fusion_rows.extend(fusion_rows)
        curves_by_dataset[dataset_name] = curves

    per_seed_df = pd.DataFrame(all_method_rows)
    fw_per_seed_df = pd.DataFrame(all_fusion_rows)

    per_seed_csv = os.path.join(args.results_dir, "comparison_per_seed.csv")
    per_seed_df.to_csv(per_seed_csv, index=False)

    summary_df = aggregate_methods(per_seed_df)
    summary_csv = os.path.join(args.results_dir, "comparison_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    fw_per_seed_csv = os.path.join(args.results_dir, "fusion_weights_per_seed.csv")
    fw_per_seed_df.to_csv(fw_per_seed_csv, index=False)

    fw_summary_df = aggregate_fusion_weights(fw_per_seed_df)
    fw_summary_csv = os.path.join(args.results_dir, "fusion_weights_summary.csv")
    fw_summary_df.to_csv(fw_summary_csv, index=False)

    selection_freq_df = compute_selection_frequency(fw_per_seed_df, args.n_seeds)
    selection_freq_csv = os.path.join(args.results_dir, "selection_frequency.csv")
    selection_freq_df.to_csv(selection_freq_csv, index=False)

    # ---- Backward-compatible comparison_metrics.csv/.json, now from the 5-seed
    # MEANS rather than a single run -- so cross_dataset_summary.py,
    # generate_journal_package.py, evaluate.py, and run_four_experiments.py all
    # continue to work unmodified and now receive correct, seed-averaged numbers.
    compat_cols = ["dataset", "method"] + [f"{m}_mean" for m in METRIC_COLUMNS]
    compat_df = summary_df[compat_cols].copy()
    compat_df.columns = ["dataset", "method"] + METRIC_COLUMNS
    compat_csv = os.path.join(args.results_dir, "comparison_metrics.csv")
    compat_json = os.path.join(args.results_dir, "comparison_metrics.json")
    compat_df.to_csv(compat_csv, index=False)
    with open(compat_json, "w") as f:
        json.dump(compat_df.to_dict(orient="records"), f, indent=2, default=float)

    for dataset_name in args.datasets.keys():
        ds_summary = summary_df[summary_df["dataset"] == dataset_name]
        generate_figures(ds_summary, curves_by_dataset[dataset_name], args.results_dir)

    print("\n" + "=" * 74 + "\nFINAL SUMMARY (5-seed mean ± std)\n" + "=" * 74)
    print(summary_df[["dataset", "method", "macro_f1_mean", "macro_f1_std",
                       "roc_auc_mean", "roc_auc_std"]].to_string(index=False))

    print("\n" + "=" * 74 + "\nFUSION WEIGHTS (5-seed mean ± std)\n" + "=" * 74)
    print(fw_summary_df.to_string(index=False))

    print("\n" + "=" * 74 + "\nCOMPONENT SELECTION FREQUENCY (out of 5 seeds)\n" + "=" * 74)
    print(selection_freq_df.to_string(index=False))

    print(f"\n[Comparison] Outputs written to: {os.path.abspath(args.results_dir)}")
    for p in (per_seed_csv, summary_csv, fw_per_seed_csv, fw_summary_csv, selection_freq_csv,
              compat_csv, compat_json):
        print(f"  {p}")


if __name__ == "__main__":
    main()
