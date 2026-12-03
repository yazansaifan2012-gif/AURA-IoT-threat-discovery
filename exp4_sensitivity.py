r"""
exp4_sensitivity.py
===================
Hyper-parameter sensitivity of AURA, one factor at a time, everything else
at the paper's defaults. Re-uses run_comparison_FINAL.py's own functions
(build_aura_representation / compute_aura_scores / compute_method_row) so
the pipeline is byte-identical to the main comparison.

Factors (defaults marked *):
  latent_dim        8, 16*, 32
  k_clusters        adaptive*, 2, 4, 8
  percentile clip   (0.5, 99.5), (1, 99)*, (5, 95)      [normalize_scores]
  lambda (fixed)    0.0, 0.3, 0.5, 0.7, 1.0              [rank-preserving mixing;
                    1.0 = pure adaptive linear (B3), 0.0 = pure confidence-gated]

Outputs (in --results_dir): sensitivity_per_seed.csv, sensitivity_summary.csv

Usage:
    py exp4_sensitivity.py --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023,data\CICI20 ^
        --dataset_name TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017 --n_seeds 3 --results_dir results_v2
"""
import os
import sys
import copy
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import src.reconstruction_error as rec_mod
import src.risk_fusion as fusion_mod
import run_comparison_FINAL as rc
from src.data_preprocessing import run_preprocessing, discover_datasets


def parse_args():
    p = argparse.ArgumentParser(description="AURA hyper-parameter sensitivity")
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--n_seeds", type=int, default=3)
    p.add_argument("--factors", type=str, default="latent_dim,k_clusters,percentile,lambda")
    p.add_argument("--base_fusion_mode", type=str, default="linear",
                   help="Fusion used for latent/k/percentile sweeps (linear = B3 default).")
    # defaults identical to run_comparison_FINAL.py
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--models_dir", type=str, default="models_sens")
    p.add_argument("--results_dir", type=str, default="results_v2")
    a = p.parse_args()
    if a.data_path:
        paths = [x.strip() for x in a.data_path.split(",") if x.strip()]
        for pth in paths:
            if not os.path.exists(pth):
                raise SystemExit(f"--data_path entry does not exist: {pth!r}")
        names = [x.strip() for x in a.dataset_name.split(",")] if a.dataset_name else \
            [os.path.splitext(os.path.basename(p_.rstrip("/\\")))[0] for p_ in paths]
        a.datasets = dict(zip(names, paths))
    else:
        a.datasets = discover_datasets("data")
        if not a.datasets:
            raise SystemExit("No datasets found.")
    a.factor_list = [f.strip() for f in a.factors.split(",") if f.strip()]
    return a


GRID = {
    "latent_dim": [8, 16, 32],
    "k_clusters": ["adaptive", 2, 4, 8],
    "percentile": [(0.5, 99.5), (1, 99), (5, 95)],
    "lambda": [0.0, 0.3, 0.5, 0.7, 1.0],
}

_orig_normalize = rec_mod.normalize_scores
_orig_select_lambda = fusion_mod.select_lambda_rank_preserving


def set_percentiles(lo, hi):
    def normalize_scores(scores, ref_scores=None):
        ref = ref_scores if ref_scores is not None else scores
        a, b = np.percentile(ref, lo), np.percentile(ref, hi)
        if b - a < 1e-12:
            b = a + 1e-12
        return np.clip((scores - a) / (b - a), 0.0, 1.0)
    rec_mod.normalize_scores = normalize_scores
    rc.normalize_scores = normalize_scores


def restore_percentiles():
    rec_mod.normalize_scores = _orig_normalize
    rc.normalize_scores = _orig_normalize


def set_fixed_lambda(lam):
    def select_lambda_rank_preserving(r_val, c_val, e_val, y_val, base_weights, lambdas=None):
        return float(lam), float("nan"), [{"lambda": float(lam), "fixed": True}]
    fusion_mod.select_lambda_rank_preserving = select_lambda_rank_preserving


def restore_lambda():
    fusion_mod.select_lambda_rank_preserving = _orig_select_lambda


def run_config(splits, args, seed, models_dir, factor, value):
    a = copy.deepcopy(args)
    a.fusion_mode = args.base_fusion_mode
    tag = f"{factor}={value}"
    if factor == "latent_dim":
        a.latent_dim = int(value)
    elif factor == "k_clusters":
        a.k_clusters = None if value == "adaptive" else int(value)
    elif factor == "percentile":
        set_percentiles(*value); tag = f"percentile={value[0]}-{value[1]}"
    elif factor == "lambda":
        a.fusion_mode = "rank_preserving"; set_fixed_lambda(value)
    try:
        model, device, km, discovery, _ = rc.build_aura_representation(
            splits, a, seed, os.path.join(models_dir, factor, str(value).replace(" ", "")))
        aura = rc.compute_aura_scores(model, device, km, discovery, splits, a)
        row, _ = rc.compute_method_row("AURA", aura["val_scores"], aura["test_scores"],
                                       splits["y_val"], splits["y_test"], args.results_dir, seed,
                                       prenormalized=True)
    finally:
        restore_percentiles(); restore_lambda()
    w = aura["fusion_info"]["weights"]
    return {"factor": factor, "value": str(value), "tag": tag, "seed": seed, "k_selected": int(km.n_clusters),
            "lambda": aura["fusion_info"].get("lambda"),
            "w_reconstruction": w.get("w_reconstruction"), "w_cluster": w.get("w_cluster_distance"),
            "w_discovery": w.get("w_evolution"),
            **{k: row[k] for k in ("macro_f1", "roc_auc", "pr_auc", "recall", "precision", "detection_error", "fpr_at_95_tpr")}}


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    rows = []
    for dname, dpath in args.datasets.items():
        print(f"\n{'=' * 74}\n[Sensitivity] {dname}\n{'=' * 74}")
        mdir = os.path.join(args.models_dir, dname.replace(" ", "_"))
        splits, _ = run_preprocessing(data_path=dpath, artifacts_dir=mdir, results_dir=args.results_dir,
                                      ae_contamination=args.ae_contamination)
        for factor in args.factor_list:
            for value in GRID[factor]:
                for seed in range(args.n_seeds):
                    r = run_config(splits, args, seed, mdir, factor, value)
                    r["dataset"] = dname
                    rows.append(r)
                    print(f"[Sensitivity] {dname} {r['tag']:22s} seed {seed}: MacroF1={r['macro_f1']:.4f} "
                          f"ROC={r['roc_auc']:.4f} k={r['k_selected']}")
                    pd.DataFrame(rows).to_csv(os.path.join(args.results_dir, "sensitivity_per_seed.csv"), index=False)
    df = pd.DataFrame(rows)
    met = ["macro_f1", "roc_auc", "pr_auc", "detection_error"]
    summ = df.groupby(["dataset", "factor", "tag"])[met].agg(["mean", "std"]).reset_index()
    summ.columns = ["dataset", "factor", "tag"] + [f"{m}_{s}" for m in met for s in ("mean", "std")]
    summ.to_csv(os.path.join(args.results_dir, "sensitivity_summary.csv"), index=False)
    print("\n" + "=" * 74 + "\nSENSITIVITY -- mean Macro-F1\n" + "=" * 74)
    print(df.pivot_table(index=["factor", "tag"], columns="dataset", values="macro_f1", aggfunc="mean").round(4).to_string())


if __name__ == "__main__":
    main()
