r"""
exp2_family_holdout.py
======================
Generalisation of zero_day_holdout_analysis.py (which hard-codes the Mirai
family of CICIoT2023) to ANY dataset and ANY attack family/families.

Protocol (identical to the Mirai experiment in the paper):
  1. Rows whose raw family column matches --holdout are removed from the pool
     BEFORE clean_dataframe()/encode_and_scale() run.
  2. Train/val/test are built from the remaining rows with the project's own
     stratified_train_val_test_split(); every AURA layer, the fusion weights
     and the thresholds are fitted on these only.
  3. The held-out rows are encoded with the already-fitted transform
     (fit=False) and scored with the frozen model; zero-day Recall = share of
     held-out rows predicted attack; tier distribution is reported too.

Family column per dataset (raw CSV header, case-insensitive):
  CICIoT2023  --family_column label        e.g. --holdout Mirai  / DDoS / Recon / Spoofing
  Edge-IIoT   --family_column Attack_type  e.g. --holdout DDoS   / Ransomware / XSS
  TON-IoT     --family_column type         e.g. --holdout ransomware / scanning / backdoor
  CICIDS2017  --family_column Label        e.g. --holdout PortScan / Bot / "Web Attack"

--holdout takes a comma-separated list of CASE-INSENSITIVE PREFIXES: "Mirai"
matches Mirai-greeth_flood, Mirai-udpplain, Mirai-greip_flood. Use
--list_families first to print the exact family names and counts.

The family column is always removed from the feature matrix (unless it IS the
binary label column), so family names can never leak into the features.

Usage:
    py exp2_family_holdout.py --data_path data\CICIOT2023 --dataset_name CICIoT2023 ^
        --family_column label --holdout DDoS --n_seeds 10 --fusion_mode linear --results_dir results_v2
"""
import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.data_preprocessing import (load_raw_data, clean_dataframe, encode_and_scale,
                                    stratified_train_val_test_split, resolve_label_column)
from src.autoencoder import train_autoencoder
from src.reconstruction_error import (compute_reconstruction_error, normalize_scores,
                                      calibrate_score_orientation, apply_orientation)
from src.latent_extraction import extract_latent
from src.clustering import fit_minibatch_kmeans, select_k
from src.cluster_distance import compute_cluster_distance
from src.threat_discovery import fit_threat_discovery_baseline, compute_threat_discovery
from src.risk_fusion import fit_and_apply_fusion, rank_preserving_fusion, adaptive_risk_fusion
from src.threat_decision import fit_thresholds_supervised, decide
from src.evaluation import evaluate


def parse_args():
    p = argparse.ArgumentParser(description="AURA attack-family holdout (generalised zero-day test)")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--family_column", type=str, required=True,
                   help="Raw column holding the attack family / class name (case-insensitive).")
    p.add_argument("--holdout", type=str, default=None,
                   help="Comma-separated case-insensitive PREFIXES of family names to hold out.")
    p.add_argument("--holdout_name", type=str, default=None, help="Short tag for output files.")
    p.add_argument("--list_families", action="store_true",
                   help="Print family value counts and exit (no training).")
    p.add_argument("--fusion_mode", type=str, default="linear",
                   choices=["linear", "rank_preserving", "gated", "logistic"],
                   help="linear = Adaptive Linear Fusion (B3, the promoted default); "
                        "rank_preserving = the original Full AURA (B4).")
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--models_dir", type=str, default="models_holdout")
    p.add_argument("--results_dir", type=str, default="results_v2")
    args = p.parse_args()
    if not os.path.exists(args.data_path):
        raise SystemExit(f"--data_path does not exist: {args.data_path!r}")
    if not args.dataset_name:
        args.dataset_name = os.path.splitext(os.path.basename(args.data_path.rstrip("/\\")))[0]
    if not args.list_families and not args.holdout:
        raise SystemExit("Give --holdout (or --list_families to see the available family names).")
    if args.holdout:
        args.prefixes = [h.strip().lower() for h in args.holdout.split(",") if h.strip()]
        if not args.holdout_name:
            args.holdout_name = "_".join(h.replace(" ", "") for h in args.prefixes)
    return args


def _find_column(df, name):
    for c in df.columns:
        if c.strip().lower() == name.strip().lower():
            return c
    raise SystemExit(f"Column {name!r} not found. Available: {list(df.columns)}")


def build_holdout_splits(args, models_dir):
    df_raw = load_raw_data(args.data_path)
    fam_col = _find_column(df_raw, args.family_column)
    fam = df_raw[fam_col].astype(str).str.strip()
    if args.list_families:
        print(f"\nFamily values in column {fam_col!r} ({args.dataset_name}):")
        print(fam.value_counts().to_string())
        sys.exit(0)
    fam_l = fam.str.lower()
    is_held = np.zeros(len(df_raw), dtype=bool)
    for pre in args.prefixes:
        is_held |= fam_l.str.startswith(pre).values
    held_raw = df_raw[is_held].copy()
    pool_raw = df_raw[~is_held].copy()
    if len(held_raw) == 0:
        raise SystemExit(f"No rows matched prefixes {args.prefixes}. Run with --list_families.")
    held_counts = fam[is_held].value_counts().to_dict()
    print(f"[Holdout] {args.dataset_name}: held-out families {held_counts} -> {len(held_raw)} rows; "
          f"pool {len(pool_raw)} rows")

    # ---- pool: clean -> (drop family column if it is not the label) -> encode(fit=True) -> split
    pool_clean = clean_dataframe(pool_raw)
    label_col = resolve_label_column(pool_clean, "label")
    fam_col_clean = fam_col.strip().lower()
    drop_fam = fam_col_clean != label_col
    if drop_fam:
        pool_clean = pool_clean.drop(columns=[fam_col_clean], errors="ignore")
        print(f"[Holdout] Family column {fam_col_clean!r} removed from features (label column is {label_col!r}).")
    X, y, feature_names = encode_and_scale(pool_clean, label_col="label", fit=True, artifacts_dir=models_dir)
    splits = stratified_train_val_test_split(X, y, ae_contamination=args.ae_contamination)

    # ---- held-out rows: same transform, fit=False
    held_clean = clean_dataframe(held_raw)
    if drop_fam:
        held_clean = held_clean.drop(columns=[fam_col_clean], errors="ignore")
    X_h, y_h, _ = encode_and_scale(held_clean, label_col="label", fit=False, artifacts_dir=models_dir)
    if not np.all(y_h == 1):
        print(f"[Holdout] WARNING: {int((y_h == 0).sum())} held-out rows carry label 0; "
              f"they are kept but zero-day recall is computed on label-1 rows only.")
    assert X_h.shape[1] == splits["X_ae_train"].shape[1], "feature mismatch between pool and holdout"
    print(f"[Holdout] AE-train {len(splits['X_ae_train'])} | val {len(splits['X_val'])} | "
          f"test {len(splits['X_test'])} | held-out {len(X_h)} | features {X_h.shape[1]}")
    meta = {"dataset": args.dataset_name, "family_column": fam_col, "holdout_prefixes": args.prefixes,
            "held_out_families": held_counts, "n_heldout": int(len(X_h)), "n_pool": int(len(pool_raw)),
            "n_ae_train": int(len(splits["X_ae_train"])), "n_val": int(len(splits["X_val"])),
            "n_test": int(len(splits["X_test"])), "fusion_mode": args.fusion_mode}
    return splits, X_h, y_h, meta


def fit_aura_layers(splits, args, seed, models_dir):
    seed_models_dir = os.path.join(models_dir, f"seed_{seed}")
    os.makedirs(seed_models_dir, exist_ok=True)
    model, _, device = train_autoencoder(
        splits["X_ae_train"], input_dim=splits["X_ae_train"].shape[1], latent_dim=args.latent_dim,
        epochs=args.epochs, batch_size=args.batch_size, artifacts_dir=seed_models_dir, seed=seed)
    Z_train = extract_latent(model, splits["X_ae_train"], device)
    Z_val = extract_latent(model, splits["X_val"], device)
    km = fit_minibatch_kmeans(Z_train, k=args.k_clusters, artifacts_dir=seed_models_dir, seed=seed)
    guided_k, _ = select_k(Z_val, y_ref=splits["y_val"], seed=seed)
    if args.k_clusters is None and guided_k != km.n_clusters:
        km = fit_minibatch_kmeans(Z_train, k=guided_k, artifacts_dir=seed_models_dir, seed=seed)
    n_components = args.discovery_components if args.discovery_components is not None else km.n_clusters
    discovery = fit_threat_discovery_baseline(Z_train, Z_val, splits["y_val"], n_components=n_components,
                                              reg_covar=args.discovery_reg_covar, seed=seed)
    return model, device, km, discovery


def build_signals(model, device, km, discovery, X, val_ref=None):
    recon = compute_reconstruction_error(model, X, device)
    Z = extract_latent(model, X, device)
    clus, _ = compute_cluster_distance(km, Z)
    disc = compute_threat_discovery(Z, discovery)["threat_discovery_score"]
    ref = val_ref or {"r": recon, "c": clus, "d": disc}
    return (normalize_scores(recon, ref["r"]), normalize_scores(clus, ref["c"]),
            normalize_scores(disc, ref["d"]), {"r": recon, "c": clus, "d": disc})


def fuse_holdout(r, c, e, info, mode):
    w = info["weights"]
    if mode == "rank_preserving":
        fused, _ = rank_preserving_fusion(r, c, e, w, info.get("lambda", 0.5))
    elif mode == "linear":
        fused, _ = adaptive_risk_fusion(r, c, e, weights=w)
    else:  # gated / logistic: re-use the project's own test path through fit_and_apply is not
        # possible without val; fall back to the same linear base weights (documented).
        fused, _ = adaptive_risk_fusion(r, c, e, weights=w)
    return fused


def run_seed(splits, X_h, y_h, args, seed, results_dir, models_dir):
    model, device, km, discovery = fit_aura_layers(splits, args, seed, models_dir)
    r_v, c_v, e_v, raw_v = build_signals(model, device, km, discovery, splits["X_val"])
    r_t, c_t, e_t, _ = build_signals(model, device, km, discovery, splits["X_test"], val_ref=raw_v)
    r_h, c_h, e_h, _ = build_signals(model, device, km, discovery, X_h, val_ref=raw_v)
    inv = {}
    for key, v in (("r", r_v), ("c", c_v), ("e", e_v)):
        inv[key] = calibrate_score_orientation(v, splits["y_val"], component_name=key)["invert"]
    r_v, c_v, e_v = apply_orientation(r_v, inv["r"]), apply_orientation(c_v, inv["c"]), apply_orientation(e_v, inv["e"])
    r_t, c_t, e_t = apply_orientation(r_t, inv["r"]), apply_orientation(c_t, inv["c"]), apply_orientation(e_t, inv["e"])
    r_h, c_h, e_h = apply_orientation(r_h, inv["r"]), apply_orientation(c_h, inv["c"]), apply_orientation(e_h, inv["e"])
    fused_v, fused_t, info = fit_and_apply_fusion(r_v, c_v, e_v, splits["y_val"], r_t, c_t, e_t, mode=args.fusion_mode)
    fused_h = fuse_holdout(r_h, c_h, e_h, info, args.fusion_mode)
    thr = fit_thresholds_supervised(fused_v, splits["y_val"])
    y_pred_t, _ = decide(fused_t, thr)
    known, _ = evaluate(splits["y_test"], y_pred_t, fused_t, results_dir=results_dir,
                        tag=f"holdout_{args.dataset_name}_{args.holdout_name}_known_seed{seed}")
    y_pred_h, tiers_h = decide(fused_h, thr)
    attack_mask = y_h == 1
    zd_recall = float(np.mean(y_pred_h[attack_mask] == 1)) if attack_mask.any() else float("nan")
    tier = {t: float(np.mean(tiers_h[attack_mask] == t)) * 100.0 for t in ["Normal", "Suspicious", "Malicious"]}
    w = info["weights"]
    return {"dataset": args.dataset_name, "holdout": args.holdout_name, "fusion_mode": args.fusion_mode,
            "seed": seed,
            "known_test_macro_f1": known["macro_f1"], "known_test_roc_auc": known["roc_auc"],
            "known_test_recall": known["recall"],
            "zero_day_recall": zd_recall, "zero_day_n_samples": int(attack_mask.sum()),
            "zero_day_pct_normal": tier["Normal"], "zero_day_pct_suspicious": tier["Suspicious"],
            "zero_day_pct_malicious": tier["Malicious"],
            "w_reconstruction": w.get("w_reconstruction"), "w_cluster": w.get("w_cluster_distance"),
            "w_discovery": w.get("w_evolution"), "lambda": info.get("lambda")}


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    models_dir = os.path.join(args.models_dir, f"{args.dataset_name}_{args.holdout_name or 'list'}")
    os.makedirs(models_dir, exist_ok=True)
    splits, X_h, y_h, meta = build_holdout_splits(args, models_dir)
    tag = f"{args.dataset_name}_{args.holdout_name}_{args.fusion_mode}"
    rows = []
    for seed in range(args.n_seeds):
        print(f"\n[Holdout] {tag} -- seed {seed}")
        rows.append(run_seed(splits, X_h, y_h, args, seed, args.results_dir, models_dir))
        print(f"[Holdout] seed {seed}: zero-day recall {rows[-1]['zero_day_recall']:.4f} | "
              f"known Macro-F1 {rows[-1]['known_test_macro_f1']:.4f}")
        pd.DataFrame(rows).to_csv(os.path.join(args.results_dir, f"holdout_{tag}_per_seed.csv"), index=False)
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number]).drop(columns=["seed"])
    summ = pd.DataFrame({"metric": num.columns, "mean": num.mean().values, "std": num.std(ddof=1).values})
    summ.to_csv(os.path.join(args.results_dir, f"holdout_{tag}_summary.csv"), index=False)
    with open(os.path.join(args.results_dir, f"holdout_{tag}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\n" + "=" * 74 + f"\nHOLDOUT {tag} -- {args.n_seeds}-seed summary\n" + "=" * 74)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
