r"""
exp5_aura_v2.py
===============
AURA v2 study: composite-objective fusion weights + conformal benign-anchored
calibration (see aura_v2_core.py). One trained representation per seed feeds
every variant and the whole ablation, so this is AURA-only and cheap compared
with the main comparison.

Protocols
  standard  : the paper's stratified split per dataset (same run_preprocessing()
              as run_comparison_FINAL.py). Output: standard_per_seed.csv
  holdout   : attack-family holdout (same construction as exp2_family_holdout.py).
              Output: holdout_<dataset>_<family>_per_seed.csv
  temporal  : CICIDS2017 day-ordered (same loader as exp3_temporal_cicids2017.py):
              fit Mon+Tue benign, calibrate Wed, test Thu/Fri, label-free
              re-calibration on Thursday -> Friday. Output: temporal_per_seed.csv

Baselines (optional, --baselines) are re-fitted and evaluated under BOTH operating-
point rules (supervised threshold and conformal alpha) so the comparison with
AURA-C is fair.

Usage
  py exp5_aura_v2.py standard --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023,data\CICI20 ^
     --dataset_name TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017 --n_seeds 10 --baselines ECOD --results_dir results_v2\aura_v2
  py exp5_aura_v2.py holdout  --data_path data\CICIOT2023 --dataset_name CICIoT2023 --family_column label --holdout Mirai --n_seeds 10
  py exp5_aura_v2.py temporal --data_path data\CICIDS2017_days --n_seeds 5 --baselines DAGMM,ECOD
"""
import os
import sys
import json
import argparse
import warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.data_preprocessing import (run_preprocessing, discover_datasets, load_raw_data, clean_dataframe,
                                    encode_and_scale, stratified_train_val_test_split, resolve_label_column)
from src.autoencoder import train_autoencoder
from src.latent_extraction import extract_latent
from src.clustering import fit_minibatch_kmeans, select_k
from src.threat_discovery import fit_threat_discovery_baseline
from src.official_baselines import DIFBaseline, ECODBaseline, DAGMMBaseline
import aura_v5_core as core

METRICS = ["macro_f1", "roc_auc", "pr_auc", "recall", "precision", "fpr_at_95_tpr", "detection_error",
           "benign_fpr", "alarm_rate", "oracle_macro_f1"]


def common_args(p):
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--fit_scope", default="all", choices=["all", "train"],
                   help="preprocessing statistics fitted on the whole dataset (paper) or on the training split only")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--baselines", type=str, default="",
                   help="Comma-separated subset of DIF,ECOD,DAGMM to evaluate under both operating-point rules.")
    p.add_argument("--dif_n_ensemble", type=int, default=50)
    p.add_argument("--dif_n_estimators", type=int, default=6)
    p.add_argument("--ecod_contamination", type=float, default=0.1)
    p.add_argument("--dagmm_epochs", type=int, default=200)
    p.add_argument("--dagmm_batch_size", type=int, default=1024)
    p.add_argument("--no_ablation", action="store_true")
    p.add_argument("--models_dir", type=str, default="models_v2")
    p.add_argument("--results_dir", type=str, default="results_v2/aura_v5")


def parse_args():
    p = argparse.ArgumentParser(description="AURA v2 study")
    sub = p.add_subparsers(dest="protocol", required=True)
    s = sub.add_parser("standard"); common_args(s)
    h = sub.add_parser("holdout"); common_args(h)
    h.add_argument("--family_column", type=str, required=True)
    h.add_argument("--holdout", type=str, required=True, help="comma-separated case-insensitive prefixes")
    t = sub.add_parser("temporal"); common_args(t)
    t.add_argument("--mode", type=str, default="files", choices=["files", "timestamp"])
    t.add_argument("--train_days", type=str, default="monday,tuesday")
    t.add_argument("--cal_days", type=str, default="wednesday")
    t.add_argument("--test_days", type=str, default="thursday,friday")
    t.add_argument("--recal_days", type=str, default="thursday")
    t.add_argument("--sample_frac", type=float, default=None)
    a = p.parse_args()
    a.baseline_list = [b.strip().upper() for b in a.baselines.split(",") if b.strip()]
    if a.protocol in ("standard",):
        if a.data_path:
            paths = [x.strip() for x in a.data_path.split(",") if x.strip()]
            names = [x.strip() for x in a.dataset_name.split(",")] if a.dataset_name else \
                [os.path.splitext(os.path.basename(p_.rstrip("/\\")))[0] for p_ in paths]
            a.datasets = dict(zip(names, paths))
        else:
            a.datasets = discover_datasets("data")
    return a


# ----------------------------------------------------------------------------
def fit_representation(X_ae, X_val, y_val, args, seed, models_dir):
    sd = os.path.join(models_dir, f"seed_{seed}"); os.makedirs(sd, exist_ok=True)
    model, _, device = train_autoencoder(X_ae, input_dim=X_ae.shape[1], latent_dim=args.latent_dim,
                                         epochs=args.epochs, batch_size=args.batch_size, artifacts_dir=sd, seed=seed)
    Z_tr = extract_latent(model, X_ae, device)
    Z_val = extract_latent(model, X_val, device)
    km = fit_minibatch_kmeans(Z_tr, k=args.k_clusters, artifacts_dir=sd, seed=seed)
    gk, _ = select_k(Z_val, y_ref=y_val, seed=seed)
    if args.k_clusters is None and gk != km.n_clusters:
        km = fit_minibatch_kmeans(Z_tr, k=gk, artifacts_dir=sd, seed=seed)
    n_comp = args.discovery_components if args.discovery_components is not None else km.n_clusters
    disc = fit_threat_discovery_baseline(Z_tr, Z_val, y_val, n_components=n_comp,
                                         reg_covar=args.discovery_reg_covar, seed=seed,
                                         X_baseline=X_ae, X_val=X_val)   # v4: raw-space LUNAR candidate
    return model, device, km, disc


def make_baseline(name, args, seed):
    if name == "DIF":
        return DIFBaseline(n_ensemble=args.dif_n_ensemble, n_estimators=args.dif_n_estimators, seed=seed)
    if name == "ECOD":
        return ECODBaseline(contamination=args.ecod_contamination)
    if name == "DAGMM":
        return DAGMMBaseline(epochs=args.dagmm_epochs, batch_size=args.dagmm_batch_size, seed=seed)
    raise ValueError(name)


def run_setting(tag, X_ae, X_val, y_val, tests_X, args, seed, models_dir, recal_X=None, tests_after_X=None):
    """tests_X: dict name -> (X, y). recal_X: unlabeled window X (labels ignored). Returns rows.
    v4: the validation window is split into V_sel / V_cal once per seed; detector selection
    and cluster refinement see V_sel only, the conformal references come from V_cal only."""
    sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
    print(f"[v5] {tag} seed {seed}: V_sel={len(sel_idx)} rows ({int(np.asarray(y_val)[sel_idx].sum())} attacks), "
          f"V_cal={len(cal_idx)} benign rows -> conformal refs A/B of {len(cal_idx)//2}")
    model, device, km, disc = fit_representation(X_ae, X_val[sel_idx], np.asarray(y_val)[sel_idx], args, seed, models_dir)
    raw_val = core.raw_signals(model, device, km, disc, X_val)
    tests = {t: (core.raw_signals(model, device, km, disc, X), y) for t, (X, y) in tests_X.items()}
    recal = None
    if recal_X is not None:
        recal = (core.raw_signals(model, device, km, disc, recal_X), None,
                 {t: tests[t] for t in tests_after_X})
    rows, info = core.evaluate_variants(raw_val, y_val, tests, seed, recal=recal, with_ablation=not args.no_ablation,
                                        cal_idx=cal_idx)
    for r in rows:
        r["setting"] = tag; r["method"] = "AURA"; r["discovery"] = disc["method"]; r["raw_discovery"] = disc["raw_method"]
        r["k_clusters"] = int(km.n_clusters)
    print(f"[v5] {tag} seed {seed}: discovery={disc['method']} raw={disc['raw_method']} K={km.n_clusters} w2={info['w2']} "
          f"|A|={info['n_ref_A']} |B|={info['n_ref_B']}")
    # per-seed dumps: selection record + p_T/labels for the alpha-vs-FPR curve
    ddir = os.path.join(args.results_dir, "per_seed"); os.makedirs(ddir, exist_ok=True)
    stem = tag.replace("/", "_").replace(" ", "_") + f"_seed{seed}"
    with open(os.path.join(ddir, stem + "_selection.json"), "w") as f:
        json.dump({"setting": tag, "seed": seed, "discovery": disc["method"], "raw_discovery": disc["raw_method"],
                   "raw_search": disc.get("raw_search_log"), "k_clusters": int(km.n_clusters),
                   "invert": {k: bool(v) for k, v in info["inv"].items()}, "w_v0": info["w0"], "w_v1": info["w1"],
                   "w_v2": info["w2"], "w_v2_stouffer": info["w2_stouffer"], "n_sel": info["n_sel"], "n_cal": info["n_cal"],
                   "n_ref_A": info["n_ref_A"], "n_ref_B": info["n_ref_B"],
                   "discovery_search": disc.get("search_log")}, f, indent=1, default=str)
    np.savez_compressed(os.path.join(ddir, stem + "_pvalues.npz"),
                        **{f"{t}_{k}": v for t, d in info["dumps"].items() for k, v in d.items()})
    for r in rows:
        if r["variant"] in ("V0_B3", "V1_comp", "V2_conf_S", "V2_conf_C05", "V2_conf_C01", "V2_stouffer_S", "V2_latent_only_S", "V2_wo_x_S"):
            print(f"      {r['variant']:12s} {r['test']:9s} MacroF1={r['macro_f1']:.4f} ROC={r['roc_auc']:.4f} "
                  f"PR={r['pr_auc']:.4f} recall={r['recall']:.4f} benignFPR={r['benign_fpr']:.4f}")
    for b in args.baseline_list:
        print(f"[v2] {tag} seed {seed}: baseline {b}")
        try:
            m = make_baseline(b, args, seed); m.fit(X_ae)
            s_val = m.score(X_val)
            b_tests = {t: (m.score(X), y) for t, (X, y) in tests_X.items()}
            b_recal = (m.score(recal_X), {t: b_tests[t] for t in tests_after_X}) if recal_X is not None else None
            brows = core.baseline_rules(b, s_val, y_val, b_tests, seed, recal=b_recal, cal_idx=cal_idx)
            for r in brows:
                r["setting"] = tag; r["method"] = b
            rows += brows
        except Exception as ex:
            print(f"[v2] baseline {b} failed: {type(ex).__name__}: {ex}")
    return rows


def write(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def summarise(df, path):
    keys = ["setting", "method", "variant", "test"]
    met = [m for m in METRICS if m in df.columns]
    g = df.groupby(keys)[met].agg(["mean", "std"]).reset_index()
    g.columns = keys + [f"{m}_{s}" for m in met for s in ("mean", "std")]
    g.to_csv(path, index=False)
    piv = df[df["method"] == "AURA"].pivot_table(index="variant", columns=["setting", "test"], values="macro_f1", aggfunc="mean")
    print("\n" + "=" * 78 + "\nAURA variants -- mean Macro-F1\n" + "=" * 78)
    print(piv.round(4).to_string())
    piv2 = df[df["method"] == "AURA"].pivot_table(index="variant", columns=["setting", "test"], values="roc_auc", aggfunc="mean")
    print("\nAURA variants -- mean ROC-AUC\n" + piv2.round(4).to_string())
    if (df["method"] != "AURA").any():
        pb = df[df["method"] != "AURA"].pivot_table(index="variant", columns=["setting", "test"], values="macro_f1", aggfunc="mean")
        print("\nBaselines under both rules -- mean Macro-F1\n" + pb.round(4).to_string())


# ----------------------------------------------------------------------------
def main_standard(args):
    rows = []
    out = os.path.join(args.results_dir, "standard_per_seed.csv")
    for dname, dpath in args.datasets.items():
        print(f"\n{'=' * 74}\n[v2] standard: {dname}\n{'=' * 74}")
        mdir = os.path.join(args.models_dir, "standard", dname.replace(" ", "_"))
        splits, _ = run_preprocessing(data_path=dpath, artifacts_dir=mdir, results_dir=args.results_dir,
                                      ae_contamination=args.ae_contamination, fit_scope=args.fit_scope)
        for seed in range(args.n_seeds):
            rows += run_setting(dname, splits["X_ae_train"], splits["X_val"], splits["y_val"],
                                {"test": (splits["X_test"], splits["y_test"])}, args, seed, mdir)
            write(rows, out)
    df = write(rows, out); summarise(df, os.path.join(args.results_dir, "standard_summary.csv"))


def main_holdout(args):
    sys.path.insert(0, os.getcwd())
    import exp2_family_holdout as h
    dname = args.dataset_name or os.path.splitext(os.path.basename(args.data_path.rstrip("/\\")))[0]
    prefixes = [x.strip().lower() for x in args.holdout.split(",") if x.strip()]
    hname = "_".join(x.replace(" ", "") for x in prefixes)
    ns = SimpleNamespace(data_path=args.data_path, dataset_name=dname, family_column=args.family_column,
                         list_families=False, prefixes=prefixes, holdout_name=hname,
                         ae_contamination=args.ae_contamination, fusion_mode="v2")
    mdir = os.path.join(args.models_dir, "holdout", f"{dname}_{hname}"); os.makedirs(mdir, exist_ok=True)
    splits, X_h, y_h, meta = h.build_holdout_splits(ns, mdir)
    rows = []
    out = os.path.join(args.results_dir, f"holdout_{dname}_{hname}_per_seed.csv")
    for seed in range(args.n_seeds):
        rows += run_setting(f"{dname}/{hname}", splits["X_ae_train"], splits["X_val"], splits["y_val"],
                            {"test": (splits["X_test"], splits["y_test"]), "holdout": (X_h, y_h)}, args, seed, mdir)
        write(rows, out)
    df = write(rows, out); summarise(df, os.path.join(args.results_dir, f"holdout_{dname}_{hname}_summary.csv"))
    with open(os.path.join(args.results_dir, f"holdout_{dname}_{hname}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main_temporal(args):
    sys.path.insert(0, os.getcwd())
    import exp3_temporal_cicids2017 as tmod
    days = lambda s: [d.strip().lower() for d in s.split(",") if d.strip()]
    ns = SimpleNamespace(data_path=args.data_path, mode=args.mode, sample_frac=args.sample_frac,
                         train_days=days(args.train_days), cal_days=days(args.cal_days),
                         test_days=days(args.test_days), recal_days=days(args.recal_days))
    frames = tmod.load_days(ns)
    fams = tmod.family_table(frames)
    print("[v2] label families per day:", {d: list(v)[:8] for d, v in fams.items()})
    mdir = os.path.join(args.models_dir, "temporal"); os.makedirs(mdir, exist_ok=True)
    X_ae, enc = tmod.encode_split(frames, ns, mdir)
    X_cal, y_cal = tmod.stack(enc, ns.cal_days)
    tests_X = {d: enc[d] for d in ns.test_days if d in enc}
    later = [d for d in ns.test_days if d in enc and tmod.DAYS.index(d) > max(tmod.DAYS.index(x) for x in ns.recal_days)]
    recal_X = tmod.stack(enc, ns.recal_days)[0] if ns.recal_days and later else None
    rows = []
    out = os.path.join(args.results_dir, "temporal_per_seed.csv")
    for seed in range(args.n_seeds):
        rows += run_setting("CICIDS2017-temporal", X_ae, X_cal, y_cal, tests_X, args, seed, mdir,
                            recal_X=recal_X, tests_after_X=later)
        write(rows, out)
    df = write(rows, out); summarise(df, os.path.join(args.results_dir, "temporal_summary.csv"))


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    {"standard": main_standard, "holdout": main_holdout, "temporal": main_temporal}[args.protocol](args)
