r"""
exp1_extended_baselines.py
==========================
Phase-1 experiment: extended baseline set under the IDENTICAL protocol used
by run_comparison_FINAL.py (same run_preprocessing() splits, same
normalize -> orientation -> validation-fitted Macro-F1 threshold -> test
evaluation path via compute_method_row()).

Baselines added (each is skipped with a clear message if its package is
not installed, so the run never dies because of one optional dependency):

  Unsupervised / one-class (fit on X_ae_train, the normal-only AE training
  partition, exactly like DIF/ECOD/DAGMM):
    IForest      sklearn.ensemble.IsolationForest        (classic reference)
    AutoEncoder  pyod.models.auto_encoder.AutoEncoder    (plain AE -- shows what
                                                          AURA adds over its own
                                                          reconstruction backbone)
    DeepSVDD     pyod.models.deep_svdd.DeepSVDD          (Ruff et al., ICML 2018)
    LUNAR        pyod.models.lunar.LUNAR                 (Goodge et al., AAAI 2022)

  Adaptive / streaming (fit incrementally on X_ae_train in row order, then
  scored on val/test; the only truly online detector in the comparison):
    HST          river.anomaly.HalfSpaceTrees            (Tan et al., IJCAI 2011)

  Supervised ceiling (trained on the LABELLED VALIDATION partition -- the
  same labels AURA uses for detector selection, fusion weights and
  thresholds -- and evaluated on test. Reported as an upper reference, not
  as a competitor: it uses attack labels at training time, AURA does not):
    GBDT-sup     sklearn.ensemble.HistGradientBoostingClassifier

Outputs (in --results_dir):
    comparison_extended_per_seed.csv   one row per (dataset, method, seed)
    comparison_extended_summary.csv    mean/std per (dataset, method)
    extended_baselines_skipped.txt     which methods were skipped and why

Usage (from the project root, same conventions as run_comparison_FINAL.py):
    py exp1_extended_baselines.py --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023,data\CICI20 ^
        --dataset_name TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017 --n_seeds 10 --results_dir results_v2
"""
import os
import sys
import time
import json
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.data_preprocessing import run_preprocessing, discover_datasets
from run_comparison_FINAL import compute_method_row, METRIC_COLUMNS

SUPPORTED = ["IForest", "AutoEncoder", "DeepSVDD", "LUNAR", "HST", "GBDT-sup"]


def parse_args():
    p = argparse.ArgumentParser(description="AURA extended baselines (Phase 1)")
    p.add_argument("--data_path", type=str, default=None,
                   help="Comma-separated real dataset paths (same as run_comparison_FINAL.py).")
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--methods", type=str, default=",".join(SUPPORTED),
                   help="Comma-separated subset of: " + ",".join(SUPPORTED))
    p.add_argument("--max_train_lunar", type=int, default=200000,
                   help="LUNAR builds a kNN graph; cap its fit set (random subset of X_ae_train).")
    p.add_argument("--max_train_deep", type=int, default=None,
                   help="Optional cap for AutoEncoder/DeepSVDD fit set (None = all).")
    p.add_argument("--deep_epochs", type=int, default=60)
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--results_dir", type=str, default="results_v2")
    args = p.parse_args()
    if args.data_path:
        paths = [x.strip() for x in args.data_path.split(",") if x.strip()]
        for pth in paths:
            if not os.path.exists(pth):
                raise SystemExit(f"--data_path entry does not exist: {pth!r}")
        if args.dataset_name:
            names = [x.strip() for x in args.dataset_name.split(",") if x.strip()]
            if len(names) != len(paths):
                raise SystemExit("--dataset_name must have the same number of entries as --data_path.")
        else:
            names = [os.path.splitext(os.path.basename(p_.rstrip("/\\")))[0] for p_ in paths]
        args.datasets = dict(zip(names, paths))
    else:
        discovered = discover_datasets("data")
        if not discovered:
            raise SystemExit("No --data_path given and nothing auto-discovered in data/.")
        args.datasets = discovered
    args.method_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in args.method_list if m not in SUPPORTED]
    if unknown:
        raise SystemExit(f"Unknown methods {unknown}; supported: {SUPPORTED}")
    return args


def _subsample(X, n_max, seed):
    if n_max is None or len(X) <= n_max:
        return X
    idx = np.random.default_rng(seed).choice(len(X), n_max, replace=False)
    return X[np.sort(idx)]


# ----------------------------------------------------------------------------
# Baseline wrappers: every wrapper exposes fit(X_train, splits) and score(X).
# Higher score must mean "more anomalous" only loosely -- compute_method_row()
# re-orients on validation, exactly as it does for DIF/ECOD/DAGMM.
# ----------------------------------------------------------------------------
class IForestWrapper:
    name = "IForest"

    def __init__(self, seed, args):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)

    def fit(self, X, splits):
        self.m.fit(X); return self

    def score(self, X):
        return -self.m.score_samples(X)


class PyodAutoEncoderWrapper:
    name = "AutoEncoder"

    def __init__(self, seed, args):
        from pyod.models.auto_encoder import AutoEncoder
        self.seed = seed
        kw = dict(epoch_num=args.deep_epochs, batch_size=256, verbose=0, random_state=seed)
        try:
            self.m = AutoEncoder(hidden_neuron_list=[128, 64], **kw)   # pyod >= 2.0
        except TypeError:
            self.m = AutoEncoder(hidden_neurons=[128, 64, 64, 128], epochs=args.deep_epochs,
                                 batch_size=256, verbose=0, random_state=seed)  # pyod 1.x
        self.cap = args.max_train_deep

    def fit(self, X, splits):
        self.m.fit(_subsample(X, self.cap, self.seed)); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


class DeepSVDDWrapper:
    name = "DeepSVDD"

    def __init__(self, seed, args):
        from pyod.models.deep_svdd import DeepSVDD
        self.seed, self.args = seed, args
        self.DeepSVDD = DeepSVDD
        self.cap = args.max_train_deep

    def fit(self, X, splits):
        Xf = _subsample(X, self.cap, self.seed)
        try:
            self.m = self.DeepSVDD(n_features=Xf.shape[1], hidden_neurons=[128, 64],
                                   epochs=self.args.deep_epochs, batch_size=256,
                                   verbose=0, random_state=self.seed)   # pyod >= 2.0
        except TypeError:
            self.m = self.DeepSVDD(hidden_neurons=[128, 64], epochs=self.args.deep_epochs,
                                   batch_size=256, verbose=0, random_state=self.seed)
        self.m.fit(Xf); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


class LUNARWrapper:
    name = "LUNAR"

    def __init__(self, seed, args):
        from pyod.models.lunar import LUNAR
        self.m = LUNAR(n_neighbours=5, n_epochs=min(200, 4 * args.deep_epochs), verbose=0)
        self.seed, self.cap = seed, args.max_train_lunar

    def fit(self, X, splits):
        self.m.fit(_subsample(X, self.cap, self.seed)); return self

    def score(self, X):
        return np.asarray(self.m.decision_function(X))


class HSTWrapper:
    """Half-Space Trees (river): streaming one-class anomaly detector.
    Learned one sample at a time over X_ae_train in row order (the stream),
    then scored on val/test. Features are min-max scaled to [0,1] with the
    AE-train range because HST assumes bounded inputs."""
    name = "HST"

    def __init__(self, seed, args):
        from river import anomaly
        self.m = anomaly.HalfSpaceTrees(n_trees=25, height=15, window_size=250, seed=seed)

    def fit(self, X, splits):
        self.lo = X.min(axis=0); self.hi = X.max(axis=0); self.rng = np.maximum(self.hi - self.lo, 1e-9)
        for row in self._iter(X):
            self.m.learn_one(row)
        return self

    def _iter(self, X):
        Xs = (X - self.lo) / self.rng
        Xs = np.clip(Xs, 0.0, 1.0)
        cols = [str(i) for i in range(X.shape[1])]
        for r in Xs:
            yield dict(zip(cols, r.tolist()))

    def score(self, X):
        return np.array([self.m.score_one(row) for row in self._iter(X)], dtype=float)


class GBDTSupervisedWrapper:
    """Supervised reference ceiling: trained on the LABELLED validation
    partition (attack + normal labels), evaluated on test. compute_method_row
    then fits its decision threshold on the same validation data, so the
    protocol is otherwise unchanged. This is NOT a fair peer of AURA -- it is
    the upper bound a label-rich detector reaches with the same labels AURA
    only uses for calibration."""
    name = "GBDT-sup"

    def __init__(self, seed, args):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                random_state=seed, class_weight="balanced")

    def fit(self, X, splits):
        self.m.fit(splits["X_val"], splits["y_val"]); return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


WRAPPERS = {w.name: w for w in [IForestWrapper, PyodAutoEncoderWrapper, DeepSVDDWrapper,
                                 LUNARWrapper, HSTWrapper, GBDTSupervisedWrapper]}


def run_one_dataset(dataset_name, data_path, args, skipped):
    print(f"\n{'=' * 74}\n[Extended] Dataset: {dataset_name} ({data_path})\n{'=' * 74}")
    models_dir = os.path.join(args.models_dir, dataset_name.replace(" ", "_"))
    splits, _ = run_preprocessing(data_path=data_path, artifacts_dir=models_dir,
                                  results_dir=args.results_dir, ae_contamination=args.ae_contamination)
    rows = []
    for seed in range(args.n_seeds):
        for mname in args.method_list:
            key = f"{dataset_name}/{mname}"
            if key in skipped:
                continue
            t0 = time.time()
            try:
                wrapper = WRAPPERS[mname](seed, args)
                wrapper.fit(splits["X_ae_train"], splits)
                val_s, test_s = wrapper.score(splits["X_val"]), wrapper.score(splits["X_test"])
            except ImportError as e:
                skipped[key] = f"package missing: {e}"
                print(f"[Extended] SKIP {mname} on {dataset_name}: {e}")
                continue
            except Exception as e:  # keep the run alive; record the failure
                skipped[key] = f"{type(e).__name__}: {e}"
                print(f"[Extended] FAIL {mname} on {dataset_name} seed {seed}: {type(e).__name__}: {e}")
                continue
            row, _ = compute_method_row(mname, val_s, test_s, splits["y_val"], splits["y_test"],
                                        args.results_dir, seed)
            row["dataset"] = dataset_name
            row["fit_plus_score_seconds"] = time.time() - t0
            rows.append(row)
            print(f"[Extended] {dataset_name} seed {seed} {mname:12s} "
                  f"MacroF1={row['macro_f1']:.4f} ROC={row['roc_auc']:.4f} PR={row['pr_auc']:.4f} "
                  f"({row['fit_plus_score_seconds']:.0f}s)")
        # checkpoint after each seed so a crash never loses everything
        pd.DataFrame(rows).to_csv(os.path.join(args.results_dir, f"_partial_extended_{dataset_name}.csv"), index=False)
    return rows


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    skipped = {}
    all_rows = []
    for name, path in args.datasets.items():
        all_rows.extend(run_one_dataset(name, path, args, skipped))
        pd.DataFrame(all_rows).to_csv(os.path.join(args.results_dir, "comparison_extended_per_seed.csv"), index=False)
    if not all_rows:
        raise SystemExit("No baseline produced a result. See extended_baselines_skipped.txt")
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.results_dir, "comparison_extended_per_seed.csv"), index=False)
    cols = [c for c in METRIC_COLUMNS if c in df.columns]
    agg = df.groupby(["dataset", "method"])[cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["dataset", "method"] + [f"{m}_{s}" for m in cols for s in ("mean", "std")]
    agg.to_csv(os.path.join(args.results_dir, "comparison_extended_summary.csv"), index=False)
    with open(os.path.join(args.results_dir, "extended_baselines_skipped.txt"), "w") as f:
        f.write("\n".join(f"{k}: {v}" for k, v in skipped.items()) or "nothing skipped\n")
    print("\n" + "=" * 74 + "\nEXTENDED BASELINES -- Macro-F1 mean (std) per dataset\n" + "=" * 74)
    piv = df.pivot_table(index="method", columns="dataset", values="macro_f1", aggfunc=["mean", "std"])
    print(piv.round(4).to_string())
    if skipped:
        print("\nSkipped/failed:\n  " + "\n  ".join(f"{k}: {v}" for k, v in skipped.items()))
    print(f"\nWritten: {os.path.join(args.results_dir, 'comparison_extended_per_seed.csv')}")


if __name__ == "__main__":
    main()
