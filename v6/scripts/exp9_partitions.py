# -*- coding: utf-8 -*-
r"""
exp9_partitions.py  --  new partitions + train-only preprocessing (audit M7, M8; run 3)
======================================================================================
The paper's ten seeds share ONE stratified 60/20/20 split (random_state 42) and fit the
imputation medians, category maps and scaler on the whole dataset. This script reruns the
main comparison with

  (i)  preprocessing statistics fitted on the training rows only   (--fit_scope train, default)
  (ii) P different partitions (--split_seeds, default 42,101,202,303,404)
       x M model seeds (--n_seeds, default 2 -> seeds 0,1)

for AURA (AURA-S, AURA-C at alpha 0.05 and 0.01, best single evidence, every ablation variant)
AND for the baselines, on the identical partition and the identical transformed feature
matrices. One preprocessing pass per (dataset, partition) feeds every method.

How the partition seed reaches the data
  release run_preprocessing() cannot take a split seed (42 is hard-coded twice), so
  exp9_common.preprocess_partition() calls the same release functions with the seed passed
  explicitly and verifies the resulting partition. For split seed 42 it returns arrays
  identical to run_preprocessing() (checked automatically in --quick mode).

Operating-point rules (identical for every method, same V_sel / V_cal rows per seed)
  S      threshold with the best Macro-F1 on the whole validation window (AURA-S rule)
  C      split-conformal rule p <= alpha against the benign calibration rows V_cal
         (AURA: fused p-value against reference B; baselines: their score against V_cal)
  Sclip  baselines only: the protocol of the paper's main table (scores min-max normalised
         with the 1st/99th validation percentiles and clipped to [0,1] before the threshold
         search). Reported so that the new numbers can be compared with the printed ones.
  GBDT is the supervised ceiling trained on the labelled validation window; it gets rule S
  only (its calibration rows are training rows, so a conformal rule would be meaningless).

Baselines (--baselines, comma list; "auto" = all below, "none" = AURA only)
  LUNAR AE IFOREST ECOD DIF DAGMM HSTREES DEEPSVDD GBDT        (release wrappers, release defaults)
  On datasets with more than --slow_rows rows (default 1,000,000 -> CICIDS2017) the methods in
  --slow_baselines (default DIF,DAGMM; about 6,400 s and 5,400 s per run there) are left out.
  An explicit --baselines list is used as given for every dataset.

--tune_baselines  small validation search for the baselines (reviewer point: AURA chooses
  detectors on validation while baselines run at defaults): LUNAR n_neighbours in
  --lunar_k_grid (5,10,20,50) and Isolation Forest n_estimators in --iforest_trees_grid
  (100,200,300; 200 is the release default). The value with the best Macro-F1 on V_sel -- the
  labelled validation rows AURA itself selects on -- is kept; V_cal is not touched, so the
  conformal rule stays valid for the tuned detector. Rows carry tuned=1 and the chosen value.

Output (results_v2\aura_v6\)
  partitions_per_run.csv        one row per (setting, split_seed, seed, method, rule, alpha, tuned)
  partitions_per_run_done.jsonl ledger used for resume (do not edit)
  partitions_meta.jsonl         sizes and row-hash of every partition
  partitions_tuning.jsonl       validation score of every tuning candidate
  per_seed\                     AURA selection record and p-values per run (as exp7 writes them)
  exp9_log.txt                  progress log
Rows are appended and flushed after every unit (one AURA fit, or one baseline); a rerun of the
same command continues where the previous one stopped.

Usage (project root)
  py exp9_partitions.py --quick --fresh --data_path data\TON-IoT --dataset_name TON-IoT          (dry run)
  py exp9_partitions.py --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023 ^
     --dataset_name TON-IoT,Edge-IIoT,CICIoT2023 --tune_baselines
  py exp9_partitions.py --data_path data\CICI20 --dataset_name CICIDS2017 --tune_baselines ^
     --out_name partitions_per_run_cicids.csv
  py exp9_partitions.py --plan --data_path ... --dataset_name ...      (prints units and time, runs nothing)
"""
import exp9_common as C          # first: applies --threads before numpy / torch are imported

import os
import re
import gc
import sys
import json
import time
import argparse
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")

DEFAULT_BASELINES = ["LUNAR", "AE", "IFOREST", "ECOD", "DIF", "DAGMM", "HSTREES", "DEEPSVDD", "GBDT"]
WRAPPER_CLASS = {"LUNAR": "LUNARWrapper", "AE": "PyodAutoEncoderWrapper", "IFOREST": "IForestWrapper",
                 "HSTREES": "HSTWrapper", "DEEPSVDD": "DeepSVDDWrapper", "GBDT": "GBDTSupervisedWrapper"}
OFFICIAL = ("ECOD", "DIF", "DAGMM")
ALIASES = {"AUTOENCODER": "AE", "IF": "IFOREST", "ISOLATIONFOREST": "IFOREST", "HST": "HSTREES", "HS-TREES": "HSTREES",
           "DEEP-SVDD": "DEEPSVDD", "SVDD": "DEEPSVDD", "GBDT-SUP": "GBDT"}
TUNABLE = {"LUNAR": ("n_neighbours", 5), "IFOREST": ("n_estimators", 200)}   # parameter, release default
NO_CONFORMAL = ("GBDT",)

METRICS = ["macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
           "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1"]
KEY_FIELDS = ["setting", "fit_scope", "split_seed", "seed", "unit"]
COLS = (KEY_FIELDS + ["method", "rule", "alpha", "tuned", "hparam", "variant", "test"] + METRICS +
        ["w_r", "w_c", "w_d", "w_x", "val_J", "best_single", "discovery", "raw_discovery", "k_clusters",
         "n_ref_A", "n_ref_B", "n_sel", "n_cal", "n_ae_train", "n_val", "n_test", "n_benign_test",
         "val_select_f1", "n_nonfinite", "seconds", "partition_hash", "quick"])


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6: main comparison on new partitions with train-only preprocessing",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", type=str, default=None, help="comma-separated dataset folders (as exp7)")
    p.add_argument("--dataset_name", type=str, default=None, help="comma-separated names, same order")
    p.add_argument("--split_seeds", type=str, default="42,101,202,303,404", help="partition seeds (P)")
    p.add_argument("--n_seeds", type=int, default=2, help="model seeds per partition (M): 0..M-1")
    p.add_argument("--fit_scope", default="train", choices=["train", "all"],
                   help="train = statistics from the training rows of each partition (default); all = paper setting")
    p.add_argument("--baselines", type=str, default="auto",
                   help="comma list of " + ",".join(DEFAULT_BASELINES) + " | auto | none")
    p.add_argument("--slow_baselines", type=str, default="DIF,DAGMM",
                   help="left out (in auto mode) on datasets with more than --slow_rows rows")
    p.add_argument("--slow_rows", type=int, default=1_000_000)
    p.add_argument("--no_aura", action="store_true", help="baselines only")
    p.add_argument("--tune_baselines", action="store_true")
    p.add_argument("--lunar_k_grid", type=str, default="5,10,20,50")
    p.add_argument("--iforest_trees_grid", type=str, default="100,200,300")
    # AURA (release defaults)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--no_ablation", action="store_true",
                   help="skip the ablation variants (also drops the best-single-evidence rows)")
    # baselines (release defaults of exp1_extended_baselines.py / run_comparison_FINAL.py)
    p.add_argument("--deep_epochs", type=int, default=60)
    p.add_argument("--max_train_lunar", type=int, default=200000)
    p.add_argument("--max_train_deep", type=int, default=None)
    p.add_argument("--dif_n_ensemble", type=int, default=50)
    p.add_argument("--dif_n_estimators", type=int, default=6)
    p.add_argument("--ecod_contamination", type=float, default=0.1)
    p.add_argument("--dagmm_epochs", type=int, default=200)
    p.add_argument("--dagmm_batch_size", type=int, default=1024)
    # files
    p.add_argument("--results_dir", type=str, default="aura_v6", help="relative to --out_root")
    p.add_argument("--out_name", type=str, default="partitions_per_run.csv",
                   help="use another name (partitions_per_run_<tag>.csv) for a second window running in parallel")
    p.add_argument("--models_dir", type=str, default="models_v6", help="relative to --out_root")
    # run control
    p.add_argument("--quick", action="store_true",
                   help="dry run: 20,000-row subsample, 1 partition, 1 seed, 3 epochs, reduced grids; "
                        "writes to <results_dir>_quick and checks the preprocessing against the release")
    p.add_argument("--quick_rows", type=int, default=20000)
    p.add_argument("--threads", type=int, default=None, help="cap CPU threads (default: library default)")
    p.add_argument("--fresh", action="store_true", help="ignore earlier results of this output file (kept as .bak)")
    p.add_argument("--retry_failed", action="store_true", help="run units again that failed in an earlier run")
    p.add_argument("--plan", action="store_true", help="print the units and the expected time, run nothing")
    p.add_argument("--allow_config_change", action="store_true")
    C.add_root_args(p)
    a = p.parse_args()
    a.datasets = C.parse_datasets(a.data_path, a.dataset_name, a.data_root, a.datasets)
    C.apply_out_root(a)
    try:
        a.split_seed_list = [int(x) for x in a.split_seeds.split(",") if x.strip()]
        a.lunar_grid = [int(x) for x in a.lunar_k_grid.split(",") if x.strip()]
        a.iforest_grid = [int(x) for x in a.iforest_trees_grid.split(",") if x.strip()]
    except ValueError:
        raise SystemExit("--split_seeds / --lunar_k_grid / --iforest_trees_grid must be comma-separated integers")
    if len(set(a.split_seed_list)) != len(a.split_seed_list) or not a.split_seed_list:
        raise SystemExit("--split_seeds must be non-empty and without duplicates")
    a.explicit_baselines = a.baselines.strip().lower() not in ("auto", "none", "")
    if a.baselines.strip().lower() in ("none", ""):
        a.baseline_names = []
    elif a.baselines.strip().lower() == "auto":
        a.baseline_names = list(DEFAULT_BASELINES)
    else:
        a.baseline_names = []
        for b in a.baselines.split(","):
            b = b.strip().upper()
            if not b:
                continue
            b = ALIASES.get(b, b)
            if b not in DEFAULT_BASELINES:
                raise SystemExit(f"unknown baseline {b!r}; choose from {DEFAULT_BASELINES}")
            if b not in a.baseline_names:
                a.baseline_names.append(b)
    a.slow_list = [ALIASES.get(x.strip().upper(), x.strip().upper()) for x in a.slow_baselines.split(",") if x.strip()]
    if a.quick:
        a.results_dir = a.results_dir.rstrip("/\\") + "_quick"
        a.models_dir = a.models_dir.rstrip("/\\") + "_quick"
        a.split_seed_list = a.split_seed_list[:1]
        a.n_seeds = 1
        a.epochs = min(a.epochs, 3)
        a.deep_epochs = min(a.deep_epochs, 3)
        a.dagmm_epochs = min(a.dagmm_epochs, 3)
        a.dif_n_ensemble = min(a.dif_n_ensemble, 4)
        a.lunar_grid = a.lunar_grid[:2]
        a.iforest_grid = a.iforest_grid[:2]
    for name, (param, default) in TUNABLE.items():        # the release default is always a candidate
        grid = a.lunar_grid if name == "LUNAR" else a.iforest_grid
        if default not in grid:
            grid.insert(0, default)
    if a.no_aura and not a.baseline_names:
        raise SystemExit("--no_aura with --baselines none leaves nothing to run")
    return a


# ----------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------
class _Det:
    """Uniform fit(X, splits) / score(X) over the release wrappers."""

    def __init__(self, obj, needs_splits):
        self.obj, self.needs_splits = obj, needs_splits

    def fit(self, X, splits):
        if self.needs_splits:
            self.obj.fit(X, splits)
        else:
            self.obj.fit(X)
        return self

    def score(self, X):
        return np.asarray(self.obj.score(X), dtype=np.float64)


def make_detector(name, seed, hp, ctx):
    """name: canonical baseline name; hp: None (release default) or the tuned hyper-parameter value."""
    X1, E, bargs, eargs = ctx["X1"], ctx["E"], ctx["bargs"], ctx["eargs"]
    if name in OFFICIAL:
        return _Det(E.make_baseline(name, eargs, seed), needs_splits=False)
    w = getattr(X1, WRAPPER_CLASS[name])(seed, bargs)
    if name == "LUNAR" and hp is not None and int(hp) != int(getattr(w.m, "n_neighbours", TUNABLE["LUNAR"][1])):
        from pyod.models.lunar import LUNAR
        w.m = LUNAR(n_neighbours=int(hp), n_epochs=int(getattr(w.m, "n_epochs", 200)), verbose=0)
    if name == "IFOREST" and hp is not None:
        w.m.set_params(n_estimators=int(hp))
    return _Det(w, needs_splits=True)


def fit_score(name, seed, hp, sp, ctx):
    C.seed_everything(seed)
    t0 = time.time()
    det = make_detector(name, seed, hp, ctx)
    det.fit(sp["X_ae_train"], sp)
    if name in ("ECOD", "DIF"):
        # ECOD re-estimates its tails on the scored batch and DeepOD's DIF normalises its random
        # representations per call, so scores depend on the batch. Scoring validation (which holds the
        # conformal reference rows) and test in ONE call keeps the rows exchangeable for rule C.
        s_all = det.score(np.vstack([sp["X_val"], sp["X_test"]]))
        nv = len(sp["X_val"])
        s_val, nb1 = C.sanitize_scores(s_all[:nv])
        s_test, nb2 = C.sanitize_scores(s_all[nv:])
    else:
        s_val, nb1 = C.sanitize_scores(det.score(sp["X_val"]))
        s_test, nb2 = C.sanitize_scores(det.score(sp["X_test"]))
    secs = time.time() - t0
    del det
    C.free_torch()
    if len(s_val) != len(sp["y_val"]) or len(s_test) != len(sp["y_test"]):
        raise RuntimeError(f"{name}: score length does not match the window length")
    return {"s_val": s_val, "s_test": s_test, "seconds": secs, "n_nonfinite": nb1 + nb2}


def vsel_macro_f1(core, name, s_val, y_val, sel_idx):
    """Best Macro-F1 over all thresholds on V_sel, orientation decided on V_sel (as baseline_rules does)."""
    from src.reconstruction_error import normalize_scores, calibrate_score_orientation
    s = np.asarray(s_val, float)
    ys = np.asarray(y_val)[sel_idx]
    nv = normalize_scores(s[sel_idx], s[sel_idx])
    inv = bool(calibrate_score_orientation(nv, ys, component_name=name)["invert"])
    o = -s if inv else s
    return float(core.best_macro_f1(ys, o[sel_idx])[0])


def paper_clip_metrics(core, name, s_val, y_val, s_test, y_test):
    """The baseline protocol of the paper's main table (run_comparison_FINAL.compute_method_row):
    percentile min-max normalisation clipped to [0,1] -> orientation -> exact threshold search."""
    from src.reconstruction_error import normalize_scores, calibrate_score_orientation, apply_orientation
    from src.threat_decision import fit_thresholds_supervised, decide
    val_norm = normalize_scores(s_val)
    test_norm = normalize_scores(s_test, s_val)
    inv = calibrate_score_orientation(val_norm, y_val, component_name=name)["invert"]
    v, t = apply_orientation(val_norm, inv), apply_orientation(test_norm, inv)
    thr = fit_thresholds_supervised(v, y_val)
    return core.full_metrics(y_test, t, decide(t, thr)[0])


def baseline_rows(core, name, res, sp, seed, sel_idx, cal_idx, base):
    y_val, y_test = np.asarray(sp["y_val"]), np.asarray(sp["y_test"])
    out = []
    brows = core.baseline_rules(name, res["s_val"], y_val, {"test": (res["s_test"], y_test)}, seed, cal_idx=cal_idx)
    for r in brows:
        m = re.match(r"^(.*)_C(\d\d)$", r["variant"])
        if m:
            if name in NO_CONFORMAL:
                continue
            rule, alpha = "C", int(m.group(2)) / 100.0
        else:
            rule, alpha = "S", None
        out.append({**base, "rule": rule, "alpha": alpha, "variant": r["variant"], "test": r["test"],
                    **{k: r.get(k) for k in METRICS}})
    mclip = paper_clip_metrics(core, name, res["s_val"], y_val, res["s_test"], y_test)
    out.append({**base, "rule": "Sclip", "alpha": None, "variant": f"{name}_Sclip", "test": "test",
                **{k: mclip.get(k) for k in METRICS}})
    vf = vsel_macro_f1(core, name, res["s_val"], y_val, sel_idx)
    for r in out:
        r["val_select_f1"] = vf
        r["n_nonfinite"] = res["n_nonfinite"]
        r["n_cal"] = int(len(cal_idx))
        r["n_sel"] = int(len(sel_idx))
    return out


# ----------------------------------------------------------------------------
# AURA
# ----------------------------------------------------------------------------
def aura_fields(variant):
    m = re.match(r"^(.*)_C(\d\d)(.*)$", variant)
    if m:
        stem, rule, alpha = m.group(1) + m.group(3), "C", int(m.group(2)) / 100.0
    elif variant.endswith("_S"):
        stem, rule, alpha = variant[:-2], "S", None
    else:
        stem, rule, alpha = variant, "S", None
    method = {"V2_conf": "AURA", "V2_best_single": "AURA-best-single"}.get(stem, f"AURA[{stem}]")
    return method, rule, alpha


def aura_unit(E, core, dname, sp, eargs, seed, mdir, base, tag):
    # The release seeds torch inside the autoencoder and the LUNAR candidates, but PyOD's LUNAR also
    # draws its negative samples from numpy's GLOBAL generator, which exp7 never seeds: two runs of
    # the release with the same seed differ whenever a LUNAR candidate is involved. Seeding the global
    # generators here makes every AURA unit of this bundle repeatable (nothing in the release changes).
    C.seed_everything(seed)
    rows = E.run_setting(tag, sp["X_ae_train"], sp["X_val"], np.asarray(sp["y_val"]),
                         {"test": (sp["X_test"], np.asarray(sp["y_test"]))}, eargs, seed, mdir)
    sel = {}
    stem = tag.replace("/", "_").replace(" ", "_") + f"_seed{seed}"
    try:
        with open(os.path.join(eargs.results_dir, "per_seed", stem + "_selection.json"), "r") as f:
            sel = json.load(f)
    except Exception:
        pass
    out = []
    for r in rows:
        if r.get("method") != "AURA":
            continue
        method, rule, alpha = aura_fields(r["variant"])
        out.append({**base, "method": method, "rule": rule, "alpha": alpha, "tuned": 0, "hparam": "",
                    "variant": r["variant"], "test": r["test"], **{k: r.get(k) for k in METRICS},
                    "w_r": r.get("w_r"), "w_c": r.get("w_c"), "w_d": r.get("w_d"), "w_x": r.get("w_x"),
                    "val_J": r.get("val_J"), "best_single": r.get("best_single"), "discovery": r.get("discovery"),
                    "raw_discovery": r.get("raw_discovery"), "k_clusters": r.get("k_clusters"),
                    "n_ref_A": sel.get("n_ref_A"), "n_ref_B": sel.get("n_ref_B"), "n_sel": sel.get("n_sel"),
                    "n_cal": sel.get("n_cal")})
    main = [r for r in out if r["variant"] == "V2_conf_S"]
    if len(main) != 1 or main[0]["macro_f1"] is None or not np.isfinite(main[0]["macro_f1"]):
        raise RuntimeError("AURA run did not return a finite V2_conf_S row")
    return out


# ----------------------------------------------------------------------------
def units_for(args, n_rows_full, dname):
    names = list(args.baseline_names)
    if not args.explicit_baselines and n_rows_full is not None and n_rows_full > args.slow_rows:
        names = [b for b in names if b not in args.slow_list]
    units = ([] if args.no_aura else ["AURA"]) + names
    if args.tune_baselines:
        units += [f"{b}@tuned" for b in names if b in TUNABLE]
    return units


def unit_plan_seconds(args, dname, unit):
    if unit.endswith("@tuned"):
        b = unit.split("@")[0]
        grid = args.lunar_grid if b == "LUNAR" else args.iforest_grid
        return C.plan_seconds(dname, b) * max(len(grid) - 1, 1) * (1.5 if b == "LUNAR" else 1.0)
    return C.plan_seconds(dname, unit)


def print_plan(args):
    C.log("PLAN (nothing is run). Times are the per-unit times measured in the paper's own runs on the RTX A5500.")
    total = 0.0
    for dname, dpath in args.datasets.items():
        big = (C.plan_key(dname) == "cicids2017") or sum(d["bytes"] for d in C.describe_path(dpath)) > 400e6
        units = units_for(args, args.slow_rows + 1 if big else 0, dname)
        runs = len(args.split_seed_list) * args.n_seeds
        C.log(f"  {dname}: {len(args.split_seed_list)} partitions x {args.n_seeds} seeds = {runs} runs"
              + (" (treated as LARGE: slow baselines left out)" if big and not args.explicit_baselines else ""))
        dsum = 0.0
        for u in units:
            s = unit_plan_seconds(args, dname, u)
            dsum += (s if np.isfinite(s) else 0.0) * runs
            C.log(f"      {u:16s} {s:8.0f} s/run   x{runs} = {C.fmt_hms(s * runs)}")
        C.log(f"      preprocessing: about {'60-120 s' if big else '5-20 s'} per partition")
        C.log(f"    -> {dname}: about {C.fmt_hms(dsum)}")
        total += dsum
    C.log(f"TOTAL about {C.fmt_hms(total)} (one window, sequential)")


def summarise(csv_path):
    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
    except Exception as ex:
        C.log(f"summary skipped: {ex}")
        return
    if df.empty:
        return
    df["m"] = df["method"] + np.where(df["tuned"] == 1, " (tuned)", "")
    keep = df[~df["method"].str.startswith("AURA[")]
    s = keep[keep.rule == "S"].pivot_table(index="m", columns="setting", values="macro_f1", aggfunc=["mean", "std", "count"])
    C.log("\n" + "=" * 78 + "\nRule S (validation threshold): Macro-F1 mean / std / runs\n" + "=" * 78 + "\n" + s.round(4).to_string())
    c = keep[(keep.rule == "C") & (np.isclose(keep.alpha, 0.05))].pivot_table(
        index="m", columns="setting", values=["macro_f1", "benign_fpr"], aggfunc="mean")
    if len(c):
        C.log("\nRule C at alpha = 0.05: mean Macro-F1 and realised benign FPR\n" + c.round(4).to_string())


def main():
    args = parse_args()
    if args.plan:
        print_plan(args)
        return 0
    os.makedirs(args.results_dir, exist_ok=True)
    C.set_log_file(os.path.join(args.results_dir, "exp9_log.txt"))
    C.log(f"exp9_partitions {C.BUNDLE_VERSION} | " + " ".join(sys.argv[1:]))
    C.apply_torch_threads()
    E, core, X1, problems, _ = C.preflight(need_baselines=args.baseline_names)
    if problems:
        raise SystemExit("preflight failed; nothing was run. Fix the problems listed above "
                         "(the bundle must sit next to exp7_aura_v5.py and src\\ of the release).")
    eargs = C.exp7_default_args(E, latent_dim=args.latent_dim, epochs=args.epochs, batch_size=args.batch_size,
                                k_clusters=args.k_clusters, ae_contamination=args.ae_contamination,
                                no_ablation=args.no_ablation, results_dir=args.results_dir, models_dir=args.models_dir,
                                fit_scope=args.fit_scope, dif_n_ensemble=args.dif_n_ensemble,
                                dif_n_estimators=args.dif_n_estimators, ecod_contamination=args.ecod_contamination,
                                dagmm_epochs=args.dagmm_epochs, dagmm_batch_size=args.dagmm_batch_size)
    bargs = SimpleNamespace(deep_epochs=args.deep_epochs, max_train_lunar=args.max_train_lunar,
                            max_train_deep=args.max_train_deep)
    ctx = {"X1": X1, "E": E, "bargs": bargs, "eargs": eargs}
    out_csv = os.path.join(args.results_dir, args.out_name)
    stem = os.path.splitext(out_csv)[0]
    config = {"bundle": C.BUNDLE_VERSION, "quick": bool(args.quick), "quick_rows": args.quick_rows if args.quick else None,
              "latent_dim": args.latent_dim, "epochs": args.epochs, "batch_size": args.batch_size,
              "k_clusters": args.k_clusters, "ae_contamination": args.ae_contamination, "no_ablation": args.no_ablation,
              "deep_epochs": args.deep_epochs, "max_train_lunar": args.max_train_lunar,
              "max_train_deep": args.max_train_deep, "dif_n_ensemble": args.dif_n_ensemble,
              "dif_n_estimators": args.dif_n_estimators, "ecod_contamination": args.ecod_contamination,
              "dagmm_epochs": args.dagmm_epochs, "dagmm_batch_size": args.dagmm_batch_size,
              "lunar_k_grid": args.lunar_grid, "iforest_trees_grid": args.iforest_grid}
    if args.fresh and os.path.exists(stem + "_config.json"):
        os.remove(stem + "_config.json")
    C.check_run_config(stem + "_config.json", config, allow_change=args.allow_config_change)
    rl = C.ResultLog(out_csv, COLS, KEY_FIELDS, fresh=args.fresh, retry_failed=args.retry_failed)
    C.log(f"output {out_csv} | {rl.n_done()} unit(s) already finished")
    meta_path = os.path.join(args.results_dir, "partitions_meta.jsonl")
    tune_path = os.path.join(args.results_dir, "partitions_tuning.jsonl")
    seeds = list(range(args.n_seeds))
    observed = {}                       # (dataset, unit) -> list of seconds
    failures, disabled, consecutive = [], set(), {}
    t_start = time.time()

    def remaining_seconds(todo):
        tot = 0.0
        for (dn, u) in todo:
            obs = observed.get((dn, u))
            s = float(np.mean(obs)) if obs else unit_plan_seconds(args, dn, u)
            tot += s if np.isfinite(s) else 0.0
        return tot

    # units still open, per dataset (names only; the slow-baseline rule needs the row count -> refined after loading)
    def open_units(dname, n_rows_full):
        out = []
        for ss in args.split_seed_list:
            for seed in seeds:
                for u in units_for(args, n_rows_full, dname):
                    k = rl.key(setting=dname, fit_scope=args.fit_scope, split_seed=ss, seed=seed, unit=u)
                    if rl.is_done(k) or (rl.is_failed(k) and not args.retry_failed):
                        continue
                    out.append((ss, seed, u, k))
        return out

    # before a dataset is loaded its size is guessed from the name / file size (only used for the ETA
    # and to avoid loading a finished dataset); the slow-baseline rule itself uses the real row count
    def big_guess(dname, dpath):
        return (C.plan_key(dname) == "cicids2017") or sum(d["bytes"] for d in C.describe_path(dpath)) > 400e6

    global_todo = {dn: [(dn, u) for (_, _, u, _) in open_units(dn, args.slow_rows + 1 if big_guess(dn, dp) else 0)]
                   for dn, dp in args.datasets.items()}
    for dname, dpath in args.datasets.items():
        if not global_todo[dname]:
            C.log(f"{dname}: every unit is finished, dataset not loaded")
            continue
        df_raw, path_used, n_rows_full = C.load_dataset(dpath, quick_rows=args.quick_rows if args.quick else None,
                                                        quick_seed=0, quick_dir=args.models_dir, name=dname)
        if args.quick:
            C.selfcheck_preprocessing(df_raw, path_used, os.path.join(args.models_dir, "selfcheck", dname.replace(" ", "_")))
        todo = open_units(dname, n_rows_full)
        global_todo[dname] = [(dname, u) for (_, _, u, _) in todo]
        units_here = units_for(args, n_rows_full, dname)
        C.log(f"{dname}: units per run = {units_here} | open units: {len(todo)}")
        cache_all = None
        for ss in args.split_seed_list:
            part_todo = [t for t in todo if t[0] == ss]
            if not part_todo:
                continue
            art = os.path.join(args.models_dir, "partitions", dname.replace(" ", "_"), f"split{ss}_{args.fit_scope}")
            t0 = time.time()
            sp, meta = C.preprocess_partition(df_raw, art, split_seed=ss, fit_scope=args.fit_scope,
                                              ae_contamination=args.ae_contamination, results_dir=args.results_dir)
            C.log(f"{dname} split {ss}: preprocessing took {time.time() - t0:.0f}s")
            with open(meta_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"setting": dname, **meta, "data_path": path_used, "quick": bool(args.quick)}) + "\n")
            y_val = np.asarray(sp["y_val"])
            for seed in seeds:
                seed_todo = [t for t in part_todo if t[1] == seed]
                if not seed_todo:
                    continue
                sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
                base0 = {"setting": dname, "fit_scope": args.fit_scope, "split_seed": ss, "seed": seed,
                         "n_ae_train": meta["n_ae_train"], "n_val": meta["n_val"], "n_test": meta["n_test"],
                         "n_benign_test": meta["n_benign_test"], "partition_hash": meta["partition_hash"],
                         "quick": int(bool(args.quick))}
                cache = {}                                   # (baseline, hp) -> scores, shared by X and X@tuned
                for (_, _, unit, key) in seed_todo:
                    bname = unit.split("@")[0]
                    if (dname, bname) in disabled:
                        C.log(f"skip {dname} split {ss} seed {seed} {unit}: {bname} disabled after repeated failures")
                        continue
                    left = [x for dn in args.datasets for x in global_todo[dn]]
                    C.log(f">>> {dname} | split {ss} | seed {seed} | {unit}   "
                          f"(elapsed {C.fmt_hms(time.time() - t_start)}, known remaining about {C.fmt_hms(remaining_seconds(left))})")
                    t0 = time.time()
                    try:
                        base = {**base0, "unit": unit}
                        if unit == "AURA":
                            tag = f"{dname}__split{ss}_{args.fit_scope}"
                            mdir = os.path.join(art, "aura")
                            rows = aura_unit(E, core, dname, sp, eargs, seed, mdir, base, tag)
                        elif unit.endswith("@tuned"):
                            param, default = TUNABLE[bname]
                            grid = args.lunar_grid if bname == "LUNAR" else args.iforest_grid
                            cands = []
                            for hp in grid:
                                if (bname, hp) not in cache:
                                    cache[(bname, hp)] = fit_score(bname, seed, hp, sp, ctx)
                                res = cache[(bname, hp)]
                                cands.append((hp, vsel_macro_f1(core, bname, res["s_val"], y_val, sel_idx), res))
                            # best V_sel Macro-F1; ties go to the release default, then to grid order
                            best = sorted(cands, key=lambda c: (-round(c[1], 12), 0 if c[0] == default else 1,
                                                                grid.index(c[0])))[0]
                            rows = baseline_rows(core, bname, best[2], sp, seed, sel_idx, cal_idx,
                                                 {**base, "method": bname, "tuned": 1, "hparam": f"{param}={best[0]}"})
                            with open(tune_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps({"setting": dname, "fit_scope": args.fit_scope, "split_seed": ss,
                                                    "seed": seed, "method": bname, "param": param, "chosen": best[0],
                                                    "default": default, "quick": bool(args.quick),
                                                    "candidates": [{"value": hp, "vsel_macro_f1": vf,
                                                                    "seconds": round(res["seconds"], 2)}
                                                                   for hp, vf, res in cands]}) + "\n")
                        else:
                            hp0 = TUNABLE[bname][1] if bname in TUNABLE else None
                            if (bname, hp0) not in cache:
                                cache[(bname, hp0)] = fit_score(bname, seed, hp0, sp, ctx)
                            rows = baseline_rows(core, bname, cache[(bname, hp0)], sp, seed, sel_idx, cal_idx,
                                                 {**base, "method": bname, "tuned": 0,
                                                  "hparam": f"{TUNABLE[bname][0]}={hp0}" if bname in TUNABLE else ""})
                        secs = time.time() - t0
                        for r in rows:
                            r["seconds"] = round(secs, 2)
                        rl.append(key, rows, seconds=round(secs, 2))
                        observed.setdefault((dname, unit), []).append(secs)
                        consecutive[(dname, bname)] = 0
                        head = [r for r in rows if r["rule"] == "S" and (unit != "AURA" or r["variant"] == "V2_conf_S")]
                        c05 = [r for r in rows if r["rule"] == "C" and r["alpha"] == 0.05
                               and (unit != "AURA" or r["variant"] == "V2_conf_C05")]
                        C.log(f"<<< {dname} split {ss} seed {seed} {unit}: {len(rows)} rows in {secs:.0f}s | "
                              f"S Macro-F1 {head[0]['macro_f1']:.4f}"
                              + (f" | C(0.05) Macro-F1 {c05[0]['macro_f1']:.4f} FPR {c05[0]['benign_fpr']:.4f}" if c05 else "")
                              + (f" | {rows[0]['hparam']}" if rows[0].get("hparam") else ""))
                    except KeyboardInterrupt:
                        raise
                    except Exception as ex:                      # one unit must never kill a long run
                        msg = C.format_exc(ex)
                        C.log(f"!!! FAILED {dname} split {ss} seed {seed} {unit}: {msg}")
                        rl.mark_failed(key, f"{type(ex).__name__}: {ex}")
                        failures.append((dname, ss, seed, unit, f"{type(ex).__name__}: {ex}"))
                        consecutive[(dname, bname)] = consecutive.get((dname, bname), 0) + 1
                        if isinstance(ex, ImportError) or consecutive[(dname, bname)] >= 2:
                            disabled.add((dname, bname))
                            C.log(f"!!! {bname} is disabled on {dname} for the rest of this run")
                        C.free_torch()
                    if (dname, unit) in global_todo[dname]:
                        global_todo[dname].remove((dname, unit))
                del cache
                gc.collect()
            del sp
            gc.collect()
        del df_raw
        gc.collect()
    C.log(f"finished in {C.fmt_hms(time.time() - t_start)}; {rl.n_done()} unit(s) in {out_csv}")
    summarise(out_csv)
    if failures:
        C.log(f"\n{len(failures)} unit(s) FAILED (see exp9_log.txt). They are skipped on a rerun unless --retry_failed is given:")
        for f_ in failures:
            C.log("   " + " | ".join(str(x) for x in f_))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
