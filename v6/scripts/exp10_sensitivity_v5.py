# -*- coding: utf-8 -*-
r"""
exp10_sensitivity_v5.py  --  sensitivity of the CURRENT four-evidence AURA (audit M5; run 5)
===========================================================================================
exp4_sensitivity.py sweeps the old three-signal model (run_comparison_FINAL.py pipeline) and
used one seed on CICIDS2017. This script sweeps the four-evidence model of exp7_aura_v5.py /
aura_v5_core.py, one factor at a time, everything else at the release defaults, with the same
number of seeds on every dataset (default 3).

Factors (default value marked *)
  latent_dim   8, 16*, 32             autoencoder bottleneck          (refit per value)
  k_clusters   2, 4, 6, 8, adaptive*  K of the latent K-Means         (refit per value)
                                      NOTE: exp7 also uses K as the component count of the GMM
                                      candidate of the latent detector pool unless
                                      --fix_gmm_components is given, so this factor moves both.
  cal_frac     0.10, 0.25, 0.50*, 0.75  share of the benign validation rows that forms V_cal
                                      (the rest stays in V_sel)        (refit per value: V_sel changes)
  cal_size     200, 1000, 4000, all*  cap on |V_cal| with V_sel fixed, i.e. |A| = |B| = 100, 500, 2000
                                      (no refit: same trained model, smaller conformal references)
  grid_step    0.05, 0.10*, 0.20, 0.25  step of the fusion-weight simplex grid (no refit)

How the values reach the model
  latent_dim, k_clusters : attributes of the argument namespace read by
      exp7_aura_v5.fit_representation(); a fixed K overrides the adaptive choice because the
      refinement `select_k` is only applied when args.k_clusters is None.
  cal_frac / cal_size    : aura_v5_core.evaluate_variants(..., cal_idx=...) takes the calibration
      rows explicitly; this script builds them with the release rule (same generator, seed
      30000+seed) and a different fraction / cap. For 0.50 the split is asserted to be identical
      to aura_v5_core.sel_cal_split().
  grid_step              : aura_v5_core.simplex_grid is wrapped at run time (restored afterwards).
The fit and scoring calls are the ones exp7_aura_v5.run_setting() makes, in the same order
(fit_representation -> raw_signals on validation -> raw_signals on test -> evaluate_variants),
so the default row equals an `exp9_partitions.py` AURA row of the same partition and seed.

Reported per configuration and seed: AURA-S Macro-F1 (V2_conf_S), AURA-C Macro-F1 and realised
benign false-alarm rate at alpha 0.05 and 0.01 (V2_conf_C05 / C01), the selected detectors, K,
weights and the sizes of V_sel, V_cal, A and B.

Output (results_v2\aura_v6\)
  sensitivity_v5_per_seed.csv        rows appended + flushed after every configuration
  sensitivity_v5_per_seed_done.jsonl resume ledger
  sens_signals\                      evidence scores of the default configuration (lets the
                                     no-refit factors resume without a new fit)
  exp10_sens_log.txt

Usage (project root)
  py exp10_sensitivity_v5.py --quick --fresh --data_path data\TON-IoT --dataset_name TON-IoT
  py exp10_sensitivity_v5.py --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023 --dataset_name TON-IoT,Edge-IIoT,CICIoT2023
  py exp10_sensitivity_v5.py --data_path data\CICI20 --dataset_name CICIDS2017 --factors latent_dim,k_clusters ^
     --out_name sensitivity_v5_per_seed_cicids.csv
"""
import exp9_common as C          # first: applies --threads before numpy / torch are imported

import os
import gc
import sys
import json
import time
import argparse
import warnings
import contextlib

import numpy as np

warnings.filterwarnings("ignore")

FACTORS = ["latent_dim", "k_clusters", "cal_frac", "cal_size", "grid_step"]
RETRAIN = {"default": 1, "latent_dim": 1, "k_clusters": 1, "cal_frac": 1, "cal_size": 0, "grid_step": 0}
KEEP_VARIANTS = ("V2_conf_S", "V2_conf_C05", "V2_conf_C01")
METRICS = ["macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
           "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1"]
KEY_FIELDS = ["setting", "fit_scope", "split_seed", "seed", "factor", "value"]
COLS = (KEY_FIELDS + ["is_default", "retrain", "latent_dim", "k_requested", "k_clusters", "cal_frac", "cal_cap",
                      "grid_step", "variant", "rule", "alpha"] + METRICS +
        ["w_r", "w_c", "w_d", "w_x", "val_J", "discovery", "raw_discovery", "n_sel", "n_cal", "n_ref_A", "n_ref_B",
         "n_val_used", "n_ae_train", "n_test", "seconds", "partition_hash", "quick"])
DEFAULT_CAL_FRAC = 0.5
DEFAULT_STEP = 0.1


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6: sensitivity of the four-evidence model",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--n_seeds", type=int, default=3)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--fit_scope", default="train", choices=["train", "all"],
                   help="train (default) = statistics from the training rows; all = the paper's transductive setting")
    p.add_argument("--factors", type=str, default=",".join(FACTORS))
    p.add_argument("--latent_grid", type=str, default="8,16,32")
    p.add_argument("--k_grid", type=str, default="2,4,6,8,adaptive")
    p.add_argument("--cal_frac_grid", type=str, default="0.1,0.25,0.5,0.75")
    p.add_argument("--cal_size_grid", type=str, default="200,1000,4000")
    p.add_argument("--grid_step_grid", type=str, default="0.05,0.1,0.2,0.25")
    p.add_argument("--latent_dim", type=int, default=16, help="default latent dimension")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--fix_gmm_components", type=int, default=None,
                   help="decouple the GMM candidate from K (exp7 uses K components when this is not set)")
    p.add_argument("--results_dir", type=str, default="aura_v6", help="relative to --out_root")
    p.add_argument("--out_name", type=str, default="sensitivity_v5_per_seed.csv")
    p.add_argument("--models_dir", type=str, default="models_v6", help="relative to --out_root")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--quick_rows", type=int, default=20000)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--retry_failed", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--allow_config_change", action="store_true")
    C.add_root_args(p)
    a = p.parse_args()
    a.datasets = C.parse_datasets(a.data_path, a.dataset_name, a.data_root, a.datasets)
    C.apply_out_root(a)
    a.factor_list = [f.strip() for f in a.factors.split(",") if f.strip()]
    bad = [f for f in a.factor_list if f not in FACTORS]
    if bad:
        raise SystemExit(f"unknown factor(s) {bad}; choose from {FACTORS}")
    try:
        a.latent_values = [int(x) for x in a.latent_grid.split(",") if x.strip()]
        a.k_values = [x.strip().lower() for x in a.k_grid.split(",") if x.strip()]
        a.k_values = ["adaptive" if x == "adaptive" else int(x) for x in a.k_values]
        a.cal_frac_values = [float(x) for x in a.cal_frac_grid.split(",") if x.strip()]
        a.cal_size_values = [int(x) for x in a.cal_size_grid.split(",") if x.strip()]
        a.step_values = [float(x) for x in a.grid_step_grid.split(",") if x.strip()]
    except ValueError:
        raise SystemExit("could not parse one of the grids")
    for s in a.step_values:
        if abs(round(1.0 / s) - 1.0 / s) > 1e-9:
            raise SystemExit(f"--grid_step_grid: 1/{s} is not an integer")
    for f in a.cal_frac_values:
        if not 0.0 < f < 1.0:
            raise SystemExit("--cal_frac_grid values must lie strictly between 0 and 1")
    if a.quick:
        a.results_dir = a.results_dir.rstrip("/\\") + "_quick"
        a.models_dir = a.models_dir.rstrip("/\\") + "_quick"
        a.n_seeds = 1
        a.epochs = min(a.epochs, 3)
        a.latent_values = [v for v in a.latent_values if v != a.latent_dim][:1]
        a.k_values = [v for v in a.k_values if v != "adaptive"][:1]
        a.cal_frac_values = [v for v in a.cal_frac_values if abs(v - DEFAULT_CAL_FRAC) > 1e-12][1:2] or a.cal_frac_values[:1]
        a.cal_size_values = a.cal_size_values[:1]
        a.step_values = [v for v in a.step_values if v > DEFAULT_STEP + 1e-12][:1]
    return a


def fmt_val(v):
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def build_units(args):
    """List of (factor, value_string, config) for one (dataset, seed). The default unit comes first."""
    units = [("default", "default", {})]
    if "latent_dim" in args.factor_list:
        units += [("latent_dim", fmt_val(v), {"latent_dim": v}) for v in args.latent_values if v != args.latent_dim]
    if "k_clusters" in args.factor_list:
        units += [("k_clusters", fmt_val(v), {"k_clusters": v}) for v in args.k_values if v != "adaptive"]
    if "cal_frac" in args.factor_list:
        units += [("cal_frac", fmt_val(v), {"cal_frac": v}) for v in args.cal_frac_values
                  if abs(v - DEFAULT_CAL_FRAC) > 1e-12]
    if "cal_size" in args.factor_list:
        units += [("cal_size", fmt_val(v), {"cal_cap": v}) for v in args.cal_size_values]
    if "grid_step" in args.factor_list:
        units += [("grid_step", fmt_val(v), {"grid_step": v}) for v in args.step_values if abs(v - DEFAULT_STEP) > 1e-12]
    return units


# ----------------------------------------------------------------------------
def sel_cal_split_frac(y_val, seed, frac):
    """The release rule (aura_v5_core.sel_cal_split: generator 30000+seed, permutation of the benign
    validation rows, first part -> V_cal) with a free calibration fraction."""
    y = np.asarray(y_val)
    ben = np.where(y == 0)[0]
    rng = np.random.default_rng(30_000 + seed)
    ben = rng.permutation(ben)
    n_cal = len(ben) // 2 if abs(frac - 0.5) < 1e-12 else int(round(len(ben) * frac))
    n_cal = int(min(max(n_cal, 4), len(ben) - 2))
    cal = np.sort(ben[:n_cal])
    sel = np.sort(np.setdiff1d(np.arange(len(y)), cal))
    return sel, cal


@contextlib.contextmanager
def weight_grid_step(core, step):
    """Temporarily changes the step of the fusion-weight simplex grid (run-time wrapper only)."""
    if step is None or abs(step - DEFAULT_STEP) < 1e-12:
        yield
        return
    orig = core.simplex_grid

    def patched(active, step=step):
        return orig(active, step=step)
    core.simplex_grid = patched
    try:
        yield
    finally:
        core.simplex_grid = orig


def fit_signals(E, core, sp, eargs, seed, mdir, sel_idx):
    """Exactly the calls of exp7_aura_v5.run_setting(), in the same order, returning the raw evidences."""
    y_val = np.asarray(sp["y_val"])
    C.seed_everything(seed)      # see exp9_partitions.aura_unit: makes the LUNAR candidates repeatable
    model, device, km, disc = E.fit_representation(sp["X_ae_train"], sp["X_val"][sel_idx], y_val[sel_idx], eargs, seed, mdir)
    raw_val = core.raw_signals(model, device, km, disc, sp["X_val"])
    raw_test = core.raw_signals(model, device, km, disc, sp["X_test"])
    info = {"discovery": str(disc["method"]), "raw_discovery": str(disc["raw_method"]), "k_clusters": int(km.n_clusters)}
    del model, km, disc
    C.free_torch()
    return raw_val, raw_test, info


def evaluate(core, raw_val, y_val, raw_test, y_test, seed, cal_idx, step=None):
    with weight_grid_step(core, step):
        rows, info = core.evaluate_variants(raw_val, y_val, {"test": (raw_test, y_test)}, seed,
                                            with_ablation=False, cal_idx=cal_idx)
    out = [r for r in rows if r["variant"] in KEEP_VARIANTS and r["test"] == "test"]
    if len(out) != len(KEEP_VARIANTS):
        raise RuntimeError(f"evaluate_variants returned {len(out)} of the {len(KEEP_VARIANTS)} expected variants")
    return out, info


def to_rows(base, vrows, info, extra):
    out = []
    for r in vrows:
        v = r["variant"]
        rule, alpha = ("S", None) if v.endswith("_S") else ("C", int(v[-2:]) / 100.0)
        out.append({**base, **extra, "variant": v, "rule": rule, "alpha": alpha, **{k: r.get(k) for k in METRICS},
                    "w_r": r.get("w_r"), "w_c": r.get("w_c"), "w_d": r.get("w_d"), "w_x": r.get("w_x"),
                    "val_J": r.get("val_J"), "n_sel": info["n_sel"], "n_cal": info["n_cal"],
                    "n_ref_A": info["n_ref_A"], "n_ref_B": info["n_ref_B"]})
    return out


def save_signals(path, raw_val, raw_test, sel_idx, cal_idx, info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, sel_idx=sel_idx, cal_idx=cal_idx, info=json.dumps(info),
                        **{f"val_{k}": v for k, v in raw_val.items()}, **{f"test_{k}": v for k, v in raw_test.items()})
    os.replace(tmp, path)


def load_signals(path, core, n_val, n_test):
    try:
        z = np.load(path, allow_pickle=False)
        raw_val = {k: z[f"val_{k}"] for k in core.COMPONENTS}
        raw_test = {k: z[f"test_{k}"] for k in core.COMPONENTS}
        if any(len(v) != n_val for v in raw_val.values()) or any(len(v) != n_test for v in raw_test.values()):
            return None
        return raw_val, raw_test, z["sel_idx"], z["cal_idx"], json.loads(str(z["info"]))
    except Exception:
        return None


def unit_plan_seconds(dname, factor, value):
    a = C.plan_seconds(dname, "AURA")
    if RETRAIN[factor]:
        return a
    if factor == "grid_step":
        return a * (0.6 if float(value) < DEFAULT_STEP else 0.05)
    return a * 0.1


def print_plan(args):
    units = build_units(args)
    C.log("PLAN (nothing is run). One fit per configuration that needs a refit; AURA time per fit as measured "
          "in the paper's own runs (TON-IoT 110 s, Edge-IIoT 72 s, CICIoT2023 41 s, CICIDS2017 1800 s).")
    total = 0.0
    for dname in args.datasets:
        s = sum(unit_plan_seconds(dname, f, v) for f, v, _ in units) * args.n_seeds
        n_fit = sum(RETRAIN[f] for f, _, _ in units)
        C.log(f"  {dname}: {args.n_seeds} seeds x ({n_fit} fits + {len(units) - n_fit} re-evaluations) -> about {C.fmt_hms(s)}")
        total += s if np.isfinite(s) else 0.0
    C.log("  configurations: " + ", ".join(f"{f}={v}" for f, v, _ in units))
    C.log(f"TOTAL about {C.fmt_hms(total)}")


def summarise(csv_path):
    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
    except Exception as ex:
        C.log(f"summary skipped: {ex}")
        return
    if df.empty:
        return
    df["cfg"] = df["factor"] + "=" + df["value"].astype(str)
    s = df[df.variant == "V2_conf_S"].pivot_table(index="cfg", columns="setting", values="macro_f1", aggfunc="mean", sort=False)
    c = df[df.variant == "V2_conf_C05"].pivot_table(index="cfg", columns="setting", values=["macro_f1", "benign_fpr"],
                                                    aggfunc="mean", sort=False)
    C.log("\n" + "=" * 78 + "\nAURA-S Macro-F1 (mean over seeds)\n" + "=" * 78 + "\n" + s.round(4).to_string())
    C.log("\nAURA-C at alpha = 0.05: Macro-F1 and realised benign FPR (mean over seeds)\n" + c.round(4).to_string())


def main():
    args = parse_args()
    if args.plan:
        print_plan(args)
        return 0
    os.makedirs(args.results_dir, exist_ok=True)
    C.set_log_file(os.path.join(args.results_dir, "exp10_sens_log.txt"))
    C.log(f"exp10_sensitivity_v5 {C.BUNDLE_VERSION} | " + " ".join(sys.argv[1:]))
    C.apply_torch_threads()
    E, core, _, problems, _ = C.preflight()
    if problems:
        raise SystemExit("preflight failed; nothing was run.")
    out_csv = os.path.join(args.results_dir, args.out_name)
    stem = os.path.splitext(out_csv)[0]
    config = {"bundle": C.BUNDLE_VERSION, "quick": bool(args.quick), "quick_rows": args.quick_rows if args.quick else None,
              "latent_dim": args.latent_dim, "epochs": args.epochs, "batch_size": args.batch_size,
              "ae_contamination": args.ae_contamination, "fix_gmm_components": args.fix_gmm_components,
              "split_seed": args.split_seed}
    if args.fresh and os.path.exists(stem + "_config.json"):
        os.remove(stem + "_config.json")
    C.check_run_config(stem + "_config.json", config, allow_change=args.allow_config_change)
    rl = C.ResultLog(out_csv, COLS, KEY_FIELDS, fresh=args.fresh, retry_failed=args.retry_failed)
    C.log(f"output {out_csv} | {rl.n_done()} configuration(s) already finished")
    units = build_units(args)
    C.log("configurations per seed: " + ", ".join(f"{f}={v}" for f, v, _ in units))
    seeds = list(range(args.n_seeds))
    failures = []
    t_start = time.time()
    sig_dir = os.path.join(args.results_dir, "sens_signals")

    def is_open(dname, seed, f, v):
        k = rl.key(setting=dname, fit_scope=args.fit_scope, split_seed=args.split_seed, seed=seed, factor=f, value=v)
        return (not rl.is_done(k)) and (args.retry_failed or not rl.is_failed(k)), k

    for dname, dpath in args.datasets.items():
        if not any(is_open(dname, s, f, v)[0] for s in seeds for f, v, _ in units):
            C.log(f"{dname}: every configuration is finished, dataset not loaded")
            continue
        df_raw, path_used, _ = C.load_dataset(dpath, quick_rows=args.quick_rows if args.quick else None, quick_seed=0,
                                              quick_dir=args.models_dir, name=dname)
        art = os.path.join(args.models_dir, "sensitivity", dname.replace(" ", "_"), f"split{args.split_seed}_{args.fit_scope}")
        sp, meta = C.preprocess_partition(df_raw, art, split_seed=args.split_seed, fit_scope=args.fit_scope,
                                          ae_contamination=args.ae_contamination, results_dir=args.results_dir)
        del df_raw
        gc.collect()
        y_val, y_test = np.asarray(sp["y_val"]), np.asarray(sp["y_test"])
        for seed in seeds:
            sel0, cal0 = sel_cal_split_frac(y_val, seed, DEFAULT_CAL_FRAC)
            rs, rc = core.sel_cal_split(y_val, seed)
            if not (np.array_equal(sel0, rs) and np.array_equal(cal0, rc)):
                raise SystemExit("sel_cal_split_frac(0.5) differs from aura_v5_core.sel_cal_split(): "
                                 "the release changed its split rule; this script must be updated first.")
            base0 = {"setting": dname, "fit_scope": args.fit_scope, "split_seed": args.split_seed, "seed": seed,
                     "n_ae_train": meta["n_ae_train"], "n_test": meta["n_test"],
                     "partition_hash": meta["partition_hash"], "quick": int(bool(args.quick))}
            sig_path = os.path.join(sig_dir, f"{dname.replace(' ', '_')}_split{args.split_seed}_{args.fit_scope}_seed{seed}.npz")
            default_signals = None            # (raw_val, raw_test, info) of the default configuration, lazily
            for factor, value, cfg in units:
                opn, key = is_open(dname, seed, factor, value)
                if not opn:
                    continue
                done_units = rl.n_done()
                C.log(f">>> {dname} | seed {seed} | {factor}={value}   (elapsed {C.fmt_hms(time.time() - t_start)}, "
                      f"{done_units} configuration(s) in the file)")
                t0 = time.time()
                try:
                    base = {**base0, "factor": factor, "value": value, "is_default": int(factor == "default"),
                            "retrain": RETRAIN[factor]}
                    ld = cfg.get("latent_dim", args.latent_dim)
                    kreq = cfg.get("k_clusters", "adaptive")
                    frac = cfg.get("cal_frac", DEFAULT_CAL_FRAC)
                    extra = {"latent_dim": ld, "k_requested": kreq, "cal_frac": frac, "cal_cap": cfg.get("cal_cap", "all"),
                             "grid_step": cfg.get("grid_step", DEFAULT_STEP), "n_val_used": len(y_val)}
                    if RETRAIN[factor]:
                        sel_idx, cal_idx = sel_cal_split_frac(y_val, seed, frac)
                        eargs = C.exp7_default_args(E, latent_dim=int(ld), epochs=args.epochs, batch_size=args.batch_size,
                                                    k_clusters=None if kreq == "adaptive" else int(kreq),
                                                    discovery_components=args.fix_gmm_components,
                                                    ae_contamination=args.ae_contamination, results_dir=args.results_dir,
                                                    models_dir=args.models_dir, no_ablation=True)
                        mdir = os.path.join(art, f"{factor}_{value}".replace(".", "p"))
                        raw_val, raw_test, info_fit = fit_signals(E, core, sp, eargs, seed, mdir, sel_idx)
                        if factor == "default":
                            default_signals = (raw_val, raw_test, info_fit)
                            save_signals(sig_path, raw_val, raw_test, sel_idx, cal_idx, info_fit)
                        vrows, info = evaluate(core, raw_val, y_val, raw_test, y_test, seed, cal_idx)
                    else:
                        if default_signals is None:
                            got = load_signals(sig_path, core, len(y_val), len(y_test))
                            if got is not None and np.array_equal(got[2], sel0) and np.array_equal(got[3], cal0):
                                default_signals = (got[0], got[1], got[4])
                                C.log(f"    default-configuration evidences loaded from {sig_path}")
                            else:
                                C.log("    default-configuration evidences not on disk: fitting the default model again")
                                eargs = C.exp7_default_args(E, latent_dim=args.latent_dim, epochs=args.epochs,
                                                            batch_size=args.batch_size, k_clusters=None,
                                                            discovery_components=args.fix_gmm_components,
                                                            ae_contamination=args.ae_contamination,
                                                            results_dir=args.results_dir, models_dir=args.models_dir,
                                                            no_ablation=True)
                                rv, rt, inf = fit_signals(E, core, sp, eargs, seed, os.path.join(art, "default_default"), sel0)
                                default_signals = (rv, rt, inf)
                                save_signals(sig_path, rv, rt, sel0, cal0, inf)
                        raw_val, raw_test, info_fit = default_signals
                        if factor == "cal_size":
                            cap = int(cfg["cal_cap"])
                            if cap >= len(cal0):
                                rl.append(key, [], seconds=0.0, extra={"skipped": f"cap {cap} >= |V_cal| = {len(cal0)}"})
                                C.log(f"<<< {dname} seed {seed} cal_size={value}: skipped, |V_cal| is only {len(cal0)} "
                                      f"(the default row already is the largest possible reference)")
                                continue
                            sub = np.sort(np.random.default_rng(40_000 + seed).permutation(cal0)[:cap])
                            keep = np.sort(np.concatenate([sel0, sub]))
                            rv = {k: raw_val[k][keep] for k in core.COMPONENTS}
                            cal_pos = np.searchsorted(keep, sub)
                            extra["n_val_used"] = len(keep)
                            vrows, info = evaluate(core, rv, y_val[keep], raw_test, y_test, seed, cal_pos)
                        else:   # grid_step
                            vrows, info = evaluate(core, raw_val, y_val, raw_test, y_test, seed, cal0,
                                                   step=float(cfg["grid_step"]))
                    rows = to_rows(base, vrows, info, {**extra, "discovery": info_fit["discovery"],
                                                       "raw_discovery": info_fit["raw_discovery"],
                                                       "k_clusters": info_fit["k_clusters"]})
                    secs = time.time() - t0
                    for r in rows:
                        r["seconds"] = round(secs, 2)
                    rl.append(key, rows, seconds=round(secs, 2))
                    s_row = [r for r in rows if r["variant"] == "V2_conf_S"][0]
                    c_row = [r for r in rows if r["variant"] == "V2_conf_C05"][0]
                    C.log(f"<<< {dname} seed {seed} {factor}={value}: {secs:.0f}s | AURA-S Macro-F1 {s_row['macro_f1']:.4f} | "
                          f"AURA-C(0.05) Macro-F1 {c_row['macro_f1']:.4f} FPR {c_row['benign_fpr']:.4f} | "
                          f"K={info_fit['k_clusters']} {info_fit['discovery']}/{info_fit['raw_discovery']} "
                          f"|A|={info['n_ref_A']} |B|={info['n_ref_B']}")
                except KeyboardInterrupt:
                    raise
                except Exception as ex:
                    C.log(f"!!! FAILED {dname} seed {seed} {factor}={value}: {C.format_exc(ex)}")
                    rl.mark_failed(key, f"{type(ex).__name__}: {ex}")
                    failures.append((dname, seed, f"{factor}={value}", f"{type(ex).__name__}: {ex}"))
                    C.free_torch()
            del default_signals
            gc.collect()
        del sp
        gc.collect()
    C.log(f"finished in {C.fmt_hms(time.time() - t_start)}; {rl.n_done()} configuration(s) in {out_csv}")
    summarise(out_csv)
    if failures:
        C.log(f"\n{len(failures)} configuration(s) FAILED (see exp10_sens_log.txt); rerun with --retry_failed after fixing:")
        for f_ in failures:
            C.log("   " + " | ".join(str(x) for x in f_))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
