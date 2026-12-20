r"""
exp8_conformal_baselines.py  --  Experiment 1 of the v6 bundle
===============================================================
"Every detector under the same conformal rule" (audit items C4 and the clipping warning).

For every dataset and seed, with EXACTLY the split, preprocessing, V_sel / V_cal split and
benign reference halves A and B of `exp7_aura_v5.py standard`:

  AURA group (one trained representation per seed, the release's own fit_representation):
     AURA                        fused statistic, release pipeline (d, x clipped)   == V2_conf_*
     AURA_best_single            best single evidence, release pipeline             == V2_best_single_*
     AURA_unclipped              same models, d and x NOT clipped before the conformal step
     AURA_best_single_unclipped
     EV2_k[_unclipped]           each evidence k in r,c,d,x alone, two-stage (A then B)
     EV1_k[_unclipped]           each evidence k as a plain detector (one stage, ref B and A u B)
  Baselines (raw, unclipped scores; configured by exp1_extended_baselines / official_baselines):
     LUNAR, AE, IFOREST, ECOD by default; ECOD_JOINT, KNN, DIF, DAGMM, DEEPSVDD on request (--methods)
     (ECOD_JOINT = ECOD with validation and test rows scored in one call; see exp8_common.make_baseline)

Alarm rules for every score
     S        exact Macro-F1 threshold on the whole validation window (release rule)
     C, B     p(x) = (1 + #{b in B : s(b) >= s(x)}) / (|B| + 1) <= alpha      (AURA's final reference)
     C, AB    the same against A u B = V_cal (all benign calibration flows; same label budget)

Outputs in --results_dir (default results_v2\aura_v6)
     conformal_baselines_per_seed<tag>.csv      one row per setting/seed/method/rule/ref/alpha
     conformal_baselines_per_seed<tag>_done.tsv resume log (do not edit)
     aura_released_variants_per_seed<tag>.csv   core.evaluate_variants on the release signals; same
                                                columns as results_v2\aura_v5\standard_per_seed.csv
     aura_unclipped_variants_per_seed<tag>.csv  the same function on the unclipped signals
     per_seed\<setting>_seed<k>_AURA.npz, _<METHOD>.npz, _selection.json
     verify_report<tag>.csv                     when --verify_against is given
     run_config<tag>.json, exp8_failures.log

The run is resumable: start the same command again and finished (dataset, seed, method)
groups are skipped. Rows are appended and flushed after every group.

Usage (project root, Windows)
  py exp8_conformal_baselines.py --n_seeds 1 --datasets TON-IoT --quick                       (5-minute dry run)
  python exp8_conformal_baselines.py --data_root ~/Yazan/datasets --out_root ~/Yazan/aura_runs ...   (Linux)
  py exp8_conformal_baselines.py --datasets TON-IoT,Edge-IIoT,CICIoT2023 --n_seeds 10 ^
     --verify_against results_v2\aura_v5\standard_per_seed.csv
  py exp8_conformal_baselines.py --datasets CICIDS2017 --n_seeds 10 --methods LUNAR,IFOREST,ECOD ^
     --verify_against results_v2\aura_v5\standard_per_seed.csv
"""
import exp8_common as c8   # must be first: applies --threads before NumPy is imported

import os
import sys
import json
import time
import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.data_preprocessing import run_preprocessing
import aura_v5_core as core
import exp7_aura_v5 as exp7

from pathlib import Path

DATASET_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
VERIFY_VARIANTS = ["V2_conf_S", "V2_conf_C05", "V2_conf_C01", "V2_best_single_S", "V2_best_single_C05", "V0_B3", "V1_comp"]
VERIFY_METRICS = ["macro_f1", "recall", "precision", "roc_auc", "pr_auc", "benign_fpr", "alarm_rate"]
RELEASE_COLUMNS = ["variant", "space", "test", "seed", "w_r", "w_c", "w_d", "w_x", "macro_f1", "recall", "precision",
                   "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr", "detection_error", "alarm_rate",
                   "benign_fpr", "oracle_macro_f1", "setting", "method", "discovery", "raw_discovery", "k_clusters",
                   "val_J", "alpha", "best_single"]


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6, experiment 1: every detector under the same conformal rule",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datasets", type=str, default=None,
                   help="comma-separated subset of the dataset names (default: all of TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017)")
    p.add_argument("--data_root", type=str, default="data",
                   help="folder holding one sub-folder per dataset (TON-IoT, Edge-IIoT, CICIOT2023, CICI20; see exp8_common.DATA_DIR_CANDIDATES)")
    p.add_argument("--out_root", type=str, default="results_v2",
                   help="results go to <out_root>/aura_v6 and models to <out_root>/models_v6 unless --results_dir / --models_dir are given")
    p.add_argument("--data_path", type=str, default=None,
                   help="comma-separated dataset paths (overrides --data_root); pair with --dataset_name")
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--seeds", type=str, default=None, help="explicit comma-separated seed list (overrides --n_seeds)")
    p.add_argument("--methods", type=str, default="LUNAR,AE,IFOREST,ECOD",
                   help="baselines: any of " + ",".join(c8.BASELINES) + " ('' or 'none' for none)")
    p.add_argument("--alphas", type=str, default="0.05,0.01", help="e.g. 0.10,0.05,0.02,0.01")
    p.add_argument("--no_aura", action="store_true", help="baselines only (no AURA fit)")
    p.add_argument("--no_unclipped_variants", action="store_true",
                   help="skip the full release-format variant set on the unclipped signals (saves one weight-search pass per seed)")
    p.add_argument("--no_ablation", action="store_true",
                   help="pass-through to core.evaluate_variants (then V2_best_single is not in the release-format files)")
    p.add_argument("--no_one_stage", action="store_true", help="skip the EV1_* rows")
    p.add_argument("--no_dumps", action="store_true", help="do not write the per-seed npz files")
    p.add_argument("--no_global_seed", action="store_true", help="do not seed NumPy's global generator per seed (see exp8_common.seed_everything)")
    p.add_argument("--verify_against", type=str, default=None,
                   help="released standard_per_seed.csv; prints the max absolute difference of the release-pipeline rows")
    p.add_argument("--quick", action="store_true",
                   help="dry run: 20,000 rows, 3 epochs, results written to <results_dir>_quick")
    p.add_argument("--max_rows", type=int, default=None, help="stratified row subsample of the splits (testing only)")
    p.add_argument("--threads", type=int, default=None, help="cap BLAS / torch threads")
    p.add_argument("--tag", type=str, default="", help="suffix of the output file names, e.g. _ae for a second window")
    p.add_argument("--selfcheck_rows", type=int, default=2000)
    # AURA settings: identical names and defaults to exp7_aura_v5.py
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--fit_scope", default="all", choices=["all", "train"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    c8.add_baseline_args(p)
    p.add_argument("--models_dir", type=str, default=None, help="default <out_root>/models_v6")
    p.add_argument("--results_dir", type=str, default=None, help="default <out_root>/aura_v6")
    a = p.parse_args()
    a.results_dir = str(Path(a.results_dir).expanduser()) if a.results_dir else str(Path(a.out_root).expanduser() / "aura_v6")
    a.models_dir = str(Path(a.models_dir).expanduser()) if a.models_dir else str(Path(a.out_root).expanduser() / "models_v6")
    if a.verify_against:
        a.verify_against = str(Path(a.verify_against).expanduser())

    a.method_list = [] if a.methods.strip().lower() in ("", "none") else c8.normalise_methods(a.methods)
    a.alpha_list = c8.parse_alphas(a.alphas)
    a.seed_list = [int(s) for s in a.seeds.split(",") if s.strip()] if a.seeds else list(range(a.n_seeds))
    if a.data_path:
        paths = [x.strip() for x in a.data_path.split(",") if x.strip()]
        names = [x.strip() for x in a.dataset_name.split(",")] if a.dataset_name else \
            [os.path.splitext(os.path.basename(p_.rstrip("/\\")))[0] for p_ in paths]
        if len(names) != len(paths):
            raise SystemExit("--dataset_name must have as many entries as --data_path")
        ds = {n: str(Path(p_).expanduser()) for n, p_ in zip(names, paths)}
    else:
        ds = {}
        for n in DATASET_ORDER:
            r = c8.resolve_dataset_dir(a.data_root, n)
            ds[n] = str(r) if r is not None else str(Path(a.data_root).expanduser() / c8.DATA_DIR_CANDIDATES[n][0])
    if a.datasets:
        want = [x.strip() for x in a.datasets.split(",") if x.strip()]
        low = {k.lower(): k for k in ds}
        miss = [w for w in want if w.lower() not in low]
        if miss:
            raise SystemExit(f"--datasets: unknown {miss}; available: {list(ds)}")
        ds = {low[w.lower()]: ds[low[w.lower()]] for w in want}
    a.dataset_map = ds
    if a.quick:
        a.max_rows = a.max_rows or 20000
        a.epochs = min(a.epochs, 3)
        a.deep_epochs = min(a.deep_epochs, 3)
        a.dagmm_epochs = min(a.dagmm_epochs, 3)
        a.results_dir = str(Path(a.results_dir)) + "_quick"
        a.models_dir = str(Path(a.models_dir)) + "_quick"
    a.reduced = bool(a.quick or a.max_rows)
    return a


# ----------------------------------------------------------------------------
def subsample_splits(splits, max_rows, seed=42, min_benign=80):
    """Testing only: stratified row subsample of every split, about max_rows rows in total."""
    n_tot = (len(splits["X_val"]) + len(splits["X_test"])) / 0.4
    frac = min(1.0, max_rows / max(n_tot, 1.0))
    if frac >= 1.0:
        return splits
    rng = np.random.default_rng(seed)
    out = dict(splits)
    n_ae = max(200, int(round(frac * len(splits["X_ae_train"]))))
    idx = np.sort(rng.choice(len(splits["X_ae_train"]), size=min(n_ae, len(splits["X_ae_train"])), replace=False))
    out["X_ae_train"] = splits["X_ae_train"][idx]
    if "y_ae_train" in splits:
        out["y_ae_train"] = np.asarray(splits["y_ae_train"])[idx]
    for part in ("val", "test"):
        y = np.asarray(splits[f"y_{part}"])
        keep = []
        for cls in (0, 1):
            ii = np.where(y == cls)[0]
            k = int(round(frac * len(ii)))
            k = min(len(ii), max(k, min_benign if cls == 0 else 20))
            keep.append(rng.choice(ii, size=k, replace=False))
        keep = np.sort(np.concatenate(keep))
        out[f"X_{part}"] = splits[f"X_{part}"][keep]
        out[f"y_{part}"] = y[keep]
    print(f"[exp8] SUBSAMPLE (testing only): AE-train {len(out['X_ae_train'])} | val {len(out['X_val'])} | test {len(out['X_test'])}")
    return out


def decorate_release_rows(rows, tag, disc, km):
    """Same extra columns as exp7_aura_v5.run_setting adds."""
    for r in rows:
        r["setting"] = tag; r["method"] = "AURA"; r["discovery"] = disc["method"]; r["raw_discovery"] = disc["raw_method"]
        r["k_clusters"] = int(km.n_clusters)
    return rows


def crosscheck_lean_vs_core(lean_rows, core_rows, suffix):
    """The lean rows are built from the core's own functions, so for the variants both produce
    the numbers must be identical. Returns the max absolute difference (nan if nothing to compare)."""
    cmap = {(r["variant"], r["test"]): r for r in core_rows}
    pairs = {("AURA" + suffix, "S"): "V2_conf_S", ("AURA_best_single" + suffix, "S"): "V2_best_single_S"}
    for a_ in core.ALPHAS:
        pairs[("AURA" + suffix, f"C{a_}")] = "V2_conf_" + c8.alpha_tag(a_)
        pairs[("AURA_best_single" + suffix, f"C{a_}")] = "V2_best_single_" + c8.alpha_tag(a_)
    worst, n = 0.0, 0
    for r in lean_rows:
        key = (r["method"], "S" if r["rule"] == "S" else f"C{r['alpha']}")
        if key not in pairs or (pairs[key], r["test"]) not in cmap:
            continue
        ref = cmap[(pairs[key], r["test"])]
        for m in ("macro_f1", "recall", "precision", "roc_auc", "pr_auc", "benign_fpr", "alarm_rate"):
            a, b = float(r[m]), float(ref[m])
            if np.isnan(a) and np.isnan(b):
                continue
            worst = max(worst, abs(a - b)); n += 1
    return worst if n else float("nan")


# ----------------------------------------------------------------------------
def run_aura_group(dname, seed, splits, idx, args, out, mdir, paths):
    sel_idx, cal_idx, ia, ib = idx
    X_ae, X_val, X_test = splits["X_ae_train"], splits["X_val"], splits["X_test"]
    y_val, y_test = np.asarray(splits["y_val"]).astype(int), np.asarray(splits["y_test"]).astype(int)
    if not args.no_global_seed:
        c8.seed_everything(seed)
    t0 = time.time()
    model, device, km, disc = exp7.fit_representation(X_ae, X_val[sel_idx], y_val[sel_idx], args, seed, mdir)
    fit_s = time.time() - t0
    ok, dmax = c8.selfcheck_signals(model, device, km, disc, X_val, n_rows=args.selfcheck_rows, seed=seed)
    print(f"[exp8] {dname} seed {seed}: signal self-check against core.raw_signals on {min(args.selfcheck_rows, len(X_val))} "
          f"rows: max|diff| = {dmax:.3e} -> {'OK' if ok else 'MISMATCH'}")
    t1 = time.time()
    val_c, val_u, nb_v = c8.signals_both(model, device, km, disc, X_val)
    test_c, test_u, nb_t = c8.signals_both(model, device, km, disc, X_test)
    if not ok:   # never expected; keep the release numbers exact anyway
        print("[exp8] WARNING: falling back to core.raw_signals for the release (clipped) signals of this seed.")
        val_c = core.raw_signals(model, device, km, disc, X_val)
        test_c = core.raw_signals(model, device, km, disc, X_test)
    score_s = time.time() - t1
    clip_frac = {k: {"val_at_1": float(np.mean(val_c[k] >= 1.0)), "test_at_1": float(np.mean(test_c[k] >= 1.0)),
                     "val_at_0": float(np.mean(val_c[k] <= 0.0)), "B_at_1": int(np.sum(val_c[k][ib] >= 1.0)),
                     "A_at_1": int(np.sum(val_c[k][ia] >= 1.0)), "B_at_0": int(np.sum(val_c[k][ib] <= 0.0)),
                     "A_at_0": int(np.sum(val_c[k][ia] <= 0.0))} for k in ("d", "x")}
    print(f"[exp8] {dname} seed {seed}: discovery={disc['method']} raw={disc['raw_method']} K={km.n_clusters} | "
          f"flows at the clip value 1.0 -> d: A {clip_frac['d']['A_at_1']}/{len(ia)}, B {clip_frac['d']['B_at_1']}/{len(ib)}, "
          f"test {clip_frac['d']['test_at_1']:.3f} | x: A {clip_frac['x']['A_at_1']}/{len(ia)}, B {clip_frac['x']['B_at_1']}/{len(ib)}, "
          f"test {clip_frac['x']['test_at_1']:.3f}")

    # (1) the release's own evaluation on the release signals -> comparable with standard_per_seed.csv
    t2 = time.time()
    rel_rows, rel_info = core.evaluate_variants(val_c, y_val, {"test": (test_c, y_test)}, seed, recal=None,
                                                with_ablation=not args.no_ablation, cal_idx=cal_idx)
    decorate_release_rows(rel_rows, dname, disc, km)
    c8.upsert_rows(paths["released"], [{k: r.get(k, np.nan) for k in RELEASE_COLUMNS} for r in rel_rows], ["setting", "seed"])
    unc_info = None
    if not args.no_unclipped_variants:
        unc_rows, unc_info = core.evaluate_variants(val_u, y_val, {"test": (test_u, y_test)}, seed, recal=None,
                                                    with_ablation=not args.no_ablation, cal_idx=cal_idx)
        decorate_release_rows(unc_rows, dname, disc, km)
        c8.upsert_rows(paths["unclipped"], [{k: r.get(k, np.nan) for k in RELEASE_COLUMNS} for r in unc_rows], ["setting", "seed"])
    eval_s = time.time() - t2

    # (2) the uniform rows (extra alphas, tie statistics, single evidences) for both signal sets
    extra = {"discovery": disc["method"], "raw_discovery": disc["raw_method"], "k_clusters": int(km.n_clusters),
             "fit_s": fit_s, "score_s": score_s, "device": str(device), "fit_scope": args.fit_scope,
             "quick": int(args.reduced)}
    rows_c, info_c, dump_c = c8.aura_conformal_rows(dname, seed, val_c, y_val, {"test": (test_c, y_test)}, sel_idx, cal_idx,
                                                    ia, ib, args.alpha_list, "clipped",
                                                    extra={**extra, "n_nonfinite": 0}, one_stage=not args.no_one_stage)
    rows_u, info_u, dump_u = c8.aura_conformal_rows(dname, seed, val_u, y_val, {"test": (test_u, y_test)}, sel_idx, cal_idx,
                                                    ia, ib, args.alpha_list, "unclipped",
                                                    extra={**extra, "n_nonfinite": int(nb_v + nb_t)}, one_stage=not args.no_one_stage)
    x1 = crosscheck_lean_vs_core(rows_c, rel_rows, "")
    msg = f"[exp8] {dname} seed {seed}: cross-check uniform rows vs core.evaluate_variants: clipped max|diff| = {x1:.2e}"
    if unc_info is not None:
        x2 = crosscheck_lean_vs_core(rows_u, unc_rows, "_unclipped")
        msg += f", unclipped {x2:.2e}"
    print(msg + ("" if not (x1 > 1e-9) else "   <-- NOT IDENTICAL, tell the author of the bundle"))

    if not args.no_dumps:
        stem = os.path.join(args.results_dir, "per_seed", dname.replace("/", "_").replace(" ", "_") + f"_seed{seed}")
        arr = {"y": dump_c["test"]["y"]}
        for d_ in (dump_c["test"], dump_u["test"]):
            arr.update({k: v for k, v in d_.items() if k != "y"})
        c8.save_npz(stem + "_AURA.npz", arr)
        c8.write_json(stem + "_selection.json", {
            "setting": dname, "seed": seed, "discovery": disc["method"], "raw_discovery": disc["raw_method"],
            "k_clusters": int(km.n_clusters), "n_sel": int(len(sel_idx)), "n_cal": int(len(cal_idx)),
            "n_ref_A": int(len(ia)), "n_ref_B": int(len(ib)),
            "released": {"invert": info_c["inv"], "w": info_c["w"], "val_J": info_c["val_J"], "best_single": info_c["best_single"],
                         "ties_at_max_A": info_c["ties_at_max_A"], "core_w2": rel_info["w2"], "core_invert": rel_info["inv"]},
            "unclipped": {"invert": info_u["inv"], "w": info_u["w"], "val_J": info_u["val_J"], "best_single": info_u["best_single"],
                          "ties_at_max_A": info_u["ties_at_max_A"]},
            "clip_saturation": clip_frac, "n_nonfinite_unclipped": int(nb_v + nb_t),
            "signal_selfcheck_maxdiff": dmax, "fit_s": fit_s, "score_s": score_s, "eval_s": eval_s,
            "raw_search": disc.get("raw_search_log"), "discovery_search": disc.get("search_log")})
    out.append(dname, seed, "AURA", rows_c + rows_u)
    for r in rows_c + rows_u:
        if r["rule"] == "C" and r["ref"] == "B" and abs(r["alpha"] - 0.05) < 1e-12 and r["method"].startswith("AURA"):
            print(f"      {r['method']:28s} C05/B  MacroF1={r['macro_f1']:.4f} recall={r['recall']:.4f} benignFPR={r['benign_fpr']:.4f} "
                  f"alarm={r['alarm_rate']:.4f} ties@max(B)={int(r['n_ties_at_max'])}/{int(r['n_ref'])} p_min={r['p_min_test']:.4f}")
    print(f"[exp8] {dname} seed {seed}: AURA group done (fit {c8.fmt_secs(fit_s)}, scoring {c8.fmt_secs(score_s)}, "
          f"release-format evaluation {c8.fmt_secs(eval_s)})")
    del model, km, disc
    c8.free_memory()


def run_baseline_group(name, dname, seed, splits, idx, args, out):
    sel_idx, cal_idx, ia, ib = idx
    X_ae, X_val, X_test = splits["X_ae_train"], splits["X_val"], splits["X_test"]
    y_val, y_test = np.asarray(splits["y_val"]).astype(int), np.asarray(splits["y_test"]).astype(int)
    if not args.no_global_seed:
        c8.seed_everything(seed)
    t0 = time.time()
    det, source = c8.make_baseline(name, args, seed)
    det.fit(X_ae)
    fit_s = time.time() - t0
    t1 = time.time()
    if getattr(det, "joint", False):     # one score function for calibration and test rows (ECOD_JOINT)
        s_all = det.score(np.vstack([X_val, X_test]))
        s_val, s_test = s_all[:len(X_val)], s_all[len(X_val):]
    else:
        s_val, s_test = det.score(X_val), det.score(X_test)
    score_s = time.time() - t1
    extra = {"fit_s": fit_s, "score_s": score_s, "device": c8.device_name(), "fit_scope": args.fit_scope,
             "quick": int(args.reduced)}
    rows, dumps = c8.single_score_rules(dname, seed, name, name, "baseline", "raw", s_val, y_val,
                                        {"test": (s_test, y_test)}, sel_idx, cal_idx, ia, ib, args.alpha_list, extra=extra)
    # cross-check with the release's own baseline rule (S threshold; conformal rule against V_cal = A u B)
    try:
        ref_rows = core.baseline_rules(name, c8.sanitize(s_val)[0], y_val, {"test": (c8.sanitize(s_test)[0], y_test)}, seed, cal_idx=cal_idx)
        rmap = {r["variant"]: r for r in ref_rows}
        worst = 0.0
        for r in rows:
            v = f"{name}_S" if r["rule"] == "S" else (f"{name}_{c8.alpha_tag(r['alpha'])}" if r["ref"] == "AB" else None)
            if v in rmap:
                worst = max(worst, abs(float(r["macro_f1"]) - float(rmap[v]["macro_f1"])),
                            abs(float(r["benign_fpr"]) - float(rmap[v]["benign_fpr"])))
        flag = "" if worst <= 1e-9 else "   <-- NOT IDENTICAL, tell the author of the bundle"
        print(f"[exp8] {dname} seed {seed}: {name} cross-check vs core.baseline_rules (S and C/AB): max|diff| = {worst:.2e}{flag}")
    except Exception as ex:
        print(f"[exp8] {dname} seed {seed}: {name} cross-check skipped ({type(ex).__name__}: {ex})")
    if not args.no_dumps:
        stem = os.path.join(args.results_dir, "per_seed", dname.replace("/", "_").replace(" ", "_") + f"_seed{seed}")
        c8.save_npz(stem + f"_{name}.npz", dumps["test"])
    out.append(dname, seed, name, rows)
    for r in rows:
        if r["rule"] == "S" or (r["rule"] == "C" and abs(r["alpha"] - 0.05) < 1e-12):
            lab = "S      " if r["rule"] == "S" else f"C05/{r['ref']:2s} "
            print(f"      {name:10s} {lab} MacroF1={r['macro_f1']:.4f} ROC={r['roc_auc']:.4f} recall={r['recall']:.4f} "
                  f"benignFPR={r['benign_fpr']:.4f}" + ("" if r["rule"] == "S" else f" ties@max={int(r['n_ties_at_max'])}/{int(r['n_ref'])}"))
    print(f"[exp8] {dname} seed {seed}: {name} done (fit {c8.fmt_secs(fit_s)}, scoring {c8.fmt_secs(score_s)}; {source})")
    del det
    c8.free_memory()


# ----------------------------------------------------------------------------
def verify(args, paths, main_df):
    """Max absolute difference between the release-pipeline rows of THIS run and the released CSV."""
    ref_path = args.verify_against
    if not os.path.exists(ref_path):
        print(f"\n[verify] {ref_path} not found -- verification skipped.")
        return
    ref = pd.read_csv(ref_path)
    ref = ref[ref.test == "test"]
    rep = []
    print("\n" + "=" * 100 + f"\nVERIFICATION against {ref_path}\n" + "=" * 100)
    if args.reduced:
        print("NOTE: this is a --quick / --max_rows run on a row subsample with few epochs: differences are EXPECTED "
              "to be large here.\n      The check is only meaningful for a full run.")
    if os.path.exists(paths["released"]):
        mine = pd.read_csv(paths["released"])
        mine = mine[mine.test == "test"]
        for (ds, seed), g in mine.groupby(["setting", "seed"]):
            r0 = ref[(ref.setting == ds) & (ref.seed == seed) & (ref.method == "AURA")]
            if not len(r0):
                continue
            a0, b0 = g.iloc[0], r0.iloc[0]
            same_sel = (str(a0.discovery) == str(b0.discovery)) and (str(a0.raw_discovery) == str(b0.raw_discovery)) \
                and int(a0.k_clusters) == int(b0.k_clusters)
            for v in VERIFY_VARIANTS:
                a, b = g[g.variant == v], r0[r0.variant == v]
                if not len(a) or not len(b):
                    continue
                a, b = a.iloc[0], b.iloc[0]
                same_w = all(abs(float(a[w]) - float(b[w])) < 1e-9 for w in ("w_r", "w_c", "w_d", "w_x"))
                rec = {"setting": ds, "seed": int(seed), "variant": v, "same_selection": bool(same_sel), "same_weights": bool(same_w),
                       "discovery_run": a.discovery, "discovery_ref": b.discovery, "raw_run": a.raw_discovery, "raw_ref": b.raw_discovery}
                for m in VERIFY_METRICS:
                    rec[f"{m}_run"], rec[f"{m}_ref"], rec[f"absdiff_{m}"] = float(a[m]), float(b[m]), abs(float(a[m]) - float(b[m]))
                rep.append(rec)
    # ECOD is deterministic and independent of the AURA fit: its S / C05 / C01 rows (ref A u B) must match exactly
    if len(main_df):
        e = main_df[(main_df.method == "ECOD") & (main_df.test == "test")]
        for _, r in e.iterrows():
            v = "ECOD_S" if r["rule"] == "S" else (f"ECOD_{c8.alpha_tag(r['alpha'])}" if r["ref"] == "AB" else None)
            if v is None:
                continue
            b = ref[(ref.setting == r["setting"]) & (ref.seed == r["seed"]) & (ref.variant == v)]
            if not len(b):
                continue
            b = b.iloc[0]
            rec = {"setting": r["setting"], "seed": int(r["seed"]), "variant": v, "same_selection": True, "same_weights": True}
            for m in VERIFY_METRICS:
                rec[f"{m}_run"], rec[f"{m}_ref"], rec[f"absdiff_{m}"] = float(r[m]), float(b[m]), abs(float(r[m]) - float(b[m]))
            rep.append(rec)
    if not rep:
        print("[verify] no (dataset, seed, variant) in common with the reference file.")
        return
    R = pd.DataFrame(rep)
    R.to_csv(paths["verify"], index=False)
    dcols = [f"absdiff_{m}" for m in VERIFY_METRICS]
    R["max_absdiff"] = R[dcols].max(axis=1)
    for ds, g in R.groupby("setting", sort=False):
        print(f"\n{ds}")
        key = g[g.variant.isin(["V2_conf_S", "V2_conf_C05", "V2_best_single_C05"])]
        if len(key):
            per_seed = key.groupby("seed").agg(max_absdiff=("max_absdiff", "max"), same_selection=("same_selection", "min"),
                                               same_weights=("same_weights", "min"))
            for s, r in per_seed.iterrows():
                print(f"   seed {int(s)}: max|diff| over V2_conf_S / V2_conf_C05 / V2_best_single_C05 = {r.max_absdiff:.6f}   "
                      f"same detectors+K: {bool(r.same_selection)}   same weights: {bool(r.same_weights)}")
        piv = g.groupby("variant")[["absdiff_macro_f1", "absdiff_recall", "absdiff_benign_fpr", "absdiff_roc_auc"]].max()
        print("   max |difference| per variant over the seeds of this run:")
        print("   " + piv.round(6).to_string().replace("\n", "\n   "))
    print(f"\nOVERALL max |difference| (AURA V2_conf_S / V2_conf_C05 / V2_best_single_C05, all metrics): "
          f"{R[R.variant.isin(['V2_conf_S', 'V2_conf_C05', 'V2_best_single_C05'])].max_absdiff.max():.6f}")
    if (R.variant.str.startswith("ECOD")).any():
        print(f"OVERALL max |difference| (ECOD_S / ECOD_C05 / ECOD_C01; must be ~0): {R[R.variant.str.startswith('ECOD')].max_absdiff.max():.2e}")
    print("Reading the numbers: the AE on GPU and PyOD's LUNAR (unseeded NumPy generator in the release) are not\n"
          "bit-reproducible, so AURA rows normally differ in the 3rd decimal; a seed with a different selected\n"
          "detector can differ more. ECOD has no randomness and must agree to ~1e-12.\n"
          f"Report written to {paths['verify']}")


def summarise(main_df, alphas):
    if not len(main_df):
        return
    d = main_df[main_df.test == "test"].copy()
    d["rule_id"] = np.where(d.rule == "S", "S", "C" + (d.alpha * 100).round().fillna(0).astype(int).astype(str).str.zfill(2) + "/" + d.ref.astype(str))
    keep = ~d.method.str.startswith("EV")
    print("\n" + "=" * 100 + "\nSUMMARY (mean over the seeds done so far; EV1_*/EV2_* single-evidence rows are in the CSV)\n" + "=" * 100)
    for ds, g in d[keep].groupby("setting", sort=False):
        print(f"\n{ds}  (seeds: {sorted(g.seed.unique().tolist())})")
        for metric in ("macro_f1", "recall", "benign_fpr"):
            piv = g.pivot_table(index="method", columns="rule_id", values=metric, aggfunc="mean")
            print(f"  {metric}")
            print("  " + piv.round(4).to_string().replace("\n", "\n  "))
        t = g[g.rule == "C"].groupby(["method", "ref"]).agg(n_ref=("n_ref", "mean"), ties_at_max=("n_ties_at_max", "mean"),
                                                          p_min_test=("p_min_test", "mean"))
        print("  reference size, ties at the reference maximum, smallest test p-value (means)")
        print("  " + t.round(4).to_string().replace("\n", "\n  "))


# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    tag = args.tag
    paths = {"main": os.path.join(args.results_dir, f"conformal_baselines_per_seed{tag}.csv"),
             "released": os.path.join(args.results_dir, f"aura_released_variants_per_seed{tag}.csv"),
             "unclipped": os.path.join(args.results_dir, f"aura_unclipped_variants_per_seed{tag}.csv"),
             "verify": os.path.join(args.results_dir, f"verify_report{tag}.csv"),
             "config": os.path.join(args.results_dir, f"run_config{tag}.json")}
    groups = ([] if args.no_aura else ["AURA"]) + args.method_list
    if not groups:
        raise SystemExit("Nothing to run: --no_aura and no --methods.")

    # ---- pre-flight: fail in the first seconds, not after hours
    miss = [f"{n}: {p}" for n, p in args.dataset_map.items() if not os.path.exists(p)]
    if miss:
        raise SystemExit("[exp8] dataset path(s) not found:\n   " + "\n   ".join(miss) +
                         f"\n   --data_root {args.data_root} holds: {c8.list_dir(args.data_root)}"
                         "\n   Pass --data_root, or --data_path/--dataset_name, or restrict --datasets.")
    errs = c8.preflight_baselines(args.method_list)
    if errs:
        raise SystemExit("[exp8] a requested baseline cannot be imported:\n   " + "\n   ".join(errs) +
                         "\n   Install the package or remove the method from --methods.")
    cfg = {k: v for k, v in vars(args).items() if k not in ("dataset_map",)}
    cfg.update({"datasets": args.dataset_map, "device": c8.device_name(), "torch": c8.torch.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    try:
        import pyod, sklearn
        cfg.update({"pyod": pyod.__version__, "sklearn": sklearn.__version__})
    except Exception:
        pass
    if os.path.exists(paths["config"]):
        try:
            with open(paths["config"], "r", encoding="utf-8") as f:
                old = json.load(f)
            diff = [k for k in ("epochs", "batch_size", "latent_dim", "fit_scope", "max_rows", "deep_epochs", "ae_contamination",
                                "max_train_lunar", "k_clusters", "alphas") if old.get(k) != cfg.get(k)]
            if diff:
                raise SystemExit(f"[exp8] {args.results_dir} already holds results produced with different settings "
                                 f"({', '.join(f'{k}: {old.get(k)} -> {cfg.get(k)}' for k in diff)}).\n"
                                 f"       Use another --results_dir or --tag, or delete the old files.")
        except (ValueError, OSError):
            pass
    c8.write_json(paths["config"], cfg)
    out = c8.ResumableCSV(paths["main"], c8.COLUMNS)
    print(f"[exp8] device={c8.device_name()} | datasets={list(args.dataset_map)} | seeds={args.seed_list} | groups={groups} | "
          f"alphas={args.alpha_list} | results -> {args.results_dir}")
    if args.reduced:
        print("[exp8] *** QUICK / SUBSAMPLED RUN: numbers are for checking the installation only ***")

    failures, t_start = [], time.time()
    for dname, dpath in args.dataset_map.items():
        todo = [(s, g) for s in args.seed_list for g in groups if not out.is_done(dname, s, g)]
        if not todo:
            print(f"\n[exp8] {dname}: every requested (seed, method) is already in {os.path.basename(paths['main'])} -- skipped.")
            continue
        print(f"\n{'=' * 100}\n[exp8] {dname} ({dpath}) -- {len(todo)} (seed, method) groups to run\n{'=' * 100}")
        mdir = os.path.join(args.models_dir, "standard", dname.replace(" ", "_"))
        try:
            splits, _ = run_preprocessing(data_path=dpath, artifacts_dir=mdir, results_dir=args.results_dir,
                                          ae_contamination=args.ae_contamination, fit_scope=args.fit_scope)
            if args.max_rows:
                splits = subsample_splits(splits, args.max_rows)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"{dname} preprocessing", ex))
            continue
        y_val = np.asarray(splits["y_val"]).astype(int)
        for seed in args.seed_list:
            seed_groups = [g for g in groups if not out.is_done(dname, seed, g)]
            if not seed_groups:
                print(f"[exp8] {dname} seed {seed}: already done -- skipped.")
                continue
            sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
            ia, ib = c8.ab_halves(cal_idx, seed)
            print(f"\n[exp8] {dname} seed {seed}: V_sel={len(sel_idx)} rows ({int(y_val[sel_idx].sum())} attacks), "
                  f"V_cal={len(cal_idx)} benign rows -> |A|={len(ia)}, |B|={len(ib)}; smallest p: "
                  f"B {1 / (len(ib) + 1):.5f}, AB {1 / (len(cal_idx) + 1):.5f}; to run: {seed_groups}")
            idx = (sel_idx, cal_idx, ia, ib)
            for g in seed_groups:
                try:
                    if g == "AURA":
                        run_aura_group(dname, seed, splits, idx, args, out, mdir, paths)
                    else:
                        run_baseline_group(g, dname, seed, splits, idx, args, out)
                except KeyboardInterrupt:
                    print("\n[exp8] interrupted -- finished groups are saved; run the same command again to continue.")
                    raise
                except Exception as ex:
                    failures.append(c8.log_failure(args.results_dir, f"{dname} seed {seed} {g}", ex))
                    c8.free_memory()
            print(f"[exp8] elapsed {c8.fmt_secs(time.time() - t_start)}")
        del splits
        c8.free_memory()

    main_df = out.read()
    summarise(main_df, args.alpha_list)
    if args.verify_against:
        try:
            verify(args, paths, main_df)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, "verification", ex))
    print(f"\n[exp8] total time {c8.fmt_secs(time.time() - t_start)}; rows in {paths['main']}: {len(main_df)}")
    if failures:
        print(f"\n[exp8] {len(failures)} group(s) FAILED and were NOT written (run the same command again to retry them):")
        for m in failures:
            print("   " + m)
        sys.exit(1)
    print("[exp8] all requested groups finished.")


if __name__ == "__main__":
    main()
