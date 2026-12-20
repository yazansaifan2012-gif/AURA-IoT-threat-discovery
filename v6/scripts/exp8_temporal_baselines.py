r"""
exp8_temporal_baselines.py  --  Experiment 2 of the v6 bundle
==============================================================
LUNAR (and IForest, ECOD, optionally AE, ...) in the day-ordered CICIDS2017 protocol of
`exp7_aura_v5.py temporal` (audit item M1).

Why a separate script: exp7's --baselines accepts only DIF, ECOD and DAGMM
(exp7_aura_v5.make_baseline raises ValueError for anything else, which run_setting catches and
prints as "baseline LUNAR failed"), and exp7 refits AURA before every baseline. This script
runs the baselines alone, with the SAME pieces exp7 uses:
    exp3_temporal_cicids2017.load_days / encode_split / stack      (same days, same encoder fit on Mon+Tue)
    aura_v5_core.sel_cal_split(y_wednesday, seed)                  (same V_sel / V_cal per seed)
    aura_v5_core.baseline_rules(...)                               (the function that produced the DAGMM and
                                                                    ECOD rows of temporal_per_seed.csv)
so every baseline gets  <NAME>_S                      Wednesday-validation threshold (exact Macro-F1 search)
                        <NAME>_C05 / _C01             conformal rule against the benign Wednesday flows of V_cal
                        <NAME>_C05_recal_unlabelled   label-free re-calibration on Thursday, tested on Friday
exactly as DAGMM and ECOD did. ECOD is deterministic, so with --verify_against its rows must
reproduce the ECOD rows of the released temporal_per_seed.csv to ~1e-12: that is the check that
the protocol here is the protocol of exp7.

Outputs in --results_dir (default results_v2\aura_v6)
    temporal_baselines_per_seed<tag>.csv        release format (variant, test, seed, alpha, metrics, setting, method)
    temporal_baselines_per_seed<tag>_done.tsv   resume log
    temporal_baselines_ext_per_seed<tag>.csv    uniform rows: S, C/B, C/AB at every --alphas, tie statistics
    per_seed\CICIDS2017-temporal_seed<k>_<METHOD>.npz

Usage (project root, Windows)
    py exp8_temporal_baselines.py --data_path data\CICIDS2017_days --n_seeds 1 --quick       (dry run, ~5 min)
    py exp8_temporal_baselines.py --data_path data\CICIDS2017_days --n_seeds 5 ^
       --verify_against results_v2\aura_v5\temporal_per_seed.csv
"""
import exp8_common as c8   # must be first: applies --threads before NumPy is imported

import os
import sys
import json
import time
import argparse
import warnings
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import aura_v5_core as core

SETTING = "CICIDS2017-temporal"
REL_COLUMNS = ["variant", "test", "seed", "alpha", "macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc",
               "pr_auc", "fpr_at_95_tpr", "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1",
               "setting", "method", "group", "fit_s", "score_s", "device", "quick"]
VERIFY_METRICS = ["macro_f1", "recall", "precision", "roc_auc", "pr_auc", "benign_fpr", "alarm_rate"]


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6, experiment 2: baselines in the day-ordered CICIDS2017 protocol",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", type=str, default="data", help="the per-day files are looked for in <data_root>/CICIDS2017_days")
    p.add_argument("--out_root", type=str, default="results_v2", help="results -> <out_root>/aura_v6 unless --results_dir is given")
    p.add_argument("--data_path", type=str, default=None, help="folder of the per-day CSVs (overrides --data_root)")
    p.add_argument("--mode", type=str, default="files", choices=["files", "timestamp"])
    p.add_argument("--train_days", type=str, default="monday,tuesday")
    p.add_argument("--cal_days", type=str, default="wednesday")
    p.add_argument("--test_days", type=str, default="thursday,friday")
    p.add_argument("--recal_days", type=str, default="thursday")
    p.add_argument("--sample_frac", type=float, default=None, help="uniform row subsample per file (testing only)")
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--seeds", type=str, default=None)
    p.add_argument("--methods", type=str, default="LUNAR,IFOREST,ECOD",
                   help="any of " + ",".join(c8.BASELINES) + " (AE costs about 30 min per seed here)")
    p.add_argument("--alphas", type=str, default="0.05,0.01", help="for the uniform (ext) rows; the release-format rows use 0.05 and 0.01")
    p.add_argument("--verify_against", type=str, default=None, help="released temporal_per_seed.csv (ECOD/DAGMM rows are compared)")
    p.add_argument("--quick", action="store_true", help="dry run: 3%% of the rows of every file, 3 epochs, results in <results_dir>_quick")
    p.add_argument("--no_dumps", action="store_true")
    p.add_argument("--no_global_seed", action="store_true")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--tag", type=str, default="")
    c8.add_baseline_args(p)
    p.add_argument("--models_dir", type=str, default=None, help="default <out_root>/models_v6")
    p.add_argument("--results_dir", type=str, default=None, help="default <out_root>/aura_v6")
    a = p.parse_args()
    a.results_dir = str(Path(a.results_dir).expanduser()) if a.results_dir else str(Path(a.out_root).expanduser() / "aura_v6")
    a.models_dir = str(Path(a.models_dir).expanduser()) if a.models_dir else str(Path(a.out_root).expanduser() / "models_v6")
    if a.data_path:
        a.data_path = str(Path(a.data_path).expanduser())
    else:
        r = c8.resolve_dataset_dir(a.data_root, "CICIDS2017_days")
        a.data_path = str(r) if r is not None else str(Path(a.data_root).expanduser() / "CICIDS2017_days")
    if a.verify_against:
        a.verify_against = str(Path(a.verify_against).expanduser())
    a.method_list = c8.normalise_methods(a.methods)
    if "ECOD_JOINT" in a.method_list:
        raise SystemExit("ECOD_JOINT is not defined for the day-ordered protocol (it would score Thursday together with Friday).")
    a.alpha_list = c8.parse_alphas(a.alphas)
    a.seed_list = [int(s) for s in a.seeds.split(",") if s.strip()] if a.seeds else list(range(a.n_seeds))
    if a.quick:
        a.sample_frac = a.sample_frac or 0.03
        a.deep_epochs = min(a.deep_epochs, 3)
        a.dagmm_epochs = min(a.dagmm_epochs, 3)
        a.results_dir = str(Path(a.results_dir)) + "_quick"
        a.models_dir = str(Path(a.models_dir)) + "_quick"
    a.reduced = bool(a.quick or a.sample_frac)
    return a


def verify(args, rel_df, path_out):
    ref_path = args.verify_against
    if not os.path.exists(ref_path):
        print(f"\n[verify] {ref_path} not found -- verification skipped.")
        return
    ref = pd.read_csv(ref_path)
    rep = []
    for _, r in rel_df.iterrows():
        b = ref[(ref.method == r["method"]) & (ref.variant == r["variant"]) & (ref.test == r["test"]) & (ref.seed == r["seed"])]
        if not len(b):
            continue
        b = b.iloc[0]
        rec = {"method": r["method"], "variant": r["variant"], "test": r["test"], "seed": int(r["seed"])}
        for m in VERIFY_METRICS:
            rec[f"{m}_run"], rec[f"{m}_ref"], rec[f"absdiff_{m}"] = float(r[m]), float(b[m]), abs(float(r[m]) - float(b[m]))
        rep.append(rec)
    print("\n" + "=" * 100 + f"\nVERIFICATION against {ref_path}\n" + "=" * 100)
    if args.reduced:
        print("NOTE: --quick / --sample_frac run on a row subsample: differences are EXPECTED here; the check is only "
              "meaningful for a full run.")
    if not rep:
        print("[verify] no baseline of this run is in the reference file (ECOD and DAGMM are; add ECOD to --methods).")
        return
    R = pd.DataFrame(rep)
    R["max_absdiff"] = R[[f"absdiff_{m}" for m in VERIFY_METRICS]].max(axis=1)
    R.to_csv(path_out, index=False)
    print(R.groupby(["method", "variant"])[["absdiff_macro_f1", "absdiff_recall", "absdiff_benign_fpr", "absdiff_roc_auc"]].max().round(8).to_string())
    for m, g in R.groupby("method"):
        note = "must be ~0 (deterministic)" if m == "ECOD" else "stochastic training: small differences expected"
        print(f"OVERALL max |difference| {m}: {g.max_absdiff.max():.3e}   ({note})")
    print(f"Report written to {path_out}")


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    tag = args.tag
    p_rel = os.path.join(args.results_dir, f"temporal_baselines_per_seed{tag}.csv")
    p_ext = os.path.join(args.results_dir, f"temporal_baselines_ext_per_seed{tag}.csv")
    p_cfg = os.path.join(args.results_dir, f"run_config_temporal{tag}.json")
    p_ver = os.path.join(args.results_dir, f"verify_report_temporal{tag}.csv")

    # ---- pre-flight
    if not os.path.exists(args.data_path):
        raise SystemExit(f"[exp8] per-day folder not found: {args.data_path}\n"
                         f"       --data_root {args.data_root} holds: {c8.list_dir(args.data_root)}\n"
                         f"       Pass --data_root or --data_path.")
    errs = c8.preflight_baselines(args.method_list)
    if errs:
        raise SystemExit("[exp8] a requested baseline cannot be imported:\n   " + "\n   ".join(errs))
    cfg = dict(vars(args)); cfg.update({"device": c8.device_name(), "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    if os.path.exists(p_cfg):
        try:
            with open(p_cfg, "r", encoding="utf-8") as f:
                old = json.load(f)
            diff = [k for k in ("sample_frac", "deep_epochs", "max_train_lunar", "train_days", "cal_days", "test_days",
                                "recal_days", "alphas", "mode") if old.get(k) != cfg.get(k)]
            if diff:
                raise SystemExit(f"[exp8] {args.results_dir} already holds temporal results produced with different settings "
                                 f"({', '.join(f'{k}: {old.get(k)} -> {cfg.get(k)}' for k in diff)}).\n"
                                 f"       Use another --results_dir or --tag, or delete the old files.")
        except (ValueError, OSError):
            pass
    c8.write_json(p_cfg, cfg)
    out = c8.ResumableCSV(p_rel, REL_COLUMNS)
    todo = [(s, m) for s in args.seed_list for m in args.method_list if not out.is_done(SETTING, s, m)]
    print(f"[exp8] device={c8.device_name()} | seeds={args.seed_list} | methods={args.method_list} | results -> {args.results_dir}")
    if args.reduced:
        print("[exp8] *** QUICK / SUBSAMPLED RUN: numbers are for checking the installation only ***")
    failures, t_start = [], time.time()

    if todo:
        # ---- data: the same calls as exp7_aura_v5.main_temporal
        sys.path.insert(0, os.getcwd())
        import exp3_temporal_cicids2017 as tmod
        days = lambda s: [d.strip().lower() for d in s.split(",") if d.strip()]
        ns = SimpleNamespace(data_path=args.data_path, mode=args.mode, sample_frac=args.sample_frac,
                             train_days=days(args.train_days), cal_days=days(args.cal_days),
                             test_days=days(args.test_days), recal_days=days(args.recal_days))
        for d in ns.train_days + ns.cal_days + ns.test_days + ns.recal_days:
            if d not in tmod.DAYS:
                raise SystemExit(f"Unknown day {d!r}; use {tmod.DAYS}")
        frames = tmod.load_days(ns)
        need = [d for d in ns.train_days + ns.cal_days + ns.test_days if d not in frames]
        if need:
            raise SystemExit(f"[exp8] no rows for day(s) {sorted(set(need))}; days found: {sorted(frames)}. "
                             f"The file names must contain the weekday (see DATASET_FILES.md).")
        fams = tmod.family_table(frames)
        print("[exp8] label families per day:", {d: list(v)[:8] for d, v in fams.items()})
        mdir = os.path.join(args.models_dir, "temporal"); os.makedirs(mdir, exist_ok=True)
        X_ae, enc = tmod.encode_split(frames, ns, mdir)
        del frames
        c8.free_memory()
        X_cal, y_cal = tmod.stack(enc, ns.cal_days)
        y_cal = np.asarray(y_cal).astype(int)
        tests_X = {d: enc[d] for d in ns.test_days if d in enc}
        later = [d for d in ns.test_days if d in enc and tmod.DAYS.index(d) > max(tmod.DAYS.index(x) for x in ns.recal_days)] \
            if ns.recal_days else []
        recal_X = tmod.stack(enc, ns.recal_days)[0] if ns.recal_days and later else None
        print(f"[exp8] AE-train normals {len(X_ae)} | calibration window {len(X_cal)} rows ({int(y_cal.sum())} attacks) | "
              + " | ".join(f"{d} {len(v[1])} rows ({int(np.asarray(v[1]).sum())} attacks)" for d, v in tests_X.items())
              + f" | re-calibration on {ns.recal_days} -> tested on {later}")
        if len(set(y_cal.tolist())) < 2:
            raise SystemExit("[exp8] the calibration window holds one class only; the threshold rule needs both.")

        for seed in args.seed_list:
            methods = [m for m in args.method_list if not out.is_done(SETTING, seed, m)]
            if not methods:
                print(f"[exp8] seed {seed}: already done -- skipped.")
                continue
            sel_idx, cal_idx = core.sel_cal_split(y_cal, seed)
            ia, ib = c8.ab_halves(cal_idx, seed)
            print(f"\n[exp8] {SETTING} seed {seed}: V_sel={len(sel_idx)} rows ({int(y_cal[sel_idx].sum())} attacks), "
                  f"V_cal={len(cal_idx)} benign rows (|A|={len(ia)}, |B|={len(ib)}); to run: {methods}")
            for name in methods:
                try:
                    if not args.no_global_seed:
                        c8.seed_everything(seed)
                    t0 = time.time()
                    det, source = c8.make_baseline(name, args, seed)
                    det.fit(X_ae)
                    fit_s = time.time() - t0
                    t1 = time.time()
                    s_val, _ = c8.sanitize(det.score(X_cal))
                    b_tests = {t: (c8.sanitize(det.score(X))[0], np.asarray(y).astype(int)) for t, (X, y) in tests_X.items()}
                    b_recal = (c8.sanitize(det.score(recal_X))[0], {t: b_tests[t] for t in later}) if recal_X is not None else None
                    score_s = time.time() - t1
                    # (1) the release's own rule function: same rows as DAGMM / ECOD in temporal_per_seed.csv
                    brows = core.baseline_rules(name, s_val, y_cal, b_tests, seed, recal=b_recal, cal_idx=cal_idx)
                    for r in brows:
                        r.update({"setting": SETTING, "method": name, "group": name, "fit_s": fit_s, "score_s": score_s,
                                  "device": c8.device_name(), "quick": int(args.reduced)})
                    # (2) uniform rows: reference B and A u B, every alpha, tie statistics
                    xrows, dumps = c8.single_score_rules(SETTING, seed, name, name, "baseline", "raw", s_val, y_cal, b_tests,
                                                         sel_idx, cal_idx, ia, ib, args.alpha_list,
                                                         extra={"fit_s": fit_s, "score_s": score_s, "device": c8.device_name(),
                                                                "quick": int(args.reduced)})
                    c8.upsert_rows(p_ext, [{k: r.get(k, np.nan) for k in c8.COLUMNS} for r in xrows], ["setting", "seed", "group"])
                    if not args.no_dumps:
                        arr = {}
                        for t, d in dumps.items():
                            arr.update({f"{t}__{k}": v for k, v in d.items()})
                        c8.save_npz(os.path.join(args.results_dir, "per_seed", f"{SETTING}_seed{seed}_{name}.npz"), arr)
                    out.append(SETTING, seed, name, brows)
                    for r in brows:
                        if r["variant"] in (f"{name}_S", f"{name}_C05", f"{name}_C05_recal_unlabelled"):
                            print(f"      {r['variant']:32s} {r['test']:9s} MacroF1={r['macro_f1']:.4f} ROC={r['roc_auc']:.4f} "
                                  f"recall={r['recall']:.4f} benignFPR={r['benign_fpr']:.4f}")
                    print(f"[exp8] seed {seed}: {name} done (fit {c8.fmt_secs(fit_s)}, scoring {c8.fmt_secs(score_s)}; {source}); "
                          f"elapsed {c8.fmt_secs(time.time() - t_start)}")
                    del det
                except KeyboardInterrupt:
                    print("\n[exp8] interrupted -- finished groups are saved; run the same command again to continue.")
                    raise
                except Exception as ex:
                    failures.append(c8.log_failure(args.results_dir, f"{SETTING} seed {seed} {name}", ex))
                c8.free_memory()
    else:
        print(f"[exp8] every requested (seed, method) is already in {os.path.basename(p_rel)} -- nothing to run.")

    df = out.read()
    if len(df):
        print("\n" + "=" * 100 + "\nSUMMARY: day-ordered CICIDS2017, baselines (mean over the seeds done so far)\n" + "=" * 100)
        for metric in ("macro_f1", "benign_fpr", "recall"):
            print(f"  {metric}")
            print("  " + df.pivot_table(index="variant", columns="test", values=metric, aggfunc="mean").round(4).to_string().replace("\n", "\n  "))
    if args.verify_against and len(df):
        try:
            verify(args, df, p_ver)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, "verification", ex))
    print(f"\n[exp8] total time {c8.fmt_secs(time.time() - t_start)}; rows in {p_rel}: {len(df)}")
    if failures:
        print(f"\n[exp8] {len(failures)} group(s) FAILED and were NOT written (run the same command again to retry them):")
        for m in failures:
            print("   " + m)
        sys.exit(1)
    print("[exp8] all requested groups finished.")


if __name__ == "__main__":
    main()
