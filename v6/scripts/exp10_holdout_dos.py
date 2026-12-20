# -*- coding: utf-8 -*-
r"""
exp10_holdout_dos.py  --  joint DDoS + DoS unseen-family test (audit M11)
=========================================================================
In the paper's CICIoT2023 holdout, only the DDoS-* classes are removed. The DoS-* classes
(DoS-SYN_Flood, DoS-UDP_Flood, ...) are near-identical floods and stay in the pool, so they can
sit in the labelled validation window that AURA uses for detector selection, weights and the
AURA-S threshold. This script

  1. COUNTS, under the old protocol (holdout = DDoS only, exactly the release
     exp2_family_holdout.build_holdout_splits), how many DoS rows land in the pool's train,
     validation and test windows, and what share of the validation attacks they are;
  2. RUNS the unseen-family protocol with BOTH families removed (--holdout "DDoS,DoS", case-
     insensitive prefixes: "dos" does not match "ddos-...", so both prefixes are needed), with the
     same AURA calls as `exp7_aura_v5.py holdout` (run_setting with tests "test" and "holdout"),
     resumable per seed. Optionally the same with the old DDoS-only holdout (--also_ddos_only),
     so that both numbers come from one run of one file.

The preprocessing is the release holdout protocol unchanged (statistics fitted on the pool,
split seed 42): the result is directly comparable with Table 11 of the paper.

Works on any dataset with a family column; e.g. TON-IoT (--family_column type) has the
families "ddos" and "dos" too (used by the smoke test).

Output (results_v2\aura_v6\)
  holdout_dos_counts_<dataset>.json           step 1
  holdout_dos_per_seed.csv (+ _done.jsonl)    step 2; columns = exp7 holdout rows + key columns
  per_seed\                                   selection records as written by exp7
  exp10_holdout_log.txt

Usage (project root)
  py exp10_holdout_dos.py --count_only --data_path data\CICIOT2023 --dataset_name CICIoT2023
  py exp10_holdout_dos.py --data_path data\CICIOT2023 --dataset_name CICIoT2023 --n_seeds 10
  py exp10_holdout_dos.py --data_path data\CICIOT2023_v2 --dataset_name CICIoT2023-v2 --n_seeds 10 --also_ddos_only
  py exp10_holdout_dos.py --quick --fresh --data_path data\TON-IoT --dataset_name TON-IoT --family_column type
"""
import exp9_common as C          # first: applies --threads before numpy / torch are imported

import os
import gc
import sys
import json
import time
import argparse
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")

METRICS = ["macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
           "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1"]
KEY_FIELDS = ["setting", "holdout", "seed"]
COLS = (KEY_FIELDS + ["variant", "test", "space", "alpha"] + METRICS +
        ["w_r", "w_c", "w_d", "w_x", "val_J", "best_single", "method", "discovery", "raw_discovery", "k_clusters",
         "n_heldout", "n_val", "n_val_dos_like", "seconds", "quick"])
KEEP = ("V2_conf_S", "V2_conf_C05", "V2_conf_C01", "V2_best_single_S", "V2_best_single_C05", "V2_best_single_C01",
        "V2_wo_x_S", "V2_wo_x_C05", "V1_wo_x", "V0_B3", "V1_comp")


def parse_args():
    p = argparse.ArgumentParser(description="AURA v6: joint DDoS+DoS holdout and DoS-in-validation count",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--family_column", type=str, default="label")
    p.add_argument("--holdout", type=str, default="DDoS,DoS", help="families removed together (prefixes)")
    p.add_argument("--old_holdout", type=str, default="DDoS", help="the paper's holdout, used for the count")
    p.add_argument("--count_prefix", type=str, default="DoS", help="family counted in the old-protocol windows")
    p.add_argument("--also_ddos_only", action="store_true", help="also run the old DDoS-only holdout on this file")
    p.add_argument("--count_only", action="store_true", help="step 1 only (minutes)")
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    p.add_argument("--keep_all_variants", action="store_true", help="write every ablation variant (default: main ones)")
    p.add_argument("--results_dir", type=str, default="aura_v6", help="relative to --out_root")
    p.add_argument("--out_name", type=str, default="holdout_dos_per_seed.csv")
    p.add_argument("--models_dir", type=str, default="models_v6", help="relative to --out_root")
    p.add_argument("--quick", action="store_true", help="20,000-row subsample, 1 seed, 3 epochs, results in <results_dir>_quick")
    p.add_argument("--quick_rows", type=int, default=20000)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--retry_failed", action="store_true")
    C.add_root_args(p)
    a = p.parse_args()
    ds = C.parse_datasets(a.data_path, a.dataset_name, a.data_root, a.datasets)
    if len(ds) != 1:
        raise SystemExit("give exactly one dataset")
    (a.dname, a.dpath), = ds.items()
    C.apply_out_root(a)
    if a.quick:
        a.results_dir = a.results_dir.rstrip("/\\") + "_quick"
        a.models_dir = a.models_dir.rstrip("/\\") + "_quick"
        a.n_seeds = 1
        a.epochs = min(a.epochs, 3)
    pre = lambda s: [x.strip().lower() for x in s.split(",") if x.strip()]
    a.prefixes, a.old_prefixes, a.count_prefixes = pre(a.holdout), pre(a.old_holdout), pre(a.count_prefix)
    return a


def ns_for(args, prefixes, data_path):
    return SimpleNamespace(data_path=data_path, dataset_name=args.dname, family_column=args.family_column,
                           list_families=False, prefixes=prefixes,
                           holdout_name="_".join(x.replace(" ", "") for x in prefixes),
                           ae_contamination=args.ae_contamination, fusion_mode="v2")


def family_of_pool(df_raw, fam_col, prefixes):
    fam = df_raw[fam_col].astype(str).str.strip()
    fl = fam.str.lower()
    held = np.zeros(len(fam), dtype=bool)
    for p_ in prefixes:
        held |= fl.str.startswith(p_).values
    return fam[~held].reset_index(drop=True), fam[held]


def count_old_protocol(h, args, data_path, df_raw):
    """Builds the paper's DDoS-only holdout with the release function and counts the DoS rows per window."""
    fam_col = h._find_column(df_raw, args.family_column)
    pool_fam, held_fam = family_of_pool(df_raw, fam_col, args.old_prefixes)
    mdir = os.path.join(args.models_dir, "holdout_dos", args.dname.replace(" ", "_"), "count_old")
    splits, X_h, y_h, meta = h.build_holdout_splits(ns_for(args, args.old_prefixes, data_path), mdir)
    if len(pool_fam) != meta["n_pool"]:
        raise RuntimeError("pool size differs from the release holdout builder")
    idx_val = np.asarray(splits["ts_val"]).astype(int)
    idx_test = np.asarray(splits["ts_test"]).astype(int)
    idx_train = np.setdiff1d(np.arange(len(pool_fam)), np.r_[idx_val, idx_test])
    pl = pool_fam.str.lower()
    is_c = np.zeros(len(pl), dtype=bool)
    for p_ in args.count_prefixes:
        is_c |= pl.str.startswith(p_).values
    y_val = np.asarray(splits["y_val"])
    out = {"dataset": args.dname, "family_column": fam_col, "old_holdout": args.old_prefixes,
           "counted_prefixes": args.count_prefixes, "n_rows": int(len(df_raw)), "n_heldout_old": int(len(held_fam)),
           "held_out_families_old": held_fam.value_counts().to_dict(),
           "counted_families_in_pool": pool_fam[is_c].value_counts().to_dict(),
           "n_counted_train": int(is_c[idx_train].sum()), "n_counted_val": int(is_c[idx_val].sum()),
           "n_counted_test": int(is_c[idx_test].sum()), "n_val": int(len(idx_val)),
           "n_val_attacks": int((y_val == 1).sum()),
           "share_of_val_attacks": float(is_c[idx_val].sum() / max((y_val == 1).sum(), 1)),
           "note": ("Counted rows are attacks, so none enters the autoencoder training set (ae_contamination=0); every "
                    "counted validation row lies in V_sel (V_cal holds benign rows only) and therefore takes part in "
                    "detector selection, fusion weights and the AURA-S threshold.")}
    del splits, X_h, y_h
    gc.collect()
    return out


def run_holdout(E, core, h, args, prefixes, data_path, rl, n_dos_val):
    hname = "_".join(x.replace(" ", "") for x in prefixes)
    seeds = [s for s in range(args.n_seeds) if not rl.is_done(rl.key(setting=args.dname, holdout=hname, seed=s))
             and (args.retry_failed or not rl.is_failed(rl.key(setting=args.dname, holdout=hname, seed=s)))]
    if not seeds:
        C.log(f"holdout {hname}: every seed is finished")
        return []
    mdir = os.path.join(args.models_dir, "holdout_dos", args.dname.replace(" ", "_"), hname)
    splits, X_h, y_h, meta = h.build_holdout_splits(ns_for(args, prefixes, data_path), mdir)
    with open(os.path.join(args.results_dir, f"holdout_dos_meta_{args.dname}_{hname}.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    C.log(f"holdout {hname}: held out {meta['held_out_families']} ({meta['n_heldout']} rows); "
          f"pool {meta['n_pool']} | val {meta['n_val']} | test {meta['n_test']}")
    eargs = C.exp7_default_args(E, latent_dim=args.latent_dim, epochs=args.epochs, batch_size=args.batch_size,
                                ae_contamination=args.ae_contamination, results_dir=args.results_dir,
                                models_dir=args.models_dir, no_ablation=False)
    failures = []
    for seed in seeds:
        key = rl.key(setting=args.dname, holdout=hname, seed=seed)
        C.log(f">>> {args.dname} holdout {hname} seed {seed}")
        t0 = time.time()
        try:
            C.seed_everything(seed)
            rows = E.run_setting(f"{args.dname}/{hname}", splits["X_ae_train"], splits["X_val"], np.asarray(splits["y_val"]),
                                 {"test": (splits["X_test"], np.asarray(splits["y_test"])), "holdout": (X_h, np.asarray(y_h))},
                                 eargs, seed, mdir)
            secs = time.time() - t0
            out = []
            for r in rows:
                if not args.keep_all_variants and r["variant"] not in KEEP:
                    continue
                d = {c: r.get(c) for c in COLS if c in r}
                d.update({"setting": args.dname, "holdout": hname, "seed": seed, "n_heldout": meta["n_heldout"],
                          "n_val": meta["n_val"], "n_val_dos_like": n_dos_val if hname == "_".join(args.old_prefixes) else 0,
                          "seconds": round(secs, 2), "quick": int(bool(args.quick))})
                out.append(d)
            rl.append(key, out, seconds=round(secs, 2))
            m = {(r["variant"], r["test"]): r for r in out}
            C.log(f"<<< seed {seed}: {secs:.0f}s | test Macro-F1 S {m[('V2_conf_S', 'test')]['macro_f1']:.4f} | "
                  f"unseen-family detection rate S {m[('V2_conf_S', 'holdout')]['recall']:.4f} "
                  f"C(0.05) {m[('V2_conf_C05', 'holdout')]['recall']:.4f} "
                  f"best single S {m.get(('V2_best_single_S', 'holdout'), {}).get('recall', float('nan')):.4f}")
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            C.log(f"!!! FAILED holdout {hname} seed {seed}: {C.format_exc(ex)}")
            rl.mark_failed(key, f"{type(ex).__name__}: {ex}")
            failures.append((hname, seed, str(ex)))
            C.free_torch()
    del splits, X_h, y_h
    gc.collect()
    return failures


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    C.set_log_file(os.path.join(args.results_dir, "exp10_holdout_log.txt"))
    C.log(f"exp10_holdout_dos {C.BUNDLE_VERSION} | " + " ".join(sys.argv[1:]))
    C.apply_torch_threads()
    E, core, _, problems, _ = C.preflight(need_exp2=True)
    if problems:
        raise SystemExit("preflight failed; nothing was run.")
    import exp2_family_holdout as h
    df_raw, data_path, _ = C.load_dataset(args.dpath, quick_rows=args.quick_rows if args.quick else None,
                                          quick_seed=0, quick_dir=args.models_dir, name=args.dname)
    fam_col = h._find_column(df_raw, args.family_column)
    fam = df_raw[fam_col].astype(str).str.strip()
    C.log("families: " + ", ".join(f"{k}={v}" for k, v in fam.value_counts().items()))
    for p_ in set(args.prefixes + args.old_prefixes + args.count_prefixes):
        if not fam.str.lower().str.startswith(p_).any():
            raise SystemExit(f"no family starts with {p_!r} in column {fam_col!r}")
    t0 = time.time()
    counts = count_old_protocol(h, args, data_path, df_raw)
    counts["quick"] = bool(args.quick)
    cpath = os.path.join(args.results_dir, f"holdout_dos_counts_{args.dname}.json")
    with open(cpath, "w") as f:
        json.dump(counts, f, indent=2, default=str)
    C.log(f"OLD PROTOCOL (holdout {args.old_prefixes}): rows of {args.count_prefixes} in train / validation / test = "
          f"{counts['n_counted_train']} / {counts['n_counted_val']} / {counts['n_counted_test']}; "
          f"{100 * counts['share_of_val_attacks']:.1f}% of the {counts['n_val_attacks']} validation attacks "
          f"({time.time() - t0:.0f}s) -> {cpath}")
    del df_raw
    gc.collect()
    if args.count_only:
        return 0
    out_csv = os.path.join(args.results_dir, args.out_name)
    rl = C.ResultLog(out_csv, COLS, KEY_FIELDS, fresh=args.fresh, retry_failed=args.retry_failed)
    failures = run_holdout(E, core, h, args, args.prefixes, data_path, rl, counts["n_counted_val"])
    if args.also_ddos_only:
        failures += run_holdout(E, core, h, args, args.old_prefixes, data_path, rl, counts["n_counted_val"])
    try:
        import pandas as pd
        df = pd.read_csv(out_csv)
        s = df[df.variant.isin(["V2_conf_S", "V2_conf_C05", "V2_best_single_S"])].pivot_table(
            index="variant", columns=["holdout", "test"], values="recall", aggfunc="mean")
        C.log("\nmean recall (holdout column = unseen-family detection rate)\n" + s.round(4).to_string())
    except Exception as ex:
        C.log(f"summary skipped: {ex}")
    if failures:
        C.log(f"{len(failures)} seed(s) failed: {failures}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
