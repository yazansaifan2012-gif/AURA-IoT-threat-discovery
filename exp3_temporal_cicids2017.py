r"""
exp3_temporal_cicids2017.py
===========================
Temporal (day-ordered) evaluation on CICIDS2017 -- the experiment that
earns the words "evolving environments" in the title.

CICIDS2017 was captured Monday-Friday, 3-7 July 2017, and the attack
families differ by day (Mon: benign only; Tue: FTP/SSH brute force;
Wed: DoS/Heartbleed; Thu: web attacks + infiltration; Fri: Bot, PortScan,
DDoS). Ordering by day therefore gives BOTH distribution shift over time
and attack families unseen at calibration time.

Protocol
  fit        : AE, k-means and the candidate detectors are fitted on the
               NORMAL rows of --train_days (default monday,tuesday).
  calibrate  : every validation-driven stage (detector selection, score
               orientation, fusion weights, thresholds) is fitted on the
               labelled rows of --cal_days (default wednesday).
  test       : frozen model evaluated on each of --test_days (default
               thursday,friday) separately and pooled.
  recalibrate: (optional, --recal_days thursday) the representation stays
               frozen, only the validation-driven stages are re-fitted on
               the new window, then evaluated on the days AFTER it
               (friday). This is the adaptation path AURA's design
               provides: cheap re-calibration, no retraining.

Baselines DIF / ECOD / DAGMM are run under exactly the same day split
(fit on train-day normals, threshold on cal days, test on test days) when
--with_baselines is set (default on).

Input layout: --data_path is the CICIDS2017 folder with one or more CSVs
per day whose file names contain the weekday (the official
MachineLearningCVE release does: Monday-WorkingHours.pcap_ISCX.csv, ...).
If your folder is a single merged CSV with a 'Timestamp' column, pass
--mode timestamp and days are derived from the dates.

Outputs (in --results_dir):
    temporal_cicids_per_seed.csv, temporal_cicids_summary.csv,
    temporal_cicids_families.json (which attack families each day holds)

Usage:
    py exp3_temporal_cicids2017.py --data_path data\CICI20 --n_seeds 5 --fusion_mode linear --results_dir results_v2
"""
import os
import re
import sys
import glob
import json
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.data_preprocessing import clean_dataframe, encode_and_scale, resolve_label_column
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
from src.baselines import fpr_at_95_tpr, detection_error
from src.official_baselines import DIFBaseline, ECODBaseline, DAGMMBaseline

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def parse_args():
    p = argparse.ArgumentParser(description="AURA temporal evaluation on CICIDS2017")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--mode", type=str, default="files", choices=["files", "timestamp"])
    p.add_argument("--train_days", type=str, default="monday,tuesday")
    p.add_argument("--cal_days", type=str, default="wednesday")
    p.add_argument("--test_days", type=str, default="thursday,friday")
    p.add_argument("--recal_days", type=str, default="thursday",
                   help="Days used for re-calibration; test is then the days after them. '' to disable.")
    p.add_argument("--fusion_mode", type=str, default="linear",
                   choices=["linear", "rank_preserving", "gated", "logistic"])
    p.add_argument("--with_baselines", type=int, default=1)
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--dif_n_ensemble", type=int, default=50)
    p.add_argument("--dif_n_estimators", type=int, default=6)
    p.add_argument("--ecod_contamination", type=float, default=0.1)
    p.add_argument("--dagmm_epochs", type=int, default=200)
    p.add_argument("--dagmm_batch_size", type=int, default=1024)
    p.add_argument("--sample_frac", type=float, default=None,
                   help="Optional uniform row subsample per day (e.g. 0.5) to shorten runs; "
                        "document it in the paper if used.")
    p.add_argument("--models_dir", type=str, default="models_temporal")
    p.add_argument("--results_dir", type=str, default="results_v2")
    a = p.parse_args()
    a.train_days = [d.strip().lower() for d in a.train_days.split(",") if d.strip()]
    a.cal_days = [d.strip().lower() for d in a.cal_days.split(",") if d.strip()]
    a.test_days = [d.strip().lower() for d in a.test_days.split(",") if d.strip()]
    a.recal_days = [d.strip().lower() for d in a.recal_days.split(",") if d.strip()]
    for d in a.train_days + a.cal_days + a.test_days + a.recal_days:
        if d not in DAYS:
            raise SystemExit(f"Unknown day {d!r}; use {DAYS}")
    return a


# ----------------------------------------------------------------------------
# Loading by day
# ----------------------------------------------------------------------------
def _read_csv(path):
    """CIC-IDS2017 MachineLearningCVE files contain a cp1252 dash in
    'Web Attack \x96 Brute Force' (Thursday-Morning); read with a latin-1
    fallback and normalise the label text so families group correctly."""
    try:
        df = pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")
    for c in df.columns:
        if c.strip().lower() == "label":
            df[c] = (df[c].astype(str).str.replace("\x96", "-", regex=False)
                     .str.replace("\ufffd", "-", regex=False).str.strip())
    return df


def load_days(args):
    """Returns {day: raw DataFrame} for every day present."""
    frames = {}
    if args.mode == "files":
        paths = sorted(glob.glob(os.path.join(args.data_path, "*.csv"))) if os.path.isdir(args.data_path) \
            else [args.data_path]
        if not paths:
            raise SystemExit(f"No CSV files in {args.data_path}")
        for pth in paths:
            name = os.path.basename(pth).lower()
            day = next((d for d in DAYS if d in name), None)
            if day is None:
                print(f"[Temporal] WARNING: no weekday in file name, skipped: {os.path.basename(pth)}")
                continue
            df = _read_csv(pth)
            if args.sample_frac:
                df = df.sample(frac=args.sample_frac, random_state=42)
            print(f"[Temporal] {day:9s} <- {os.path.basename(pth)} ({len(df)} rows)")
            frames.setdefault(day, []).append(df)
        if not frames:
            raise SystemExit("No file name contained a weekday. Files found:\n  " +
                             "\n  ".join(os.path.basename(p_) for p_ in paths) +
                             "\nRename them to include monday/tuesday/... or use --mode timestamp.")
        return {d: pd.concat(v, ignore_index=True) for d, v in frames.items()}
    # timestamp mode: single CSV (or folder) with a Timestamp column
    paths = sorted(glob.glob(os.path.join(args.data_path, "*.csv"))) if os.path.isdir(args.data_path) \
        else [args.data_path]
    df = pd.concat([_read_csv(p_) for p_ in paths], ignore_index=True)
    ts_col = next((c for c in df.columns if c.strip().lower() == "timestamp"), None)
    if ts_col is None:
        raise SystemExit("--mode timestamp needs a 'Timestamp' column.")
    ts = pd.to_datetime(df[ts_col], errors="coerce", dayfirst=True)
    df = df[ts.notna()].copy(); ts = ts[ts.notna()]
    df["__day"] = ts.dt.day_name().str.lower().values
    if args.sample_frac:
        df = df.sample(frac=args.sample_frac, random_state=42)
    return {d: g.drop(columns="__day") for d, g in df.groupby("__day") if d in DAYS}


def family_table(day_frames):
    out = {}
    for d, df in day_frames.items():
        lc = next((c for c in df.columns if c.strip().lower() == "label"), None)
        if lc is not None:
            out[d] = df[lc].astype(str).str.strip().value_counts().to_dict()
    return out


def encode_split(day_frames, args, models_dir):
    """Fits the encoder/scaler on the train days, applies it everywhere.
    Returns dict day -> (X, y)."""
    train_raw = pd.concat([day_frames[d] for d in args.train_days if d in day_frames], ignore_index=True)
    if len(train_raw) == 0:
        raise SystemExit(f"No rows for train days {args.train_days}; days present: {list(day_frames)}")
    train_clean = clean_dataframe(train_raw)
    X_tr, y_tr, feat = encode_and_scale(train_clean, label_col="label", fit=True, artifacts_dir=models_dir)
    enc = {}
    for d, df in day_frames.items():
        if d in args.train_days:
            continue
        Xd, yd, _ = encode_and_scale(clean_dataframe(df), label_col="label", fit=False, artifacts_dir=models_dir)
        assert Xd.shape[1] == X_tr.shape[1]
        enc[d] = (Xd, yd)
    # train-day rows are needed again for per-day stats only; AE sees normals only
    for d in args.train_days:
        if d in day_frames:
            Xd, yd, _ = encode_and_scale(clean_dataframe(day_frames[d]), label_col="label", fit=False,
                                         artifacts_dir=models_dir)
            enc[d] = (Xd, yd)
    X_ae = X_tr[y_tr == 0]
    print(f"[Temporal] AE-train normals {len(X_ae)} (from {args.train_days}); features {X_tr.shape[1]}")
    return X_ae, enc


def stack(enc, days):
    X = np.concatenate([enc[d][0] for d in days if d in enc]); y = np.concatenate([enc[d][1] for d in days if d in enc])
    return X, y


# ----------------------------------------------------------------------------
# AURA pieces (representation fitted once per seed; calibration re-usable)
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
    return model, device, km, Z_tr


def calibrate(model, device, km, Z_tr, X_val, y_val, args, seed):
    """All validation-driven stages on one labelled window. Returns a frozen 'calib' dict."""
    Z_val = extract_latent(model, X_val, device)
    n_comp = args.discovery_components if args.discovery_components is not None else km.n_clusters
    discovery = fit_threat_discovery_baseline(Z_tr, Z_val, y_val, n_components=n_comp,
                                              reg_covar=args.discovery_reg_covar, seed=seed)
    r, c, e, raw = _signals(model, device, km, discovery, X_val)
    inv = {k: calibrate_score_orientation(v, y_val, component_name=k)["invert"] for k, v in (("r", r), ("c", c), ("e", e))}
    r, c, e = apply_orientation(r, inv["r"]), apply_orientation(c, inv["c"]), apply_orientation(e, inv["e"])
    fused_v, _, info = fit_and_apply_fusion(r, c, e, y_val, r, c, e, mode=args.fusion_mode)
    thr = fit_thresholds_supervised(fused_v, y_val)
    return {"discovery": discovery, "ref": raw, "inv": inv, "info": info, "thr": thr}


def _signals(model, device, km, discovery, X, ref=None):
    recon = compute_reconstruction_error(model, X, device)
    Z = extract_latent(model, X, device)
    clus, _ = compute_cluster_distance(km, Z)
    disc = compute_threat_discovery(Z, discovery)["threat_discovery_score"]
    ref = ref or {"r": recon, "c": clus, "d": disc}
    return (normalize_scores(recon, ref["r"]), normalize_scores(clus, ref["c"]),
            normalize_scores(disc, ref["d"]), {"r": recon, "c": clus, "d": disc})


def score_with(model, device, km, calib, X, mode):
    r, c, e, _ = _signals(model, device, km, calib["discovery"], X, ref=calib["ref"])
    inv = calib["inv"]
    r, c, e = apply_orientation(r, inv["r"]), apply_orientation(c, inv["c"]), apply_orientation(e, inv["e"])
    info = calib["info"]
    if mode == "rank_preserving":
        fused, _ = rank_preserving_fusion(r, c, e, info["weights"], info.get("lambda", 0.5))
    else:
        fused, _ = adaptive_risk_fusion(r, c, e, weights=info["weights"])
    return fused


def eval_rows(tag, method, phase, seed, scores_by_day, y_by_day, thr, results_dir):
    rows = []
    days = list(scores_by_day)
    for d in days + ["pooled"]:
        if d == "pooled":
            s = np.concatenate([scores_by_day[x] for x in days]); y = np.concatenate([y_by_day[x] for x in days])
        else:
            s, y = scores_by_day[d], y_by_day[d]
        pred, _ = decide(s, thr)
        m, _ = evaluate(y, pred, s, results_dir=results_dir, tag=f"temporal_{method}_{phase}_{d}_seed{seed}")
        rows.append({"method": method, "phase": phase, "test_window": d, "seed": seed,
                     **{k: m[k] for k in ("macro_f1", "roc_auc", "pr_auc", "recall", "precision", "balanced_accuracy")},
                     "fpr_at_95_tpr": fpr_at_95_tpr(y, s), "detection_error": detection_error(y, s),
                     "n": int(len(y)), "attack_rate": float(y.mean())})
    return rows


def baseline_rows(name, model, enc, args, seed, cal_days, test_days, results_dir):
    """Static baseline under the same day split (threshold fitted on cal days)."""
    from src.reconstruction_error import normalize_scores as nz
    X_cal, y_cal = stack(enc, cal_days)
    s_cal_raw = model.score(X_cal)
    s_cal = nz(s_cal_raw)
    inv = calibrate_score_orientation(s_cal, y_cal, component_name=name)["invert"]
    s_cal = apply_orientation(s_cal, inv)
    thr = fit_thresholds_supervised(s_cal, y_cal)
    sc, yb = {}, {}
    for d in test_days:
        s = apply_orientation(nz(model.score(enc[d][0]), s_cal_raw), inv)
        sc[d], yb[d] = s, enc[d][1]
    return eval_rows("temporal", name, "cal_" + "+".join(cal_days), seed, sc, yb, thr, results_dir)


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    day_frames = load_days(args)
    fams = family_table(day_frames)
    with open(os.path.join(args.results_dir, "temporal_cicids_families.json"), "w") as f:
        json.dump(fams, f, indent=2)
    print("[Temporal] label families per day (rows):")
    for d in DAYS:
        if d in fams:
            print(f"   {d:9s} " + ", ".join(f"{k}={v}" for k, v in fams[d].items()))
    missing = [d for d in args.train_days + args.cal_days + args.test_days + args.recal_days if d not in day_frames]
    if missing:
        print(f"[Temporal] WARNING: no data for days {sorted(set(missing))}; they are skipped.")
        args.test_days = [d for d in args.test_days if d in day_frames]
        args.recal_days = [d for d in args.recal_days if d in day_frames]
        if not args.test_days or not any(d in day_frames for d in args.cal_days):
            raise SystemExit("Calibration or test days missing -- cannot run the temporal protocol.")
    X_ae, enc = encode_split(day_frames, args, args.models_dir)
    X_cal, y_cal = stack(enc, args.cal_days)
    rows = []
    for seed in range(args.n_seeds):
        print(f"\n[Temporal] seed {seed}: fitting representation on {args.train_days}")
        model, device, km, Z_tr = fit_representation(X_ae, X_cal, y_cal, args, seed, args.models_dir)
        # --- calibration on cal days, test on test days
        calib = calibrate(model, device, km, Z_tr, X_cal, y_cal, args, seed)
        sc = {d: score_with(model, device, km, calib, enc[d][0], args.fusion_mode) for d in args.test_days}
        yb = {d: enc[d][1] for d in args.test_days}
        rows += eval_rows("temporal", "AURA", "cal_" + "+".join(args.cal_days), seed, sc, yb, calib["thr"], args.results_dir)
        # --- recalibration on later window, test on what follows it
        if args.recal_days:
            later = [d for d in args.test_days if DAYS.index(d) > max(DAYS.index(x) for x in args.recal_days)]
            if later:
                X_rc, y_rc = stack(enc, args.recal_days)
                calib2 = calibrate(model, device, km, Z_tr, X_rc, y_rc, args, seed)
                sc2 = {d: score_with(model, device, km, calib2, enc[d][0], args.fusion_mode) for d in later}
                yb2 = {d: enc[d][1] for d in later}
                rows += eval_rows("temporal", "AURA", "recal_" + "+".join(args.recal_days), seed, sc2, yb2, calib2["thr"], args.results_dir)
                # the same later days under the ORIGINAL calibration, for a paired comparison
                sc3 = {d: sc[d] for d in later}; yb3 = {d: yb[d] for d in later}
                rows += eval_rows("temporal", "AURA", "cal_" + "+".join(args.cal_days) + "_on_later", seed, sc3, yb3, calib["thr"], args.results_dir)
        # --- baselines
        if args.with_baselines:
            for name, mk in (("DIF", lambda: DIFBaseline(n_ensemble=args.dif_n_ensemble, n_estimators=args.dif_n_estimators, seed=seed)),
                             ("ECOD", lambda: ECODBaseline(contamination=args.ecod_contamination)),
                             ("DAGMM", lambda: DAGMMBaseline(epochs=args.dagmm_epochs, batch_size=args.dagmm_batch_size, seed=seed))):
                print(f"[Temporal] seed {seed}: {name}")
                try:
                    bm = mk(); bm.fit(X_ae)
                    rows += baseline_rows(name, bm, enc, args, seed, args.cal_days, args.test_days, args.results_dir)
                except Exception as ex:
                    print(f"[Temporal] {name} failed: {type(ex).__name__}: {ex}")
        pd.DataFrame(rows).to_csv(os.path.join(args.results_dir, "temporal_cicids_per_seed.csv"), index=False)
    df = pd.DataFrame(rows)
    metrics = ["macro_f1", "roc_auc", "pr_auc", "recall", "precision", "fpr_at_95_tpr", "detection_error"]
    summ = df.groupby(["method", "phase", "test_window"])[metrics].agg(["mean", "std"]).reset_index()
    summ.columns = ["method", "phase", "test_window"] + [f"{m}_{s}" for m in metrics for s in ("mean", "std")]
    summ.to_csv(os.path.join(args.results_dir, "temporal_cicids_summary.csv"), index=False)
    print("\n" + "=" * 74 + "\nTEMPORAL CICIDS2017 -- Macro-F1 mean by method / phase / window\n" + "=" * 74)
    print(df.pivot_table(index=["method", "phase"], columns="test_window", values="macro_f1", aggfunc="mean").round(4).to_string())


if __name__ == "__main__":
    main()
