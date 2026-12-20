r"""
exp12_security.py  --  Part 4 of the AURA v6 bundle: security experiments the reviewers asked for
=====================================================================================================
Sub-commands (one CSV each, <out_root>/aura_v6/security_<cmd>_per_seed<tag>.csv, resumable):

  contamination   R2-6. Attacks at rate c in {0, .01, .05, .10} of the TRAINING set (attack rows of the
                  training split injected into the benign training rows used to fit the autoencoder,
                  K-means, the candidate detectors and the baselines; c = n_att / (n_att + n_benign)).
                  References A and B stay verified benign. Extra rows: the same rule with B contaminated
                  (attack rows of the training split NOT injected, added to B so that a share r of B is
                  attacks): what an unverified reference does to the bound. AURA, LUNAR, IForest.
  orientation     R1-4. Unseen-family hold-out (the exp2 / exp7 holdout protocol), one fit per seed,
                  AURA evaluated with the learned sign orientations sigma_k and with sigma_k = +1 for all k
                  (no supervised inversion). Recall on the held-out family at alpha and under the S rule.
  jweights        R1-6. Composite objective J = a MacroF1 + b ROC-AUC + c PR-AUC + d (1 - DetErr)
                  (aura_v5_core.COMPOSITE = 0.35/0.35/0.20/0.10; the same J selects the detectors in
                  src/threat_discovery.py). Schemes: release, equal, macro_f1 only, roc_auc only. Per scheme
                  the latent and raw detectors are RE-SELECTED on V_sel among the already fitted candidates
                  and the fusion weights are re-searched with the same J; S and C rules reported.
  evasion         R2-6. Black-box feature-space mimicry at test time: every test attack x moves toward a
                  benign target b, x' = (1 - lam) x + lam b, only on the attacker-controllable features
                  (per-dataset list, CONTROLLABLE below; --controllable_config overrides) or on every
                  numeric feature ("all", an upper bound). Target: nearest benign training flow (nn) or the
                  centroid of the benign training flows of its input-space K-means cluster (centroid).
                  Recall under the S rule and C(alpha) for AURA, LUNAR, IForest, AE. Feature-space only: it
                  ignores whether the perturbed flow can be produced by a real protocol exchange.
  alarms_per_day  R2-5. Day-ordered CICIDS2017 protocol (exp7 temporal): benign alarms per day, per file
                  (half-day) and per hour if the per-day files carry a Timestamp column (the
                  MachineLearningCVE files do not; the TrafficLabelling / GeneratedLabelledFlows files do),
                  under AURA-C and the label-free re-calibrated rule, against alpha x #benign flows.
  standard_extra  R2-7 and R2-2. Main protocol (AURA S and C + LUNAR, AE, IForest, ECOD under the S rule and
                  under the same conformal rule) on NF-ToN-IoT-v2, NF-BoT-IoT-v2, IoT-23 (exp12_datasets.py)
                  and, with --splits host, a host-disjoint split (by source address) of any dataset that has
                  one (NF-ToN-IoT-v2, NF-BoT-IoT-v2, IoT-23, TON-IoT, Edge-IIoT); --splits time for IoT-23.

Conventions (as parts 1-3): run from the project root next to exp7_aura_v5.py; --data_root/--out_root;
--datasets; --seeds 0-4; --quick (20,000-row stratified subsample, 3 epochs, -> aura_v6_quick); every
(setting, seed, group) is appended + fsynced and logged in <csv>_done.tsv, so the same command resumes;
python, numpy and torch are seeded per run (--no_global_seed restores exp7's behaviour); the metric columns
are those of results/aura_v5/standard_per_seed.csv. AURA rows are the release's V2_conf model (Fisher,
clipped release signals, learned weights) unless a sub-command changes one ingredient; --crosscheck
verifies the unchanged model against core.evaluate_variants (max |diff| must be 0).

Usage (project root)
  python exp12_security.py contamination --data_root data --out_root results_v2 --datasets TON-IoT --seeds 0 --quick
  python exp12_security.py standard_extra --nf_root D:\Master\Datasets\NF-v2 --iot23_root D:\Master\Datasets\IoT23 ^
         --datasets NF-ToN-IoT-v2,NF-BoT-IoT-v2,IoT-23 --splits random,host --seeds 0-4
"""
import exp8_common as c8          # must be first: applies --threads before NumPy is imported

import os
import re
import sys
import glob
import json
import time
import random
import argparse
import warnings
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import aura_v5_core as core
import exp7_aura_v5 as exp7
import exp12_datasets as xd
from src.data_preprocessing import run_preprocessing
from src.latent_extraction import extract_latent
from src.reconstruction_error import compute_reconstruction_error
from src.cluster_distance import compute_cluster_distance
from src.threat_decision import fit_thresholds_supervised, decide
from src import threat_discovery as td

COMPONENTS = core.COMPONENTS
COMMANDS = ("contamination", "orientation", "jweights", "evasion", "alarms_per_day", "standard_extra")
RELEASE = ("TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017")
EXTRA = xd.EXTRA_DATASETS
METRICS = ["macro_f1", "recall", "precision", "balanced_accuracy", "roc_auc", "pr_auc", "fpr_at_95_tpr",
           "detection_error", "alarm_rate", "benign_fpr", "oracle_macro_f1"]
COLUMNS = (["experiment", "setting", "split", "test", "seed", "method", "group", "variant", "rule", "ref", "alpha",
            "contam_train", "contam_ref", "orientation", "jscheme", "j_weights", "lam", "target", "feat_set",
            "holdout"] + METRICS +
           ["w_r", "w_c", "w_d", "w_x", "val_J", "discovery", "raw_discovery", "k_clusters",
            "inv_r", "inv_c", "inv_d", "inv_x", "invert", "n_ref", "n_ref_A", "n_ref_B", "n_ref_attack",
            "n_test", "n_test_benign", "n_test_attack", "n_train", "n_train_attack", "n_ctrl", "threshold",
            "selection_check", "fit_s", "group_s", "device", "fit_scope", "quick"])
BUCKET_COLUMNS = ["setting", "seed", "group", "rule", "alpha", "day", "bucket_type", "bucket", "n_flows", "n_benign",
                  "n_attack", "alarms", "alarms_benign", "alarms_attack", "expected_benign_alarms", "fpr",
                  "ratio_to_nominal", "ts_source", "quick"]

J_SCHEMES = {"release": core.COMPOSITE, "equal": (0.25, 0.25, 0.25, 0.25), "macro_f1": (1.0, 0.0, 0.0, 0.0),
             "roc_auc": (0.0, 1.0, 0.0, 0.0), "pr_auc": (0.0, 0.0, 1.0, 0.0)}

# Unseen-family hold-outs of the paper (exp7 holdout): dataset -> (family column, [families])
DEFAULT_HOLDOUTS = {
    "TON-IoT": ("type", ["ransomware", "backdoor"]),
    "Edge-IIoT": ("Attack_type", ["backdoor", "ransomware"]),
    "CICIoT2023": ("label", ["ddos", "mirai", "recon"]),
    "CICIDS2017": ("Label", ["portscan", "bot"]),
    "NF-ToN-IoT-v2": ("__family", ["ransomware", "backdoor"]),
    "NF-BoT-IoT-v2": ("__family", ["theft", "reconnaissance"]),
    "IoT-23": ("__family", ["okiru", "partofahorizontalportscan"]),
}

# Attacker-controllable features (regular expressions, full match on the lower-cased feature names produced by
# the release preprocessing). Rule: quantities the SENDING side of an attack flow sets by itself -- how many
# packets, how large, how long, how fast -- in the attacker-to-victim direction. Response-side quantities
# (dst_*, resp_*, out_*, bwd, drate), protocol/service/state codes and flags are excluded. Categorical columns
# are never perturbed whatever the list says. Override with --controllable_config file.json ({dataset: [regex]}).
CONTROLLABLE = {
    "TON-IoT": [r"duration", r"src_bytes", r"src_pkts", r"src_ip_bytes"],
    "Edge-IIoT": [r"tcp\.len", r"http\.content_length", r"udp\.time_delta", r"dns\.qry\.name\.len", r"mqtt\.len",
                  r"mqtt\.topic_len", r"mqtt\.proto_len", r"mbtcp\.len"],
    "CICIoT2023": [r"flow_duration", r"header_length", r"rate", r"srate", r"tot sum", r"min", r"max", r"avg", r"std",
                   r"tot size", r"iat", r"magnitue", r"radius", r"covariance", r"variance"],
    "CICIDS2017": [r"flow duration", r"flow iat .*", r"(total )?fwd .*", r"total length of fwd.*", r"subflow fwd .*",
                   r"act_data_pkt_fwd", r"init_win_bytes_forward", r"min_seg_size_forward", r"avg fwd segment size"],
    "NF-ToN-IoT-v2": [r"in_bytes", r"in_pkts", r"flow_duration_milliseconds", r"duration_in", r"src_to_dst_second_bytes",
                      r"src_to_dst_avg_throughput", r"longest_flow_pkt", r"shortest_flow_pkt", r"min_ip_pkt_len",
                      r"max_ip_pkt_len", r"num_pkts_.*", r"retransmitted_in_.*", r"tcp_win_max_in"],
    "IoT-23": [r"duration", r"orig_bytes", r"orig_pkts", r"orig_ip_bytes"],
}
CONTROLLABLE["NF-BoT-IoT-v2"] = CONTROLLABLE["NF-ToN-IoT-v2"]
GENERIC_CONTROLLABLE = [r".*(dur|byte|pkt|packet|len|size|rate|iat|time_delta|throughput).*"]
GENERIC_EXCLUDE = r".*(dst|resp|bwd|out_|drate|backward).*"


# =============================================================================================
# CLI
# =============================================================================================
def parse_seeds(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="AURA v6 part 4: security experiments (exp12)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--datasets", type=str, default=None,
                   help="comma list; default per command (see RUN_ME_V6_part4.txt)")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--out_root", type=str, default="results_v2")
    p.add_argument("--nf_root", type=str, default=None, help="folder with NF-ToN-IoT-v2*.csv / NF-BoT-IoT-v2*.csv "
                                                             "(default <data_root>/NF-v2)")
    p.add_argument("--iot23_root", type=str, default=None, help="folder with the IoT-23 conn.log.labeled files "
                                                                "(default <data_root>/IoT23)")
    p.add_argument("--temporal_path", type=str, default=None, help="per-day CICIDS2017 CSVs (default <data_root>/CICIDS2017_days)")
    p.add_argument("--seeds", type=str, default="0-4")
    p.add_argument("--alphas", type=str, default="0.05,0.01")
    p.add_argument("--quick", action="store_true", help="installation check: 20,000 rows, 3 epochs, -> aura_v6_quick")
    p.add_argument("--max_rows", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--no_global_seed", action="store_true")
    p.add_argument("--crosscheck", action="store_true", help="check the unchanged AURA rows against core.evaluate_variants")
    # contamination
    p.add_argument("--rates", type=str, default="0,0.01,0.05,0.10", help="contamination: training attack rates c")
    p.add_argument("--no_b_grid", action="store_true",
                   help="contamination: on the c = 0 fit do NOT add the B-contaminated rows for every rate")
    # orientation
    p.add_argument("--holdouts", type=str, default=None,
                   help="orientation: 'family1,family2' (one hold-out each, case-insensitive prefixes; "
                        "'ddos+dos' holds out two together); default: the paper's hold-outs per dataset")
    p.add_argument("--family_column", type=str, default=None)
    # jweights
    p.add_argument("--schemes", type=str, default="release,equal,macro_f1,roc_auc",
                   help="jweights: names in " + ",".join(J_SCHEMES) + " or a/b/c/d weights, e.g. 0.5/0.5/0/0")
    # evasion
    p.add_argument("--lams", type=str, default="0,0.1,0.25,0.5,0.75")
    p.add_argument("--targets", type=str, default="nn", help="evasion: nn and/or centroid")
    p.add_argument("--feature_sets", type=str, default="attacker,all")
    p.add_argument("--controllable_config", type=str, default=None)
    p.add_argument("--centroid_k", type=int, default=8)
    p.add_argument("--nn_reference_cap", type=int, default=50_000)
    # alarms_per_day (temporal protocol: same names and defaults as exp7_aura_v5.py temporal)
    p.add_argument("--mode", type=str, default="files", choices=["files", "timestamp"])
    p.add_argument("--train_days", type=str, default="monday,tuesday")
    p.add_argument("--cal_days", type=str, default="wednesday")
    p.add_argument("--test_days", type=str, default="thursday,friday")
    p.add_argument("--recal_days", type=str, default="thursday")
    p.add_argument("--sample_frac", type=float, default=None)
    p.add_argument("--ts_12h_fix", type=int, default=1,
                   help="CICIDS2017 TrafficLabelling timestamps use a 12-hour clock without AM/PM: an hour < 7 "
                        "is read as afternoon (+12 h). 0 disables")
    p.add_argument("--mlcve_schema", type=int, default=1,
                   help="alarms_per_day: drop Flow ID / Source IP / Source Port / Destination IP / Protocol and unlabelled "
                        "rows (TrafficLabelling files), so the features equal the MachineLearningCVE files. 0 disables")
    # standard_extra / extra datasets
    p.add_argument("--splits", type=str, default="random,host", help="standard_extra: random, host, time")
    p.add_argument("--baselines", type=str, default=None, help="default per command")
    p.add_argument("--extra_rows", type=int, default=300_000)
    p.add_argument("--extra_benign_cap", type=int, default=150_000)
    p.add_argument("--extra_min_family", type=int, default=500)
    p.add_argument("--extra_sample_seed", type=int, default=0)
    p.add_argument("--extra_fit_scope", default="train", choices=["all", "train"],
                   help="preprocessing statistics for the extra datasets and the non-random splits")
    p.add_argument("--keep_dst_port", action="store_true", help="keep the destination port as a service feature")
    p.add_argument("--iot23_include", type=str, default=None, help="regex on IoT-23 file paths (scenario filter)")
    p.add_argument("--iot23_max_files", type=int, default=None)
    p.add_argument("--host_trials", type=int, default=2000)
    # AURA settings: identical names and defaults to exp7_aura_v5.py
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--fit_scope", default="all", choices=["all", "train"],
                   help="release datasets, random split: as the paper (all) or train-only statistics")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None)
    p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--models_dir", type=str, default=None)
    p.add_argument("--results_dir", type=str, default=None)
    c8.add_baseline_args(p)
    a = p.parse_args(argv)
    root = Path(a.out_root).expanduser()
    a.results_dir = str(Path(a.results_dir).expanduser()) if a.results_dir else str(root / "aura_v6")
    a.models_dir = str(Path(a.models_dir).expanduser()) if a.models_dir else str(root / "models_v6_part4")
    a.nf_root = a.nf_root or str(Path(a.data_root).expanduser() / "NF-v2")
    a.iot23_root = a.iot23_root or str(Path(a.data_root).expanduser() / "IoT23")
    a.alpha_list = c8.parse_alphas(a.alphas)
    a.seed_list = parse_seeds(a.seeds)
    a.rate_list = _floats(a.rates)
    a.lam_list = _floats(a.lams)
    a.target_list = [t.strip() for t in a.targets.split(",") if t.strip()]
    a.featset_list = [t.strip() for t in a.feature_sets.split(",") if t.strip()]
    a.split_list = [t.strip() for t in a.splits.split(",") if t.strip()]
    a.ae_contamination = 0.0
    defaults_ds = {"contamination": "TON-IoT,Edge-IIoT,CICIoT2023", "orientation": "TON-IoT,Edge-IIoT,CICIoT2023",
                   "jweights": "TON-IoT,Edge-IIoT,CICIoT2023", "evasion": "TON-IoT,Edge-IIoT,CICIoT2023",
                   "alarms_per_day": "CICIDS2017-temporal",
                   "standard_extra": "NF-ToN-IoT-v2,NF-BoT-IoT-v2,IoT-23"}
    a.dataset_list = [x.strip() for x in (a.datasets or defaults_ds[a.command]).split(",") if x.strip()]
    known = {n.lower(): n for n in RELEASE + EXTRA + ("CICIDS2017-temporal",)}
    bad = [d for d in a.dataset_list if d.lower() not in known]
    if bad:
        raise SystemExit(f"--datasets: unknown {bad}; available {sorted(known.values())}")
    a.dataset_list = [known[d.lower()] for d in a.dataset_list]
    default_bl = {"contamination": "LUNAR,IFOREST", "evasion": "LUNAR,IFOREST,AE",
                  "standard_extra": "LUNAR,AE,IFOREST,ECOD_JOINT"}
    a.baseline_list = c8.normalise_methods(a.baselines if a.baselines is not None else default_bl.get(a.command, "")) \
        if (a.baselines or default_bl.get(a.command)) else []
    for d in ("train_days", "cal_days", "test_days", "recal_days"):
        setattr(a, d + "_list", [x.strip().lower() for x in getattr(a, d).split(",") if x.strip()])
    for s in a.schemes.split(","):
        s = s.strip()
        if s and s not in J_SCHEMES and len(s.split("/")) != 4:
            raise SystemExit(f"--schemes: {s!r} is neither a name in {list(J_SCHEMES)} nor a/b/c/d")
    if a.quick:
        a.max_rows = a.max_rows or 20000
        a.sample_frac = a.sample_frac or 0.03
        a.epochs = min(a.epochs, 3)
        a.deep_epochs = min(a.deep_epochs, 3)
        a.extra_rows = min(a.extra_rows, 40_000)
        a.extra_benign_cap = min(a.extra_benign_cap, 20_000)
        a.extra_min_family = min(a.extra_min_family, 100)
        a.host_trials = min(a.host_trials, 300)
        a.results_dir += "_quick"
        a.models_dir += "_quick"
    a.reduced = bool(a.quick or a.max_rows or a.sample_frac)
    return a


def seed_all(seed, args):
    if args is not None and getattr(args, "no_global_seed", False):
        return
    random.seed(int(seed))
    c8.seed_everything(seed)


# =============================================================================================
# data
# =============================================================================================
def _subsample_idx(n, k, rng):
    return np.sort(rng.choice(n, size=min(n, k), replace=False)) if k < n else np.arange(n)


def subsample_D(D, max_rows, seed=42, min_benign=80):
    """Testing only. Same rule as exp11 subsample_splits (fraction from val + test = 40% of the data),
    extended to the training attack pool and the hold-out set."""
    n_tot = (len(D["X_val"]) + len(D["X_test"])) / 0.4
    frac = min(1.0, max_rows / max(n_tot, 1.0))
    if frac >= 1.0:
        return D
    rng = np.random.default_rng(seed)
    out = dict(D)
    i = _subsample_idx(len(D["X_tr_ben"]), max(200, int(round(frac * len(D["X_tr_ben"])))), rng)
    out["X_tr_ben"] = D["X_tr_ben"][i]
    i = _subsample_idx(len(D["X_tr_att"]), max(100, int(round(frac * len(D["X_tr_att"])))), rng)
    out["X_tr_att"] = D["X_tr_att"][i]
    if D.get("fam_tr_att") is not None:
        out["fam_tr_att"] = np.asarray(D["fam_tr_att"])[i]
    for part in ("val", "test"):
        y = np.asarray(D[f"y_{part}"])
        keep = []
        for cls in (0, 1):
            ii = np.where(y == cls)[0]
            k = min(len(ii), max(int(round(frac * len(ii))), min_benign if cls == 0 else 20))
            keep.append(rng.choice(ii, size=k, replace=False))
        keep = np.sort(np.concatenate(keep))
        out[f"X_{part}"] = D[f"X_{part}"][keep]
        out[f"y_{part}"] = y[keep]
        if D.get(f"fam_{part}") is not None:
            out[f"fam_{part}"] = np.asarray(D[f"fam_{part}"])[keep]
    if D.get("X_h") is not None:
        i = _subsample_idx(len(D["X_h"]), max(200, int(round(frac * len(D["X_h"])))), rng)
        out["X_h"], out["y_h"] = D["X_h"][i], np.asarray(D["y_h"])[i]
        if D.get("fam_h") is not None:
            out["fam_h"] = np.asarray(D["fam_h"])[i]
    print(f"[exp12] SUBSAMPLE (testing only): train benign {len(out['X_tr_ben'])} + attack pool {len(out['X_tr_att'])} | "
          f"val {len(out['X_val'])} | test {len(out['X_test'])}" +
          (f" | hold-out {len(out['X_h'])}" if out.get("X_h") is not None else ""))
    return out


def categorical_features(artifacts_dir):
    p = os.path.join(artifacts_dir, "label_encoders.joblib")
    if os.path.exists(p):
        import joblib
        try:
            return set(joblib.load(p).keys())
        except Exception:
            pass
    return set()


def release_path(name, args):
    r = c8.resolve_dataset_dir(args.data_root, name)
    if r is None:
        raise FileNotFoundError(f"{name} not found under --data_root {args.data_root} "
                                f"(tried {c8.DATA_DIR_CANDIDATES.get(name)}); it holds {c8.list_dir(args.data_root)}")
    return str(r)


_DATA_CACHE = {}


def get_data(name, args, split="random", holdout=None, family_column=None):
    """Returns D (see exp12_datasets.prepare_dataset) for any dataset/split; release datasets with the random
    split go through the release's run_preprocessing (ae_contamination = 1 keeps every training attack row,
    the benign training rows are then exactly the release's X_ae_train), hold-outs through exp2."""
    key = (name, split, tuple(holdout or ()), family_column)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    cache_dir = os.path.join(args.results_dir, "extra_data")
    mdir = os.path.join(args.models_dir, "prep", f"{name}_{split}" + ("_ho_" + "_".join(holdout) if holdout else ""))
    os.makedirs(mdir, exist_ok=True)
    man = None
    if name in RELEASE and split == "random" and not holdout:
        splits, feat = run_preprocessing(data_path=release_path(name, args), artifacts_dir=mdir, results_dir=mdir,
                                         ae_contamination=1.0, fit_scope=args.fit_scope)
        ytr = np.asarray(splits["y_ae_train"]).astype(int)
        D = {"X_tr_ben": splits["X_ae_train"][ytr == 0], "X_tr_att": splits["X_ae_train"][ytr == 1], "fam_tr_att": None,
             "X_val": splits["X_val"], "y_val": np.asarray(splits["y_val"]).astype(int),
             "X_test": splits["X_test"], "y_test": np.asarray(splits["y_test"]).astype(int), "feature_names": list(feat),
             "report": {"split": "random (release run_preprocessing, seed 42)", "fit_scope": args.fit_scope}}
    elif name in RELEASE and split == "random" and holdout:
        import exp2_family_holdout as h
        fam_col = family_column or DEFAULT_HOLDOUTS[name][0]
        ns = SimpleNamespace(data_path=release_path(name, args), dataset_name=name, family_column=fam_col,
                             list_families=False, prefixes=[x.lower() for x in holdout], holdout_name="_".join(holdout),
                             ae_contamination=1.0, fusion_mode="v2")
        splits, X_h, y_h, meta = h.build_holdout_splits(ns, mdir)
        ytr = np.asarray(splits["y_ae_train"]).astype(int)
        D = {"X_tr_ben": splits["X_ae_train"][ytr == 0], "X_tr_att": splits["X_ae_train"][ytr == 1], "fam_tr_att": None,
             "X_val": splits["X_val"], "y_val": np.asarray(splits["y_val"]).astype(int),
             "X_test": splits["X_test"], "y_test": np.asarray(splits["y_test"]).astype(int),
             "X_h": X_h, "y_h": np.asarray(y_h).astype(int), "feature_names": None,
             "report": {"split": "random (exp2 hold-out protocol, seed 42)", **meta, "fit_scope": "all"}}
    else:
        if name in RELEASE:
            df = xd.load_release_canonical(name, release_path(name, args))
        else:
            df, man = xd.load_extra(name, args, cache_dir)
        D = xd.prepare_dataset(df, split=split, fit_scope=args.extra_fit_scope, artifacts_dir=mdir,
                               holdout_prefixes=holdout, host_kw={"n_trials": args.host_trials})
    D["categorical"] = categorical_features(mdir)
    D["sample_manifest"] = man
    D["artifacts_dir"] = mdir
    if args.max_rows:
        D = subsample_D(D, args.max_rows)
    D["report"]["n_train_benign_used"] = int(len(D["X_tr_ben"]))
    D["report"]["n_val_used"], D["report"]["n_test_used"] = int(len(D["X_val"])), int(len(D["X_test"]))
    c8.write_json(os.path.join(args.results_dir, "manifests",
                               f"{name}_{split}" + ("_ho_" + "_".join(holdout) if holdout else "") + f"{args.tag}.json"),
                  {"dataset": name, "split": split, "holdout": holdout, "report": D["report"], "sample_manifest": man,
                   "n_features": int(D["X_val"].shape[1]), "categorical": sorted(D["categorical"])})
    _DATA_CACHE.clear()
    _DATA_CACHE[key] = D
    return D


# =============================================================================================
# AURA: fit and the V2_conf model with one ingredient changeable
# =============================================================================================
def fit_aura(X_train, X_val, y_val, args, seed, mdir):
    sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
    seed_all(seed, args)
    t0 = time.time()
    model, device, km, disc = exp7.fit_representation(X_train, X_val[sel_idx], np.asarray(y_val)[sel_idx], args, seed, mdir)
    return {"model": model, "device": device, "km": km, "disc": disc, "sel_idx": sel_idx, "cal_idx": cal_idx,
            "fit_s": time.time() - t0}


def signals(F, X):
    return core.raw_signals(F["model"], F["device"], F["km"], F["disc"], X)


def composite_w(y, s, jw):
    """core.composite with weights jw (same formula and operation order; jw = COMPOSITE gives core.composite)."""
    a, b, c, d = jw
    mf, _ = core.best_macro_f1(y, s)
    roc = core.roc_auc_score(y, s)
    pr = core.average_precision_score(y, s)
    fpr, tpr, _ = core.roc_curve(y, s)
    de = float(np.min(0.5 * (fpr + 1 - tpr)))
    return a * mf + b * roc + c * pr + d * (1 - de)


def search_weights_w(sig_val, y_val, jw, seed, cap=200_000):
    if jw is None or tuple(jw) == tuple(core.COMPOSITE):
        return core.search_weights(sig_val, y_val, active=COMPONENTS, objective="composite", seed=seed)
    sel = core._subsample(np.asarray(y_val), cap, seed)
    yv = np.asarray(y_val)[sel]
    sv = {k: sig_val[k][sel] for k in COMPONENTS}
    best, best_w = -np.inf, None
    for w in core.simplex_grid(list(COMPONENTS)):
        val = composite_w(yv, core.fuse(sv, w), jw)
        if val > best + 1e-12:
            best, best_w = val, w
    return best_w, float(best)


def aura_block(raw_val, y_val, tests, seed, cal_idx, alphas, inv=None, jw=None, extra_refs=None, want_S=True,
               keep_p=None):
    """The release V2_conf model (Fisher evidences, weights by J on V_sel, S threshold on the whole validation
    window, final reference B) with the orientation (inv) and the objective weights (jw) replaceable and with
    optional extra final references (B plus attack rows). tests: name -> (raw signals, y)."""
    y_all = np.asarray(y_val).astype(int)
    cal_idx = np.asarray(cal_idx)
    sel_idx = np.setdiff1d(np.arange(len(y_all)), cal_idx)
    raw_sel = {k: raw_val[k][sel_idx] for k in COMPONENTS}
    y_sel = y_all[sel_idx]
    inv_used = core.orientation_from_val(raw_sel, y_sel) if inv is None else {k: bool(inv[k]) for k in COMPONENTS}
    ia, ib = c8.ab_halves(cal_idx, seed)
    cs = core.ConformalSpace(raw_val, inv_used, ia, ib)
    w, j = search_weights_w(cs.evidence(raw_sel), y_sel, jw, seed)
    thr = fit_thresholds_supervised(core.fuse(cs.evidence(raw_val), w), y_all)
    cs.fit_T(w)
    refs = {"B": (cs.refB, 0)}
    for name, raw_x in (extra_refs or {}).items():
        Tx = core.fuse(cs.evidence(raw_x), w)
        refs[name] = (np.sort(np.r_[cs.refB, Tx]), int(len(Tx)))
    base = {"w_" + k: float(w[k]) for k in COMPONENTS}
    base.update({"inv_" + k: bool(inv_used[k]) for k in COMPONENTS})
    base.update({"val_J": j, "n_ref_A": int(len(ia)), "n_ref_B": int(len(ib)), "method": "AURA"})
    rows = []
    for t, (raw_t, yt) in tests.items():
        yt = np.asarray(yt).astype(int)
        T = core.fuse(cs.evidence(raw_t), w)
        ev = c8.ScoreEval(yt, T)
        tb = {**base, "test": t, "n_test": int(len(yt)), "n_test_benign": int((yt == 0).sum()),
              "n_test_attack": int((yt == 1).sum())}
        if want_S:
            rows.append({**tb, "variant": "AURA_S", "rule": "S", "ref": "val", "threshold": float(thr["suspicious"]),
                         **ev.metrics(decide(T, thr)[0])})
        for rname, (ref, n_att) in refs.items():
            p = core.ConformalSpace.pvalue(T, ref)
            if keep_p is not None and rname == "B":
                keep_p[t] = (T, p)
            for a in alphas:
                rows.append({**tb, "variant": f"AURA_{c8.alpha_tag(a)}" + ("" if rname == "B" else f"_{rname}"),
                             "rule": "C", "ref": "B" if rname == "B" else "B_contam", "alpha": float(a),
                             "n_ref": int(len(ref)), "n_ref_attack": n_att, **ev.metrics((p <= a).astype(int))})
    return rows, {"inv": inv_used, "w": w, "J": j, "cs": cs, "ia": ia, "ib": ib, "sel_idx": sel_idx}


def crosscheck(rows, raw_val, y_val, tests, seed, cal_idx):
    core_rows, _ = core.evaluate_variants(raw_val, y_val, tests, seed, recal=None, with_ablation=False, cal_idx=cal_idx)
    cmap = {(r["variant"], r["test"]): r for r in core_rows}
    worst, n = 0.0, 0
    for r in rows:
        if r.get("ref") not in ("B", "val"):
            continue
        v = "V2_conf_S" if r["rule"] == "S" else f"V2_conf_{c8.alpha_tag(r['alpha'])}"
        if (v, r["test"]) not in cmap:
            continue
        for k in ("macro_f1", "recall", "precision", "roc_auc", "benign_fpr", "w_r", "w_c", "w_d", "w_x"):
            a, b = float(r[k]), float(cmap[(v, r["test"])][k])
            if np.isfinite(a) or np.isfinite(b):
                worst = max(worst, abs(a - b)); n += 1
    print(f"[exp12] cross-check AURA rows vs core.evaluate_variants V2_conf ({n} numbers): max|diff| = {worst:.2e}"
          + ("" if worst <= 1e-9 else "   <-- NOT IDENTICAL"))
    return worst


# =============================================================================================
# baselines under the S rule and the same conformal rule
# =============================================================================================
def fit_baseline(name, args, seed, X_train):
    seed_all(seed, args)
    det, src = c8.make_baseline(name, args, seed)
    t0 = time.time()
    det.fit(X_train)
    return det, time.time() - t0


def score_many(det, arrays):
    """arrays: dict name -> X. ECOD_JOINT scores everything in ONE call (one score function)."""
    names = list(arrays)
    if getattr(det, "joint", False):
        s = det.score(np.vstack([arrays[n] for n in names]))
        out, i = {}, 0
        for n in names:
            out[n] = s[i:i + len(arrays[n])]; i += len(arrays[n])
        return out
    return {n: det.score(arrays[n]) for n in names}


def baseline_rows(name, s_val, y_val, tests, seed, cal_idx, alphas, s_extra=None):
    """c8.single_score_rules (S; C against B and against A u B) + optional B-contaminated references.
    tests: name -> (score, y); s_extra: refname -> score of the attack rows added to B."""
    y_all = np.asarray(y_val).astype(int)
    sel_idx = np.setdiff1d(np.arange(len(y_all)), cal_idx)
    ia, ib = c8.ab_halves(cal_idx, seed)
    s_val = c8.sanitize(s_val)[0]
    inv = c8.orientation_single(s_val, y_all, sel_idx, name=name)
    rows8, _ = c8.single_score_rules("x", seed, name, name, "baseline", "raw", s_val, y_all, tests, sel_idx, cal_idx,
                                     ia, ib, alphas, invert=inv)
    keep = [c for c in COLUMNS if c not in ("setting", "seed", "group")]
    rows = [{k: r.get(k, np.nan) for k in keep if k in r} for r in rows8]
    for r in rows:
        r["n_ref_attack"] = 0
        r["n_ref_B"] = int(len(ib)); r["n_ref_A"] = int(len(ia))
        r["n_test_attack"] = r["n_test"] - r["n_test_benign"]
    if s_extra:
        o = (lambda v: -v) if inv else (lambda v: v)
        refB = o(s_val)[ib]
        for rname, sx in s_extra.items():
            ref = np.sort(np.r_[refB, o(c8.sanitize(sx)[0])])
            for t, (st_, yt) in tests.items():
                sc = o(c8.sanitize(st_)[0]); yt = np.asarray(yt).astype(int)
                ev = c8.ScoreEval(yt, sc)
                p = core.ConformalSpace.pvalue(sc, ref)
                for a in alphas:
                    rows.append({"test": t, "method": name, "variant": f"{name}_{c8.alpha_tag(a)}_{rname}", "rule": "C",
                                 "ref": "B_contam", "alpha": float(a), "invert": bool(inv), "n_ref": int(len(ref)),
                                 "n_ref_attack": int(len(sx)), "n_ref_B": int(len(ib)), "n_test": int(len(yt)),
                                 "n_test_benign": int((yt == 0).sum()), "n_test_attack": int((yt == 1).sum()),
                                 **ev.metrics((p <= a).astype(int))})
    return rows


# =============================================================================================
# output helpers
# =============================================================================================
class Out:
    def __init__(self, args, name, columns=COLUMNS):
        self.args = args
        self.path = os.path.join(args.results_dir, f"security_{name}_per_seed{args.tag}.csv")
        self.csv = c8.ResumableCSV(self.path, columns)

    def is_done(self, setting, seed, group):
        return self.csv.is_done(setting, seed, group)

    def write(self, setting, seed, group, rows, common, t0):
        dt = time.time() - t0
        for r in rows:
            for k, v in common.items():
                r.setdefault(k, v)
            r.update({"setting": setting, "seed": int(seed), "group": group, "group_s": dt,
                      "device": c8.device_name(), "quick": int(self.args.reduced)})
        self.csv.append(setting, seed, group, rows)
        for r in rows:
            if r.get("rule") == "S" or (r.get("rule") == "C" and abs(float(r.get("alpha", 0)) - 0.05) < 1e-12
                                        and r.get("ref") in ("B", "B_contam")):
                extra = " ".join(f"{k}={r[k]}" for k in ("contam_train", "contam_ref", "orientation", "jscheme", "lam",
                                                         "feat_set", "target") if k in r and not _isnan(r[k]))
                print(f"      {r['variant']:28s} {str(r['test']):10s} {extra:38s} MacroF1={float(r['macro_f1']):.4f} "
                      f"recall={float(r['recall']):.4f} FPR={float(r['benign_fpr']):.4f}")


def _isnan(v):
    return v is None or (isinstance(v, float) and not np.isfinite(v))


def config_guard(args):
    path = os.path.join(args.results_dir, f"run_config_exp12_{args.command}{args.tag}.json")
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update({"device": c8.device_name(), "torch": c8.torch.__version__, "numpy": np.__version__,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    keys = ("epochs", "batch_size", "latent_dim", "fit_scope", "extra_fit_scope", "max_rows", "sample_frac",
            "k_clusters", "alphas", "extra_rows", "extra_benign_cap", "extra_min_family", "extra_sample_seed",
            "keep_dst_port", "centroid_k", "nn_reference_cap", "controllable_config", "deep_epochs")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
            diff = [k for k in keys if old.get(k) != cfg.get(k)]
            if diff:
                raise SystemExit(f"[exp12] {args.results_dir} holds exp12 {args.command} results made with other settings: "
                                 + ", ".join(f"{k}: {old.get(k)} -> {cfg.get(k)}" for k in diff)
                                 + "\n        Use another --tag or --results_dir.")
        except (ValueError, OSError):
            pass
    c8.write_json(path, cfg)


def fmt(rows, key="recall"):
    return " ".join(f"{float(r[key]):.3f}" for r in rows)


# =============================================================================================
# 1. contamination
# =============================================================================================
def contaminate(D, c, seed):
    """Training set with attack rate c = n_att / (n_att + n_benign); returns (X, injected positions in X_tr_att)."""
    n_b = len(D["X_tr_ben"])
    if c <= 0:
        return D["X_tr_ben"], np.array([], dtype=int)
    n_inj = int(round(c / (1.0 - c) * n_b))
    pool = len(D["X_tr_att"])
    if n_inj > pool:
        print(f"[exp12] WARNING: rate {c} needs {n_inj} attack rows, the training split has {pool}; using all")
        n_inj = pool
    rng = np.random.default_rng([int(seed), 4242, int(round(c * 1e4))])
    inj = np.sort(rng.choice(pool, size=n_inj, replace=False))
    X = np.vstack([D["X_tr_ben"], D["X_tr_att"][inj]])
    X = X[rng.permutation(len(X))]
    return X, inj


def cmd_contamination(args, out, failures):
    for dname in args.dataset_list:
        groups = lambda c: [f"c{c:g}:AURA"] + [f"c{c:g}:{b}" for b in args.baseline_list]
        if all(out.is_done(dname, s, g) for s in args.seed_list for c in args.rate_list for g in groups(c)):
            print(f"[exp12] contamination {dname}: everything requested is done -- skipped."); continue
        try:
            D = get_data(dname, args)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"contamination {dname} data", ex)); continue
        y_val, y_test = D["y_val"], D["y_test"]
        for seed in args.seed_list:
            sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
            ia, ib = c8.ab_halves(cal_idx, seed)
            for c in args.rate_list:
                need = [g for g in groups(c) if not out.is_done(dname, seed, g)]
                if not need:
                    continue
                try:
                    X_tr, inj = contaminate(D, c, seed)
                    # attack rows for the contaminated reference: training-split attacks NOT injected
                    rest = np.setdiff1d(np.arange(len(D["X_tr_att"])), inj)
                    rest = np.random.default_rng([int(seed), 777, int(round(c * 1e4))]).permutation(rest)
                    ref_rates = sorted(set([c] + ([r for r in args.rate_list] if (c == 0 and not args.no_b_grid) else [])) - {0.0})
                    kb = {r: int(round(r * len(ib) / (1.0 - r))) for r in ref_rates}
                    X_ex = D["X_tr_att"][rest[:max(kb.values())]] if kb else None
                    common = {"experiment": "contamination", "split": "random", "contam_train": float(c),
                              "n_train": int(len(X_tr)), "n_train_attack": int(len(inj)), "fit_scope": args.fit_scope}
                    mdir = os.path.join(args.models_dir, "contamination", dname, f"c{c:g}")
                    print(f"\n[exp12] contamination {dname} seed {seed} c={c:g}: train {len(X_tr)} rows "
                          f"({len(inj)} attacks), B {len(ib)} + up to {max(kb.values()) if kb else 0} attack rows")
                    if f"c{c:g}:AURA" in need:
                        t0 = time.time()
                        F = fit_aura(X_tr, D["X_val"], y_val, args, seed, mdir)
                        raw_val = signals(F, D["X_val"])
                        tests = {"test": (signals(F, D["X_test"]), y_test)}
                        raw_ex = signals(F, X_ex) if X_ex is not None else None
                        extra = {f"Bc{r:g}": {k: raw_ex[k][:kb[r]] for k in COMPONENTS} for r in ref_rates} if kb else None
                        rows, info = aura_block(raw_val, y_val, tests, seed, cal_idx, args.alpha_list, extra_refs=extra)
                        for r in rows:
                            r["contam_ref"] = float(re.sub(r".*_Bc", "", r["variant"])) if r["ref"] == "B_contam" else 0.0
                        if args.crosscheck:
                            crosscheck(rows, raw_val, y_val, tests, seed, cal_idx)
                        d = F["disc"]
                        out.write(dname, seed, f"c{c:g}:AURA", rows,
                                  {**common, "discovery": d["method"], "raw_discovery": d["raw_method"],
                                   "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"]}, t0)
                        del F; c8.free_memory()
                    for b in args.baseline_list:
                        g = f"c{c:g}:{b}"
                        if g not in need:
                            continue
                        t0 = time.time()
                        det, fs = fit_baseline(b, args, seed, X_tr)
                        arr = {"val": D["X_val"], "test": D["X_test"]}
                        if X_ex is not None:
                            arr["ex"] = X_ex
                        S = score_many(det, arr)
                        sx = {f"Bc{r:g}": S["ex"][:kb[r]] for r in ref_rates} if kb else None
                        rows = baseline_rows(b, S["val"], y_val, {"test": (S["test"], y_test)}, seed, cal_idx,
                                             args.alpha_list, s_extra=sx)
                        for r in rows:
                            r["contam_ref"] = float(re.sub(r".*_Bc", "", r["variant"])) if r.get("ref") == "B_contam" else 0.0
                        out.write(dname, seed, g, rows, {**common, "fit_s": fs}, t0)
                        del det; c8.free_memory()
                except KeyboardInterrupt:
                    raise
                except Exception as ex:
                    failures.append(c8.log_failure(args.results_dir, f"contamination {dname} seed {seed} c={c}", ex))


# =============================================================================================
# 2. orientation on unseen families
# =============================================================================================
def holdout_plan(args, dname):
    fam_col, fams = DEFAULT_HOLDOUTS.get(dname, (None, []))
    if args.holdouts:
        fams = [f.strip() for f in args.holdouts.split(",") if f.strip()]
    if args.family_column:
        fam_col = args.family_column
    return fam_col, [[x.strip().lower() for x in f.split("+") if x.strip()] for f in fams]


def cmd_orientation(args, out, failures):
    for dname in args.dataset_list:
        fam_col, plan = holdout_plan(args, dname)
        for prefixes in plan:
            setting = f"{dname}/{'+'.join(prefixes)}"
            if all(out.is_done(setting, s, "orientation") for s in args.seed_list):
                print(f"[exp12] orientation {setting}: done -- skipped."); continue
            try:
                D = get_data(dname, args, holdout=prefixes, family_column=fam_col if dname in RELEASE else None)
            except Exception as ex:
                failures.append(c8.log_failure(args.results_dir, f"orientation {setting} data", ex)); continue
            for seed in args.seed_list:
                if out.is_done(setting, seed, "orientation"):
                    continue
                try:
                    t0 = time.time()
                    mdir = os.path.join(args.models_dir, "orientation", setting.replace("/", "_"))
                    F = fit_aura(D["X_tr_ben"], D["X_val"], D["y_val"], args, seed, mdir)
                    raw_val = signals(F, D["X_val"])
                    tests = {"test": (signals(F, D["X_test"]), D["y_test"]), "holdout": (signals(F, D["X_h"]), D["y_h"])}
                    rows = []
                    for orient, inv in (("learned", None), ("fixed_plus1", {k: False for k in COMPONENTS})):
                        rr, info = aura_block(raw_val, D["y_val"], tests, seed, F["cal_idx"], args.alpha_list, inv=inv)
                        for r in rr:
                            r["orientation"] = orient
                            r["variant"] = r["variant"] + ("" if orient == "learned" else "_sigma+1")
                        rows += rr
                        if orient == "learned" and args.crosscheck:
                            crosscheck(rr, raw_val, D["y_val"], tests, seed, F["cal_idx"])
                    d = F["disc"]
                    out.write(setting, seed, "orientation", rows,
                              {"experiment": "orientation", "split": "random", "holdout": "+".join(prefixes),
                               "discovery": d["method"], "raw_discovery": d["raw_method"],
                               "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"],
                               "fit_scope": D["report"].get("fit_scope"), "n_train": int(len(D["X_tr_ben"]))}, t0)
                    del F; c8.free_memory()
                except KeyboardInterrupt:
                    raise
                except Exception as ex:
                    failures.append(c8.log_failure(args.results_dir, f"orientation {setting} seed {seed}", ex))


# =============================================================================================
# 3. J weights
# =============================================================================================
def candidate_scores(F, X):
    """Every latent candidate (as compute_threat_discovery) and every raw-view candidate, plus r and c."""
    model, device, km, disc = F["model"], F["device"], F["km"], F["disc"]
    r = np.asarray(compute_reconstruction_error(model, X, device), float)
    Z = extract_latent(model, X, device)
    cdist, _ = compute_cluster_distance(km, Z)
    out = td.compute_threat_discovery(Z, disc, X=X)
    lat = {m_: np.asarray(out[m_ + "_score"], float) for m_ in td.DISCOVERY_METHODS}
    ri = disc["raw_infos"]
    raw = {"lunar_raw": td._lunar_score(X, ri["lunar_raw"])["combined"],
           "iforest_raw": td._iforest_raw_score(X, ri["iforest_raw"])["combined"],
           "knn_raw": td._knn_score(X, ri["knn_raw"])["combined"]}
    return {"r": r, "c": np.asarray(cdist, float), "lat": lat, "raw": {k: np.asarray(v, float) for k, v in raw.items()}}


def parse_scheme(s):
    if s in J_SCHEMES:
        return s, tuple(float(x) for x in J_SCHEMES[s])
    w = tuple(float(x) for x in s.split("/"))
    return "w" + "_".join(f"{x:g}" for x in w), w


def select_by_J(metrics_by_cand, order, jw):
    best, best_j = None, -1.0
    for name in order:
        if name not in metrics_by_cand:
            continue
        m_ = metrics_by_cand[name]
        j = jw[0] * m_["macro_f1"] + jw[1] * m_["roc_auc"] + jw[2] * m_["pr_auc"] + jw[3] * (1.0 - m_["detection_error"])
        if j > best_j:
            best, best_j = name, j
    return best, best_j


def cmd_jweights(args, out, failures):
    schemes = [parse_scheme(s.strip()) for s in args.schemes.split(",") if s.strip()]
    for dname in args.dataset_list:
        if all(out.is_done(dname, s, f"J:{n}") for s in args.seed_list for n, _ in schemes):
            print(f"[exp12] jweights {dname}: done -- skipped."); continue
        try:
            D = get_data(dname, args)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"jweights {dname} data", ex)); continue
        y_val, y_test = D["y_val"], D["y_test"]
        for seed in args.seed_list:
            todo = [(n, w) for n, w in schemes if not out.is_done(dname, seed, f"J:{n}")]
            if not todo:
                continue
            try:
                mdir = os.path.join(args.models_dir, "jweights", dname)
                F = fit_aura(D["X_tr_ben"], D["X_val"], y_val, args, seed, mdir)
                CV, CT = candidate_scores(F, D["X_val"]), candidate_scores(F, D["X_test"])
                sel = F["sel_idx"]
                y_sel = y_val[sel]
                met_lat = {k: td._composite_objective_on_validation(v[sel], y_sel)[1] for k, v in CV["lat"].items()}
                met_raw = {k: td._composite_objective_on_validation(v[sel], y_sel)[1] for k, v in CV["raw"].items()}
                rel_sig = signals(F, D["X_val"][:2000])
                for n, jw in todo:
                    t0 = time.time()
                    seed_all(seed, args)
                    lat, _ = select_by_J(met_lat, td.DISCOVERY_METHODS, jw)
                    raw, _ = select_by_J(met_raw, td.RAW_METHODS, jw)
                    sv = {"r": CV["r"], "c": CV["c"], "d": CV["lat"][lat], "x": CV["raw"][raw]}
                    st = {"r": CT["r"], "c": CT["c"], "d": CT["lat"][lat], "x": CT["raw"][raw]}
                    check = ""
                    if tuple(jw) == tuple(core.COMPOSITE):
                        same = (lat == F["disc"]["method"]) and (raw == F["disc"]["raw_method"])
                        dmax = max(float(np.max(np.abs(sv[k][:2000] - rel_sig[k]))) for k in COMPONENTS)
                        check = f"selection {'==' if same else '!='} fit; signals max|diff| {dmax:.1e}"
                        print(f"[exp12] release scheme: {check}")
                    tests = {"test": (st, y_test)}
                    rows, info = aura_block(sv, y_val, tests, seed, F["cal_idx"], args.alpha_list, jw=jw)
                    if args.crosscheck and tuple(jw) == tuple(core.COMPOSITE):
                        crosscheck(rows, sv, y_val, tests, seed, F["cal_idx"])
                    out.write(dname, seed, f"J:{n}", rows,
                              {"experiment": "jweights", "split": "random", "jscheme": n,
                               "j_weights": "/".join(f"{x:g}" for x in jw), "discovery": lat, "raw_discovery": raw,
                               "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"], "selection_check": check,
                               "fit_scope": args.fit_scope}, t0)
                del F, CV, CT; c8.free_memory()
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                failures.append(c8.log_failure(args.results_dir, f"jweights {dname} seed {seed}", ex))


# =============================================================================================
# 4. evasion (feature-space mimicry)
# =============================================================================================
def controllable_idx(dname, names, categorical, args):
    cfg = CONTROLLABLE
    if args.controllable_config:
        with open(args.controllable_config, "r", encoding="utf-8") as f:
            cfg = {**CONTROLLABLE, **json.load(f)}
    names_l = [str(n).strip().lower() for n in names]
    cat = {str(c).strip().lower() for c in categorical}
    numeric = [i for i, n in enumerate(names_l) if n not in cat]
    pats = cfg.get(dname)
    if pats:
        ctrl = [i for i in numeric if any(re.fullmatch(p, names_l[i]) for p in pats)]
    else:
        ctrl = [i for i in numeric if any(re.fullmatch(p, names_l[i]) for p in GENERIC_CONTROLLABLE)
                and not re.fullmatch(GENERIC_EXCLUDE, names_l[i])]
    return {"attacker": ctrl, "all": numeric}, [names_l[i] for i in ctrl]


def evasion_targets(D, X_att, kind, args, seed):
    Xb = D["X_tr_ben"]
    rng = np.random.default_rng([int(seed), 99])
    if len(Xb) > args.nn_reference_cap:
        Xb = Xb[np.sort(rng.choice(len(Xb), args.nn_reference_cap, replace=False))]
    if kind == "nn":
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=1).fit(Xb)
        return Xb[nn.kneighbors(X_att, return_distance=False)[:, 0]]
    if kind == "centroid":
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=min(args.centroid_k, len(Xb)), random_state=int(seed), n_init=3,
                             batch_size=1024).fit(Xb)
        lab_b = km.labels_
        cents = np.vstack([Xb[lab_b == j].mean(axis=0) if (lab_b == j).any() else km.cluster_centers_[j]
                           for j in range(km.n_clusters)])
        return cents[km.predict(X_att)]
    raise ValueError(kind)


def cmd_evasion(args, out, failures):
    methods = ["AURA"] + list(args.baseline_list)
    for dname in args.dataset_list:
        if all(out.is_done(dname, s, m_) for s in args.seed_list for m_ in methods):
            print(f"[exp12] evasion {dname}: done -- skipped."); continue
        try:
            D = get_data(dname, args)
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"evasion {dname} data", ex)); continue
        names = D.get("feature_names") or [f"f{i}" for i in range(D["X_val"].shape[1])]
        sets, ctrl_names = controllable_idx(dname, names, D["categorical"], args)
        print(f"[exp12] evasion {dname}: attacker-controllable features ({len(ctrl_names)}): {ctrl_names}")
        c8.write_json(os.path.join(args.results_dir, "manifests", f"evasion_features_{dname}{args.tag}.json"),
                      {"dataset": dname, "attacker": ctrl_names, "n_all_numeric": len(sets["all"]),
                       "categorical": sorted(D["categorical"])})
        y_val, y_test = D["y_val"], D["y_test"]
        ben, att = np.where(y_test == 0)[0], np.where(y_test == 1)[0]
        X_ben, X_att = D["X_test"][ben], D["X_test"][att]
        y_cat = np.r_[np.zeros(len(ben), int), np.ones(len(att), int)]
        for seed in args.seed_list:
            todo = [m_ for m_ in methods if not out.is_done(dname, seed, m_)]
            if not todo:
                continue
            try:
                # perturbed attack sets (independent of the detector: black-box attacker)
                pert = {}
                for tgt in args.target_list:
                    B = evasion_targets(D, X_att, tgt, args, seed)
                    for fs in args.featset_list:
                        idx = sets[fs]
                        for lam in args.lam_list:
                            if lam == 0 and (tgt != args.target_list[0] or fs != args.featset_list[0]):
                                continue            # lam = 0 is the clean attack set: evaluated once
                            Xp = X_att.copy()
                            if lam > 0 and idx:
                                Xp[:, idx] = (1.0 - lam) * X_att[:, idx] + lam * B[:, idx]
                            pert[(tgt, fs, lam)] = Xp
                keyname = {k: f"lam{k[2]:g}|{k[0]}|{k[1]}" for k in pert}
                for m_ in todo:
                    t0 = time.time()
                    common = {"experiment": "evasion", "split": "random", "fit_scope": args.fit_scope,
                              "n_train": int(len(D["X_tr_ben"]))}
                    if m_ == "AURA":
                        F = fit_aura(D["X_tr_ben"], D["X_val"], y_val, args, seed,
                                     os.path.join(args.models_dir, "evasion", dname))
                        raw_val = signals(F, D["X_val"])
                        sb = signals(F, X_ben)
                        tests = {}
                        for k, Xp in pert.items():
                            sa = signals(F, Xp)
                            tests[keyname[k]] = ({c_: np.r_[sb[c_], sa[c_]] for c_ in COMPONENTS}, y_cat)
                        rows, _ = aura_block(raw_val, y_val, tests, seed, F["cal_idx"], args.alpha_list)
                        d = F["disc"]
                        common.update({"discovery": d["method"], "raw_discovery": d["raw_method"],
                                       "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"]})
                        del F
                    else:
                        _, cal_idx = core.sel_cal_split(y_val, seed)
                        det, fs_ = fit_baseline(m_, args, seed, D["X_tr_ben"])
                        arr = {"val": D["X_val"], "ben": X_ben, **{keyname[k]: Xp for k, Xp in pert.items()}}
                        S = score_many(det, arr)
                        tests = {keyname[k]: (np.r_[S["ben"], S[keyname[k]]], y_cat) for k in pert}
                        rows = baseline_rows(m_, S["val"], y_val, tests, seed, cal_idx, args.alpha_list)
                        common["fit_s"] = fs_
                        del det
                    for r in rows:
                        lam_s, tgt, fs = str(r["test"]).split("|")
                        r.update({"lam": float(lam_s[3:]), "target": tgt, "feat_set": fs,
                                  "n_ctrl": len(sets[fs]) if float(lam_s[3:]) > 0 else 0})
                    rows = [r for r in rows if r.get("ref") != "AB"]
                    out.write(dname, seed, m_, rows, common, t0)
                    c8.free_memory()
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                failures.append(c8.log_failure(args.results_dir, f"evasion {dname} seed {seed}", ex))


# =============================================================================================
# 5. alarms per day / hour (day-ordered CICIDS2017)
# =============================================================================================
def _chrono_file_key(name):
    n = name.lower()
    k = 0.0 if "morning" in n else (1.0 if "afternoon" in n else 0.5)
    if "portscan" in n:
        k += 0.1
    elif "ddos" in n:
        k += 0.2
    return k


TRAFFICLABELLING_EXTRA = ("flow id", "source ip", "source port", "destination ip", "protocol")


def _mlcve_schema(df):
    """The TrafficLabelling (GeneratedLabelledFlows) per-day files are the MachineLearningCVE files plus Flow ID,
    Source IP, Source Port, Destination IP, Protocol and Timestamp, and Thursday-Afternoon holds empty rows.
    Drop the extra identifier columns (the Timestamp is read first and then dropped by the release preprocessing)
    and the rows without a label, so that the feature set is the paper's. MachineLearningCVE files are unchanged."""
    drop = [c for c in df.columns if c.strip().lower() in TRAFFICLABELLING_EXTRA]
    lc = next((c for c in df.columns if c.strip().lower() == "label"), None)
    n0 = len(df)
    if lc is not None:
        lab = df[lc].astype(str).str.strip()
        df = df[df[lc].notna() & (lab != "") & (lab.str.lower() != "nan")]
    return df.drop(columns=drop), n0 - len(df)


def load_days_meta(ns, ts_12h_fix=True, mlcve_schema=True):
    """exp3_temporal_cicids2017.load_days (files mode: same files, same order, same sampling) plus, per row,
    its file name and its timestamp if the file has a Timestamp column (else NaT)."""
    import exp3_temporal_cicids2017 as tmod
    if ns.mode != "files":
        frames = tmod.load_days(ns)
        meta = {}
        for d, df in frames.items():
            tc = next((c for c in df.columns if c.strip().lower() == "timestamp"), None)
            ts = _parse_ts(df[tc], ts_12h_fix) if tc is not None else pd.Series(pd.NaT, index=df.index)
            meta[d] = pd.DataFrame({"file": d, "rank": 0.0, "ts": ts.values})
        return frames, meta
    paths = sorted(glob.glob(os.path.join(ns.data_path, "*.csv"))) if os.path.isdir(ns.data_path) else [ns.data_path]
    if not paths:
        raise SystemExit(f"No CSV files in {ns.data_path}")
    frames, meta = {}, {}
    for pth in paths:
        name = os.path.basename(pth)
        day = next((d for d in tmod.DAYS if d in name.lower()), None)
        if day is None:
            continue
        df = tmod._read_csv(pth)
        df, n_drop = _mlcve_schema(df) if mlcve_schema else (df, 0)
        if n_drop:
            print(f"[exp12] {name}: {n_drop} rows without a label removed (TrafficLabelling files)")
        if ns.sample_frac:
            df = df.sample(frac=ns.sample_frac, random_state=42)
        tc = next((c for c in df.columns if c.strip().lower() == "timestamp"), None)
        ts = _parse_ts(df[tc], ts_12h_fix) if tc is not None else pd.Series(pd.NaT, index=df.index)
        frames.setdefault(day, []).append(df)
        meta.setdefault(day, []).append(pd.DataFrame({"file": name, "rank": _chrono_file_key(name), "ts": ts.values}))
    return ({d: pd.concat(v, ignore_index=True) for d, v in frames.items()},
            {d: pd.concat(v, ignore_index=True) for d, v in meta.items()})


def _parse_ts(s, fix12):
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        ts = pd.to_datetime(num, unit="s", errors="coerce")
    else:
        ts = pd.to_datetime(s.astype(str).str.strip(), errors="coerce", dayfirst=True)
    if fix12 and ts.notna().any():
        h = ts.dt.hour
        ts = ts.where(~(h < 7), ts + pd.Timedelta(hours=12))
    return ts


def bucket_rows(setting, seed, group, rule, alpha, day, pred, y, meta, ts_source):
    rows = []
    df = pd.DataFrame({"pred": pred.astype(int), "y": y.astype(int), "file": meta["file"].values, "ts": meta["ts"].values})
    groups = [("day", pd.Series(day, index=df.index)), ("file", df["file"])]
    if df["ts"].notna().any():
        groups.append(("hour", pd.to_datetime(df["ts"]).dt.floor("h").astype(str)))
    for btype, key in groups:
        for b, g in df.groupby(key.values):
            nb = int((g.y == 0).sum())
            ab = int(((g.pred == 1) & (g.y == 0)).sum())
            exp_ = float(alpha * nb) if alpha == alpha else np.nan
            rows.append({"setting": setting, "seed": seed, "group": group, "rule": rule, "alpha": alpha, "day": day,
                         "bucket_type": btype, "bucket": str(b), "n_flows": int(len(g)), "n_benign": nb,
                         "n_attack": int((g.y == 1).sum()), "alarms": int(g.pred.sum()), "alarms_benign": ab,
                         "alarms_attack": int(((g.pred == 1) & (g.y == 1)).sum()), "expected_benign_alarms": exp_,
                         "fpr": ab / nb if nb else np.nan, "ratio_to_nominal": ab / exp_ if exp_ and exp_ > 0 else np.nan,
                         "ts_source": ts_source})
    return rows


def cmd_alarms(args, out, failures):
    import exp3_temporal_cicids2017 as tmod
    setting = "CICIDS2017-temporal"
    bout = c8.ResumableCSV(os.path.join(args.results_dir, f"security_alarms_buckets{args.tag}.csv"), BUCKET_COLUMNS)
    if all(out.is_done(setting, s, "alarms") for s in args.seed_list):
        print("[exp12] alarms_per_day: done -- skipped."); return
    dpath = Path(args.temporal_path).expanduser() if args.temporal_path else c8.resolve_dataset_dir(args.data_root, "CICIDS2017_days")
    if dpath is None or not os.path.exists(str(dpath)):
        raise SystemExit(f"[exp12] per-day CICIDS2017 folder not found (--temporal_path / {args.data_root}/CICIDS2017_days)")
    ns = SimpleNamespace(data_path=str(dpath), mode=args.mode, sample_frac=args.sample_frac,
                         train_days=args.train_days_list, cal_days=args.cal_days_list, test_days=args.test_days_list,
                         recal_days=args.recal_days_list)
    mdir = os.path.join(args.models_dir, "temporal")
    os.makedirs(mdir, exist_ok=True)
    frames, meta = load_days_meta(ns, bool(args.ts_12h_fix), bool(args.mlcve_schema))
    X_ae, enc = tmod.encode_split(frames, ns, mdir)
    for d in enc:
        assert len(enc[d][0]) == len(meta[d]), f"row count changed on {d}"
    has_ts = any(meta[d]["ts"].notna().any() for d in meta)
    ts_source = "Timestamp column" if has_ts else "none (per-day and per-file counts only)"
    print(f"[exp12] alarms_per_day: timestamps: {ts_source}")
    X_cal, y_cal = tmod.stack(enc, ns.cal_days)
    tnames = [d for d in ns.test_days if d in enc]
    later = [d for d in tnames if tmod.DAYS.index(d) > max(tmod.DAYS.index(x) for x in ns.recal_days)] if ns.recal_days else []
    X_rc = tmod.stack(enc, ns.recal_days)[0] if later else None
    for seed in args.seed_list:
        if out.is_done(setting, seed, "alarms"):
            continue
        try:
            t0 = time.time()
            F = fit_aura(X_ae, X_cal, y_cal, args, seed, mdir)
            raw_val = signals(F, X_cal)
            tests = {d: (signals(F, enc[d][0]), np.asarray(enc[d][1]).astype(int)) for d in tnames}
            keep = {}
            rows, info = aura_block(raw_val, y_cal, tests, seed, F["cal_idx"], args.alpha_list, keep_p=keep)
            brows = []
            for d in tnames:
                T, p = keep[d]
                for a in args.alpha_list:
                    brows += bucket_rows(setting, seed, "alarms", "AURA_C", a, d, (p <= a), tests[d][1], meta[d], ts_source)
                thr = fit_thresholds_supervised(core.fuse(info["cs"].evidence(raw_val), info["w"]), np.asarray(y_cal).astype(int))
                brows += bucket_rows(setting, seed, "alarms", "AURA_S", np.nan, d, decide(T, thr)[0], tests[d][1], meta[d], ts_source)
            # label-free re-calibration: the release rule (aura_v5_core.evaluate_variants, recal branch)
            rc_rows = []
            if later:
                cs, w2, inv = info["cs"], info["w"], info["inv"]
                raw_rc = signals(F, X_rc)
                kp = np.where(cs.p_T(core.fuse(cs.evidence(raw_rc), w2)) > 0.05)[0]
                rng = np.random.default_rng(10_000 + seed)
                kp = rng.permutation(kp); h = len(kp) // 2
                cs2 = core.ConformalSpace(raw_rc, inv, np.sort(kp[:h]), np.sort(kp[h:])).fit_T(w2)
                for d in later:
                    T2 = core.fuse(cs2.evidence(tests[d][0]), w2)
                    p2 = cs2.p_T(T2)
                    ev = c8.ScoreEval(tests[d][1], T2)
                    for a in args.alpha_list:
                        pred = (p2 <= a).astype(int)
                        rc_rows.append({"test": d, "method": "AURA", "variant": f"AURA_{c8.alpha_tag(a)}_recal_unlabelled",
                                        "rule": "C", "ref": "recal", "alpha": float(a), "n_ref_B": int(len(kp) - h),
                                        "n_test": int(len(pred)), "n_test_benign": int((tests[d][1] == 0).sum()),
                                        "n_test_attack": int((tests[d][1] == 1).sum()), **ev.metrics(pred)})
                        brows += bucket_rows(setting, seed, "alarms", "AURA_C_recal", a, d, pred, tests[d][1], meta[d], ts_source)
            rows += rc_rows
            # always cross-check against the release temporal rows (cheap: no ablation)
            core_rows, _ = core.evaluate_variants(raw_val, y_cal, tests, seed,
                                                  recal=(raw_rc, None, {d: tests[d] for d in later}) if later else None,
                                                  with_ablation=False, cal_idx=F["cal_idx"])
            cmap = {(r["variant"], r["test"]): r for r in core_rows}
            worst = 0.0
            for r in rows:
                v = {"AURA_S": "V2_conf_S"}.get(r["variant"], r["variant"].replace("AURA_", "V2_conf_"))
                if (v, r["test"]) in cmap:
                    for k in ("macro_f1", "recall", "benign_fpr"):
                        worst = max(worst, abs(float(r[k]) - float(cmap[(v, r["test"])][k])))
            print(f"[exp12] alarms_per_day seed {seed}: rows vs release temporal rows max|diff| = {worst:.2e}")
            if not bout.is_done(setting, seed, "alarms"):
                for b in brows:
                    b["quick"] = int(args.reduced)
                bout.append(setting, seed, "alarms", brows)
            d_ = F["disc"]
            out.write(setting, seed, "alarms", rows,
                      {"experiment": "alarms_per_day", "split": "day-ordered", "discovery": d_["method"],
                       "raw_discovery": d_["raw_method"], "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"],
                       "selection_check": f"vs release temporal rows {worst:.1e}", "fit_scope": "train days"}, t0)
            for b in brows:
                if b["bucket_type"] == "day":
                    print(f"      {b['rule']:13s} a={b['alpha']!s:5s} {b['day']:9s} benign {b['n_benign']:7d} "
                          f"alarms on benign {b['alarms_benign']:6d} (nominal {b['expected_benign_alarms']:.0f}) all alarms {b['alarms']}")
            del F; c8.free_memory()
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            failures.append(c8.log_failure(args.results_dir, f"alarms_per_day seed {seed}", ex))


# =============================================================================================
# 6. standard protocol on the extra datasets / host-disjoint splits
# =============================================================================================
def cmd_standard_extra(args, out, failures):
    methods = ["AURA"] + list(args.baseline_list)
    for dname in args.dataset_list:
        for split in args.split_list:
            setting = f"{dname}|{split}"
            if all(out.is_done(setting, s, m_) for s in args.seed_list for m_ in methods):
                print(f"[exp12] standard_extra {setting}: done -- skipped."); continue
            try:
                D = get_data(dname, args, split=split)
            except ValueError as ex:
                if "needs" in str(ex):          # split not applicable (no source address / no timestamps)
                    print(f"[exp12] standard_extra {setting}: not applicable -- {ex}; skipped"); continue
                failures.append(c8.log_failure(args.results_dir, f"standard_extra {setting} data", ex)); continue
            except Exception as ex:
                failures.append(c8.log_failure(args.results_dir, f"standard_extra {setting} data", ex)); continue
            print(f"[exp12] {setting}: {json.dumps(D['report'], default=str)[:600]}")
            y_val, y_test = D["y_val"], D["y_test"]
            fsc = D["report"].get("fit_scope", args.extra_fit_scope)
            for seed in args.seed_list:
                for m_ in methods:
                    if out.is_done(setting, seed, m_):
                        continue
                    try:
                        t0 = time.time()
                        common = {"experiment": "standard_extra", "split": split, "fit_scope": fsc,
                                  "n_train": int(len(D["X_tr_ben"]))}
                        if m_ == "AURA":
                            F = fit_aura(D["X_tr_ben"], D["X_val"], y_val, args, seed,
                                         os.path.join(args.models_dir, "extra", setting.replace("|", "_")))
                            raw_val = signals(F, D["X_val"])
                            tests = {"test": (signals(F, D["X_test"]), y_test)}
                            rows, _ = aura_block(raw_val, y_val, tests, seed, F["cal_idx"], args.alpha_list)
                            if args.crosscheck:
                                crosscheck(rows, raw_val, y_val, tests, seed, F["cal_idx"])
                            d = F["disc"]
                            common.update({"discovery": d["method"], "raw_discovery": d["raw_method"],
                                           "k_clusters": int(F["km"].n_clusters), "fit_s": F["fit_s"]})
                            del F
                        else:
                            _, cal_idx = core.sel_cal_split(y_val, seed)
                            det, fs_ = fit_baseline(m_, args, seed, D["X_tr_ben"])
                            S = score_many(det, {"val": D["X_val"], "test": D["X_test"]})
                            rows = baseline_rows(m_, S["val"], y_val, {"test": (S["test"], y_test)}, seed, cal_idx,
                                                 args.alpha_list)
                            common["fit_s"] = fs_
                            del det
                        out.write(setting, seed, m_, rows, common, t0)
                        c8.free_memory()
                    except KeyboardInterrupt:
                        raise
                    except Exception as ex:
                        failures.append(c8.log_failure(args.results_dir, f"standard_extra {setting} seed {seed} {m_}", ex))


# =============================================================================================
def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.results_dir, exist_ok=True)
    config_guard(args)
    print(f"[exp12] {args.command}: device={c8.device_name()} datasets={args.dataset_list} seeds={args.seed_list} "
          f"alphas={args.alpha_list} baselines={args.baseline_list} -> {args.results_dir}")
    if args.reduced:
        print("[exp12] *** QUICK / SUBSAMPLED RUN: numbers only check the installation ***")
    if args.baseline_list:
        errs = c8.preflight_baselines(args.baseline_list)
        if errs:
            raise SystemExit("[exp12] baseline pre-flight failed:\n   " + "\n   ".join(errs))
    out = Out(args, args.command)
    failures, t_start = [], time.time()
    {"contamination": cmd_contamination, "orientation": cmd_orientation, "jweights": cmd_jweights,
     "evasion": cmd_evasion, "alarms_per_day": cmd_alarms, "standard_extra": cmd_standard_extra}[args.command](args, out, failures)
    print(f"\n[exp12] {args.command}: total {c8.fmt_secs(time.time() - t_start)} -> {out.path}")
    if failures:
        print(f"[exp12] {len(failures)} group(s) FAILED (see exp8_failures.log); run the same command again to retry:")
        for f_ in failures:
            print("   " + f_)
        sys.exit(1)
    print(f"[exp12] all requested groups finished.")


if __name__ == "__main__":
    main()
