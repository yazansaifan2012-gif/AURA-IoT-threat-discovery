# -*- coding: utf-8 -*-
r"""
exp9_common.py  --  shared helpers of the AURA v6 robustness bundle (part 2)
===========================================================================
Used by exp9_partitions.py, exp10_sensitivity_v5.py and exp10_holdout_dos.py.
Nothing in the release is modified; this module only IMPORTS from it
(src/data_preprocessing.py, aura_v5_core.py, exp7_aura_v5.py, exp1_extended_baselines.py).

What lives here
  * early thread limits (--threads N must act before numpy / torch are imported)
  * preprocess_partition(): the release preprocessing with an explicit SPLIT SEED and
    fit_scope. run_preprocessing() of the release hard-codes random_state=42 in two
    places (the fit_rows split and the default `seed` of the split function), so a new
    partition cannot be requested through it. This function calls the SAME release
    building blocks (clean_dataframe, encode_and_scale, stratified_train_val_test_split)
    with the split seed passed explicitly, and verifies the partition it gets.
  * ResultLog: fixed-schema CSV that is appended + flushed + fsync'ed after every unit of
    work, with a JSONL ledger for resume and removal of torn rows after a crash.
  * preflight(): checks the release API this bundle relies on before any long run starts.

All console output is plain ASCII (Windows cp1252 consoles).
"""
import os
import sys


def _early_threads():
    """--threads N : cap BLAS/OpenMP threads. Must run before numpy/torch import."""
    n = None
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            n = sys.argv[i + 1]
        elif a.startswith("--threads="):
            n = a.split("=", 1)[1]
    try:
        n = int(n) if n is not None else None
    except ValueError:
        n = None
    if n and n > 0:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[v] = str(n)
    return n


N_THREADS = _early_threads()

import csv
import gc
import io
import re
import json
import time
import hashlib
import datetime
import traceback

import numpy as np
import pandas as pd

BUNDLE_VERSION = "v6-part2-1.0"

# make "import src...." / "import exp7_aura_v5" work when the script is started from the project root
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def apply_torch_threads():
    if N_THREADS:
        try:
            import torch
            torch.set_num_threads(int(N_THREADS))
        except Exception:
            pass


# ----------------------------------------------------------------------------
# logging
# ----------------------------------------------------------------------------
_LOG_PATH = None


def set_log_file(path):
    global _LOG_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _LOG_PATH = path


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode("ascii"), flush=True)
    if _LOG_PATH:
        try:
            with open(_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def fmt_hms(seconds):
    if seconds is None or not np.isfinite(seconds):
        return "?"
    seconds = int(round(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m" if h else (f"{m:d}m{s:02d}s" if m else f"{s:d}s")


# ----------------------------------------------------------------------------
# planning constants (seconds per unit on the RTX A5500 workstation)
#   AURA : wall time per seed of `exp7_aura_v5.py standard` with the ablation variants,
#          read from the time stamps of the per-seed dumps of the paper's own runs
#          (TON-IoT 98-124 s, Edge-IIoT 66-78 s, CICIoT2023 38-42 s, CICIDS2017 1390-2118 s).
#          The fit alone (runtime table) is 84 / 47 / 29 / 1622 s.
#   baselines: fit + score per seed, column fit_plus_score_seconds of
#          results/baselines_v4/ext_v4/comparison_extended_per_seed.csv; ECOD / DIF / DAGMM
#          = train time + (val+test rows) x ms-per-row of the paper's runtime table.
# ----------------------------------------------------------------------------
PLAN_SECONDS = {
    "toniot":       {"AURA": 110, "LUNAR": 11.5, "IFOREST": 2.0, "AE": 59.3, "DEEPSVDD": 25.7, "HSTREES": 49.6,
                     "GBDT": 1.4, "ECOD": 4, "DIF": 266, "DAGMM": 130, "FIT": 84},
    "edgeiiot":     {"AURA": 72, "LUNAR": 6.3, "IFOREST": 1.7, "AE": 28.8, "DEEPSVDD": 12.2, "HSTREES": 32.1,
                     "GBDT": 1.1, "ECOD": 3, "DIF": 246, "DAGMM": 62, "FIT": 47},
    "ciciot2023":   {"AURA": 41, "LUNAR": 3.0, "IFOREST": 1.4, "AE": 2.4, "DEEPSVDD": 1.1, "HSTREES": 17.5,
                     "GBDT": 0.7, "ECOD": 2, "DIF": 104, "DAGMM": 9, "FIT": 29},
    "cicids2017":   {"AURA": 1800, "LUNAR": 276, "IFOREST": 17.5, "AE": 2265, "DEEPSVDD": 905, "HSTREES": 1155,
                     "GBDT": 9.9, "ECOD": 90, "DIF": 6369, "DAGMM": 5424, "FIT": 1622},
    # CICIoT2023-v2 (about 200,000 rows, 40,000+ benign): no measurement exists; scaled from TON-IoT,
    # which has a similar number of rows and of benign training rows.
    "ciciot2023v2": {"AURA": 105, "LUNAR": 11, "IFOREST": 2.0, "AE": 50, "DEEPSVDD": 22, "HSTREES": 47,
                     "GBDT": 1.4, "ECOD": 4, "DIF": 290, "DAGMM": 110, "FIT": 80},
}


def plan_key(dataset_name):
    k = "".join(ch for ch in str(dataset_name).lower() if ch.isalnum())
    if k in PLAN_SECONDS:
        return k
    for cand in ("ciciot2023v2", "cicids2017", "ciciot2023", "edgeiiot", "toniot"):
        if cand in k:
            return cand
    return None


def plan_seconds(dataset_name, unit):
    k = plan_key(dataset_name)
    if k is None:
        return float("nan")
    return float(PLAN_SECONDS[k].get(unit, float("nan")))


# ----------------------------------------------------------------------------
# paths (Windows workstation and Linux server)
# ----------------------------------------------------------------------------
def norm_path(s):
    """~ expanded; on POSIX a Windows-style relative path (data\\TON-IoT) is accepted as data/TON-IoT."""
    s = os.path.expanduser(str(s).strip().strip('"'))
    if os.sep == "/" and not re.match(r"^[A-Za-z]:\\", s):
        s = s.replace("\\", "/")
    return s


def under(root, p):
    """p if absolute, else root/p (root None -> p relative to the current folder)."""
    from pathlib import Path
    q = Path(norm_path(p))
    if root and not q.is_absolute():
        q = Path(norm_path(root)) / q
    return str(q)


def add_root_args(p):
    """Same conventions as part 1 of the bundle (exp8_*): --data_root (default data) holds the dataset
    folders, --out_root (default results_v2) receives results (<out_root>/aura_v6) and models
    (<out_root>/models_v6)."""
    p.add_argument("--data_root", type=str, default="data",
                   help="folder holding the dataset folders (default: data; e.g. ~/Yazan/datasets on the Linux server)")
    p.add_argument("--out_root", type=str, default="results_v2",
                   help="results go to <out_root>/<results_dir>, models to <out_root>/<models_dir> (default: results_v2)")
    p.add_argument("--datasets", type=str, default=None,
                   help="comma-separated dataset NAMES (TON-IoT, Edge-IIoT, CICIoT2023, CICIoT2023-v2, CICIDS2017); "
                        "their folders are found under --data_root. Alternative to --data_path/--dataset_name.")


def apply_out_root(a):
    a.results_dir = under(a.out_root, a.results_dir)
    a.models_dir = under(a.out_root, a.models_dir)


# folder names tried under --data_root, in order (first existing wins; case-insensitive fallback).
# Same table as exp8_common.DATA_DIR_CANDIDATES, plus the documented CICIoT2023 sample.
DATA_DIR_CANDIDATES = {
    "TON-IoT": ["TON-IoT", "TON_IoT", "ton-iot", "ton_iot", "TONIoT"],
    "Edge-IIoT": ["Edge-IIoT", "Edge_IIoT", "edge-iiot", "edge_iiot", "EdgeIIoT"],
    "CICIoT2023": ["CICIOT2023", "CICIoT2023", "ciciot2023", "CIC-IoT-2023"],
    "CICIoT2023-v2": ["CICIOT2023_v2", "CICIoT2023_v2", "ciciot2023_v2", "CICIoT2023-v2"],
    "CICIDS2017": ["CICI20", "CICIDS2017", "cicids2017", "CIC-IDS2017"],
}


def resolve_dataset_dir(data_root, name):
    from pathlib import Path
    root = Path(norm_path(data_root))
    cands = DATA_DIR_CANDIDATES.get(name, [name])
    for c in cands:
        if (root / c).exists():
            return str(root / c)
    if root.is_dir():
        low = {e.name.lower(): e for e in root.iterdir()}
        for c in cands:
            if c.lower() in low:
                return str(low[c.lower()])
    return None


def resolve_data_path(data_root, p):
    """absolute -> as is; else <data_root>/p if it exists; else p relative to the current folder."""
    q = norm_path(p)
    if os.path.isabs(q):
        return q
    cand = under(data_root, q) if data_root else q
    if os.path.exists(cand):
        return cand
    if os.path.exists(q):
        return q
    return cand


# ----------------------------------------------------------------------------
# datasets
# ----------------------------------------------------------------------------
def parse_datasets(data_path, dataset_name, data_root=None, datasets=None):
    """Either --datasets NAMES (folders found under data_root) or, as in exp7_aura_v5.py,
    comma-separated --data_path entries (+ --dataset_name). A relative --data_path entry is looked
    for under data_root first, then relative to the current folder."""
    if datasets:
        out = {}
        for n in [x.strip() for x in datasets.split(",") if x.strip()]:
            d = resolve_dataset_dir(data_root or "data", n)
            if d is None:
                root = norm_path(data_root or "data")
                have = sorted(os.listdir(root)) if os.path.isdir(root) else "(folder missing)"
                raise SystemExit(f"dataset {n!r}: no folder {DATA_DIR_CANDIDATES.get(n, [n])} under {root!r}; "
                                 f"it holds {have}. Give --data_root or use --data_path.")
            out[n] = d
        return out
    if not data_path:
        from src.data_preprocessing import discover_datasets
        found = discover_datasets(norm_path(data_root) if data_root else "data")
        if not found:
            raise SystemExit("No --data_path given and nothing auto-discovered in the data folder.")
        return found
    paths = [resolve_data_path(data_root, x) for x in data_path.split(",") if x.strip()]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"--data_path entry does not exist: {p!r} (run from the project root)")
    if dataset_name:
        names = [x.strip() for x in dataset_name.split(",") if x.strip()]
        if len(names) != len(paths):
            raise SystemExit("--dataset_name must have as many entries as --data_path")
    else:
        names = [os.path.splitext(os.path.basename(p.rstrip("/\\")))[0] for p in paths]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate dataset names: {names}")
    return dict(zip(names, paths))


def describe_path(path):
    """File names and sizes behind a dataset path (for the config record)."""
    out = []
    if os.path.isdir(path):
        for fn in sorted(os.listdir(path)):
            if fn.lower().endswith(".csv"):
                out.append({"file": fn, "bytes": os.path.getsize(os.path.join(path, fn))})
    elif os.path.exists(path):
        out.append({"file": os.path.basename(path), "bytes": os.path.getsize(path)})
    return out


def load_dataset(path, quick_rows=None, quick_seed=0, quick_dir=None, name="dataset"):
    """Loads the raw data with the release loader. With quick_rows, a seeded row subsample is
    written to <quick_dir>/<name>/sample.csv and re-read through the same loader, so that the
    release run_preprocessing() can be run on the identical file for the self-check.
    Returns (df_raw, path_actually_used, number_of_rows_of_the_full_dataset)."""
    from src.data_preprocessing import load_raw_data
    t0 = time.time()
    df = load_raw_data(path)
    n_full = len(df)
    log(f"loaded {name}: {len(df):,} rows x {df.shape[1]} columns from {path} in {time.time() - t0:.0f}s")
    if quick_rows and len(df) > quick_rows:
        sub = df.sample(n=int(quick_rows), random_state=int(quick_seed)).sort_index()
        del df
        gc.collect()
        qd = os.path.join(quick_dir or "models_v6_quick", "quick_data", str(name).replace(" ", "_"))
        os.makedirs(qd, exist_ok=True)
        for fn in os.listdir(qd):
            if fn.lower().endswith(".csv"):
                os.remove(os.path.join(qd, fn))
        sub.to_csv(os.path.join(qd, "sample.csv"), index=False)
        df = load_raw_data(qd)
        log(f"QUICK: {name} subsampled to {len(df):,} rows (seed {quick_seed}) -> {qd}")
        return df, qd, n_full
    return df.reset_index(drop=True), path, n_full


# ----------------------------------------------------------------------------
# preprocessing with an explicit partition seed
# ----------------------------------------------------------------------------
def preprocess_partition(df_raw, artifacts_dir, split_seed=42, fit_scope="train", ae_contamination=0.0,
                         results_dir=None, verbose=True):
    """Release preprocessing with the split seed exposed.

    Mirrors src.data_preprocessing.run_preprocessing() line by line; the two places where the
    release hard-codes 42 (the training rows used for the statistics when fit_scope="train",
    and the default seed of the 60/20/20 split) receive `split_seed` instead.

      fit_scope="all"   medians / category maps / scaler fitted on every row (paper setting)
      fit_scope="train" the same statistics fitted on the 60% training rows of THIS partition

    Returns (splits, meta). splits has the release keys X_ae_train, y_ae_train, X_val, y_val,
    X_test, y_test (+ ts_val / ts_test = row positions). meta records sizes and a hash of the
    test rows so that every method can be shown to have seen the same partition.
    For split_seed=42 the arrays are identical to run_preprocessing() (see selfcheck)."""
    from sklearn.model_selection import train_test_split
    from src.data_preprocessing import (clean_dataframe, encode_and_scale, resolve_label_column,
                                        derive_binary_labels, stratified_train_val_test_split)
    if fit_scope not in ("all", "train"):
        raise ValueError("fit_scope must be 'all' or 'train'")
    os.makedirs(artifacts_dir, exist_ok=True)
    n = len(df_raw)
    # labels first (label-only operation), exactly as run_preprocessing does for fit_scope="train"
    low_cols = [c.strip().lower() for c in df_raw.columns]
    lc = resolve_label_column(pd.DataFrame(columns=low_cols), "label")
    lab = pd.DataFrame({lc: df_raw[df_raw.columns[low_cols.index(lc)]].to_numpy()})
    y_tmp = derive_binary_labels(lab, lc, artifacts_dir, fit=True)
    del lab
    idx_train, _ = train_test_split(np.arange(n), train_size=0.6, stratify=y_tmp, random_state=int(split_seed))
    idx_train = np.sort(idx_train)
    fit_rows = idx_train if fit_scope == "train" else None
    if verbose:
        log(f"preprocess: split_seed={split_seed} fit_scope={fit_scope}"
            + (f" -> statistics fitted on {len(idx_train):,} training rows" if fit_rows is not None
               else " -> statistics fitted on all rows (transductive, paper setting)"))
    df = clean_dataframe(df_raw, fit_rows=fit_rows)
    X, y, feature_names = encode_and_scale(df, label_col="label", fit=True, artifacts_dir=artifacts_dir,
                                           fit_rows=fit_rows)
    del df
    gc.collect()
    if len(y) != n or not np.array_equal(np.asarray(y), np.asarray(y_tmp)):
        raise RuntimeError("label vector changed between the split and the encoding step; refusing to continue")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite values in the feature matrix after preprocessing")
    splits = stratified_train_val_test_split(X, y, ae_contamination=ae_contamination, seed=int(split_seed))
    # ---- verify that the partition used for the statistics is the partition of the split
    idx_val = np.asarray(splits["ts_val"]).astype(np.int64)
    idx_test = np.asarray(splits["ts_test"]).astype(np.int64)
    if len(np.intersect1d(idx_train, idx_val)) or len(np.intersect1d(idx_train, idx_test)) \
            or len(np.intersect1d(idx_val, idx_test)):
        raise RuntimeError("train / validation / test rows overlap; refusing to continue")
    if len(idx_train) + len(idx_val) + len(idx_test) != n:
        raise RuntimeError("train / validation / test do not cover the dataset; refusing to continue")
    if ae_contamination == 0.0 and len(splits["X_ae_train"]) != int((y[idx_train] == 0).sum()):
        raise RuntimeError("AE training set is not the benign part of the training rows of this partition")
    y_val, y_test = np.asarray(splits["y_val"]), np.asarray(splits["y_test"])
    if len(set(y_val.tolist())) < 2 or len(set(y_test.tolist())) < 2:
        raise RuntimeError("validation or test window has a single class")
    h = hashlib.sha1(np.sort(idx_test).astype(np.int64).tobytes()).hexdigest()[:16]
    meta = {"split_seed": int(split_seed), "fit_scope": fit_scope, "n_rows": int(n), "n_features": int(X.shape[1]),
            "n_train": int(len(idx_train)), "n_ae_train": int(len(splits["X_ae_train"])),
            "n_val": int(len(idx_val)), "n_test": int(len(idx_test)),
            "n_benign_val": int((y_val == 0).sum()), "n_attack_val": int((y_val == 1).sum()),
            "n_benign_test": int((y_test == 0).sum()), "n_attack_test": int((y_test == 1).sum()),
            "partition_hash": h, "n_fit_rows": int(len(fit_rows)) if fit_rows is not None else int(n)}
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "feature_names.json"), "w", encoding="utf-8") as f:
            json.dump(feature_names, f, indent=2)
    if verbose:
        log(f"preprocess: {n:,} rows, {X.shape[1]} features | AE-train {meta['n_ae_train']:,} | "
            f"val {meta['n_val']:,} ({meta['n_benign_val']:,} benign) | test {meta['n_test']:,} "
            f"({meta['n_benign_test']:,} benign) | partition hash {h}")
    del X
    return splits, meta


def selfcheck_preprocessing(df_raw, data_path_used, workdir):
    """Compares preprocess_partition(split_seed=42) with the release run_preprocessing() on the
    same file, for both fit scopes. Only meant for small (quick) data. Raises on any difference."""
    from src.data_preprocessing import run_preprocessing
    for scope in ("all", "train"):
        mine, _ = preprocess_partition(df_raw, os.path.join(workdir, f"selfcheck_mine_{scope}"), split_seed=42,
                                       fit_scope=scope, verbose=False)
        rel, _ = run_preprocessing(data_path=data_path_used, artifacts_dir=os.path.join(workdir, f"selfcheck_rel_{scope}"),
                                   results_dir=os.path.join(workdir, "selfcheck_results"), fit_scope=scope)
        for k in ("X_ae_train", "X_val", "X_test", "y_val", "y_test"):
            a, b = np.asarray(mine[k]), np.asarray(rel[k])
            if a.shape != b.shape or not np.array_equal(a, b):
                raise RuntimeError(f"SELF-CHECK FAILED: preprocess_partition differs from the release "
                                   f"run_preprocessing for fit_scope={scope}, array {k}")
        log(f"self-check OK: preprocess_partition(split_seed=42, fit_scope={scope}) == release run_preprocessing "
            f"(X_ae_train {mine['X_ae_train'].shape}, X_val {mine['X_val'].shape}, X_test {mine['X_test'].shape})")
    a, _ = preprocess_partition(df_raw, os.path.join(workdir, "selfcheck_p42"), split_seed=42, fit_scope="train", verbose=False)
    b, _ = preprocess_partition(df_raw, os.path.join(workdir, "selfcheck_p101"), split_seed=101, fit_scope="train", verbose=False)
    if np.array_equal(np.asarray(a["ts_test"]), np.asarray(b["ts_test"])):
        raise RuntimeError("SELF-CHECK FAILED: split seeds 42 and 101 give the same test rows")
    log("self-check OK: split seeds 42 and 101 give different partitions")


# ----------------------------------------------------------------------------
# scores
# ----------------------------------------------------------------------------
def sanitize_scores(s):
    """Replaces NaN / +-inf by finite values (NaN -> median, +inf -> max finite, -inf -> min finite).
    Returns (scores, number_of_non_finite_values)."""
    s = np.asarray(s, dtype=np.float64).ravel()
    bad = ~np.isfinite(s)
    nb = int(bad.sum())
    if nb:
        fin = s[~bad]
        if len(fin) == 0:
            return np.zeros_like(s), nb
        s = s.copy()
        s[np.isnan(s)] = float(np.median(fin))
        s[np.isposinf(s)] = float(fin.max())
        s[np.isneginf(s)] = float(fin.min())
    return s, nb


def seed_everything(seed):
    import random
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    try:
        import torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def free_torch():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ----------------------------------------------------------------------------
# resumable result file
# ----------------------------------------------------------------------------
def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else repr(float(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


class ResultLog:
    """Append-only CSV with a fixed column list + a JSONL ledger of finished units.

    A *unit* is the smallest piece of work that is either completely in the file or not at all
    (one AURA fit with all its variant rows, or one baseline). Its rows are written in one
    write() call followed by flush + fsync; only then the ledger line is appended. On start,
    rows whose unit has no ledger line (a crash between the two writes, or a torn last line)
    are removed, the original file is kept as *.bak_<time>.

    key_fields: the columns that identify a unit (every row carries them)."""

    def __init__(self, csv_path, columns, key_fields, fresh=False, retry_failed=False):
        self.csv_path = csv_path
        self.ledger_path = os.path.splitext(csv_path)[0] + "_done.jsonl"
        self.columns = list(columns)
        self.key_fields = list(key_fields)
        for k in self.key_fields:
            if k not in self.columns:
                raise ValueError(f"key field {k!r} not in columns")
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if fresh:
            for p in (self.csv_path, self.ledger_path):
                if os.path.exists(p):
                    os.replace(p, p + f".bak_{stamp}")
                    log(f"--fresh: previous {os.path.basename(p)} kept as {os.path.basename(p)}.bak_{stamp}")
        self.status = {}       # key tuple -> "ok" | "failed"
        self.info = {}
        if os.path.exists(self.ledger_path):
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        key = tuple(str(x) for x in d["key"])
                    except Exception:
                        continue            # torn ledger line
                    self.status[key] = d.get("status", "ok")
                    self.info[key] = d
        if retry_failed:
            for k in [k for k, v in self.status.items() if v != "ok"]:
                del self.status[k]
        self._load_and_clean(stamp)

    # -- internal
    def _load_and_clean(self, stamp):
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(self.columns)
                f.flush()
                os.fsync(f.fileno())
            if any(v == "ok" for v in self.status.values()):
                log(f"WARNING: ledger {os.path.basename(self.ledger_path)} lists finished units but the CSV is "
                    f"missing; the ledger is ignored and everything is recomputed")
                os.replace(self.ledger_path, self.ledger_path + f".bak_{stamp}")
                self.status, self.info = {}, {}
            return
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        header = rows[0] if rows else []
        if header != self.columns:
            raise SystemExit(
                f"{self.csv_path} was written with a different column list (another bundle version?).\n"
                f"Move it away or start with --fresh (the old file is kept as .bak).")
        kidx = [self.columns.index(k) for k in self.key_fields]
        keep, dropped = [], 0
        for r in rows[1:]:
            if len(r) != len(self.columns):
                dropped += 1
                continue
            key = tuple(r[i] for i in kidx)
            if self.status.get(key) == "ok":
                keep.append(r)
            else:
                dropped += 1
        if dropped:
            bak = self.csv_path + f".bak_{stamp}"
            os.replace(self.csv_path, bak)
            tmp = self.csv_path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(self.columns)
                w.writerows(keep)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.csv_path)
            log(f"resume: removed {dropped} incomplete row(s) left by an interrupted run "
                f"(original kept as {os.path.basename(bak)})")
        # units marked ok but without rows (CSV edited by hand): recompute them
        have = set(tuple(r[i] for i in kidx) for r in keep)
        for k in [k for k, v in self.status.items() if v == "ok" and k not in have and self.info[k].get("n_rows", 1) > 0]:
            del self.status[k]

    # -- public
    def key(self, **kw):
        return tuple(_cell(kw[k]) for k in self.key_fields)

    def is_done(self, key):
        return self.status.get(key) == "ok"

    def is_failed(self, key):
        return self.status.get(key) not in (None, "ok")

    def n_done(self):
        return sum(1 for v in self.status.values() if v == "ok")

    def append(self, key, rows, seconds=None, extra=None):
        """Writes all rows of one finished unit, then its ledger line."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        kidx = {k: i for i, k in enumerate(self.key_fields)}
        for r in rows:
            for k in self.key_fields:
                if _cell(r.get(k)) != key[kidx[k]]:
                    raise ValueError(f"row key field {k}={r.get(k)!r} does not match unit key {key}")
            unknown = [c for c in r if c not in self.columns]
            if unknown:
                raise ValueError(f"row has columns that are not in the schema: {unknown}")
            w.writerow([_cell(r.get(c)) for c in self.columns])
        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
            f.flush()
            os.fsync(f.fileno())
        self._ledger(key, "ok", n_rows=len(rows), seconds=seconds, extra=extra)

    def mark_failed(self, key, error):
        self._ledger(key, "failed", n_rows=0, error=str(error)[:500])

    def _ledger(self, key, status, **kw):
        d = {"key": list(key), "status": status, "time": datetime.datetime.now().isoformat(timespec="seconds")}
        d.update({k: v for k, v in kw.items() if v is not None})
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.status[key] = status
        self.info[key] = d


def check_run_config(path, config, allow_change=False, ignore=()):
    """Stores the settings that must not change between resumed runs writing to one CSV.
    Aborts on a difference unless allow_change."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
        except Exception:
            old = None
        if old is not None:
            diff = {k: (old.get(k), config.get(k)) for k in sorted(set(old) | set(config))
                    if k not in ignore and old.get(k) != config.get(k)}
            if diff:
                msg = "; ".join(f"{k}: file has {a!r}, this run has {b!r}" for k, (a, b) in diff.items())
                if not allow_change:
                    raise SystemExit(
                        f"Settings differ from the run that created {os.path.dirname(path) or '.'}:\n  {msg}\n"
                        f"Results of different settings must not share one CSV. Use another --results_dir / --out_name,\n"
                        f"or --fresh to start over, or --allow_config_change if the difference is intended.")
                log(f"WARNING (--allow_config_change): {msg}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1, default=str)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# preflight: the release API this bundle relies on
# ----------------------------------------------------------------------------
def preflight(need_baselines=(), need_exp2=False, verbose=True):
    """Imports the release modules and checks the functions / signatures used by the bundle.
    Returns (E, core, X1, problems, notes). problems non-empty -> the caller must stop."""
    import inspect
    problems, notes = [], []
    E = core = X1 = None
    try:
        import src.data_preprocessing as dp
        for fn, params in (("clean_dataframe", ["fit_rows"]), ("encode_and_scale", ["fit_rows", "fit", "artifacts_dir"]),
                           ("stratified_train_val_test_split", ["seed", "ae_contamination"]),
                           ("run_preprocessing", ["fit_scope"]), ("resolve_label_column", []),
                           ("derive_binary_labels", []), ("load_raw_data", [])):
            if not hasattr(dp, fn):
                problems.append(f"src/data_preprocessing.py has no {fn}()")
                continue
            sig = inspect.signature(getattr(dp, fn)).parameters
            for p in params:
                if p not in sig:
                    problems.append(f"src/data_preprocessing.{fn}() has no parameter '{p}' "
                                    f"(the release version of this file is required)")
    except Exception as ex:
        problems.append(f"cannot import src.data_preprocessing: {type(ex).__name__}: {ex}")
    try:
        import aura_v5_core as core
        for fn in ("sel_cal_split", "raw_signals", "evaluate_variants", "baseline_rules", "full_metrics",
                   "best_macro_f1", "simplex_grid", "search_weights", "ConformalSpace", "COMPONENTS", "ALPHAS"):
            if not hasattr(core, fn):
                problems.append(f"aura_v5_core.py has no {fn}")
        if hasattr(core, "evaluate_variants") and "cal_idx" not in inspect.signature(core.evaluate_variants).parameters:
            problems.append("aura_v5_core.evaluate_variants() has no cal_idx parameter")
        if hasattr(core, "COMPONENTS") and tuple(core.COMPONENTS) != ("r", "c", "d", "x"):
            problems.append(f"aura_v5_core.COMPONENTS is {core.COMPONENTS}, expected the four evidences r,c,d,x")
    except Exception as ex:
        problems.append(f"cannot import aura_v5_core: {type(ex).__name__}: {ex}")
    try:
        import exp7_aura_v5 as E
        for fn in ("run_setting", "fit_representation", "common_args", "make_baseline"):
            if not hasattr(E, fn):
                problems.append(f"exp7_aura_v5.py has no {fn}()")
    except Exception as ex:
        problems.append(f"cannot import exp7_aura_v5: {type(ex).__name__}: {ex}")
    try:
        import src.threat_discovery as td
        if "X_baseline" not in inspect.signature(td.fit_threat_discovery_baseline).parameters:
            problems.append("src/threat_discovery.py is not the v5 two-view version (no X_baseline parameter)")
    except Exception as ex:
        problems.append(f"cannot import src.threat_discovery: {type(ex).__name__}: {ex}")
    if need_exp2:
        try:
            import exp2_family_holdout as h
            if not hasattr(h, "build_holdout_splits"):
                problems.append("exp2_family_holdout.py has no build_holdout_splits()")
        except Exception as ex:
            problems.append(f"cannot import exp2_family_holdout: {type(ex).__name__}: {ex}")
    need = set(need_baselines)
    if need & {"LUNAR", "AE", "IFOREST", "HSTREES", "DEEPSVDD", "GBDT"}:
        try:
            import exp1_extended_baselines as X1
            for cls in ("LUNARWrapper", "IForestWrapper", "PyodAutoEncoderWrapper", "DeepSVDDWrapper", "HSTWrapper",
                        "GBDTSupervisedWrapper"):
                if not hasattr(X1, cls):
                    problems.append(f"exp1_extended_baselines.py has no {cls}")
        except Exception as ex:
            problems.append(f"cannot import exp1_extended_baselines: {type(ex).__name__}: {ex}")
    # optional third-party packages: report now which baselines cannot run
    def _has(mod):
        try:
            __import__(mod)
            return True
        except Exception:
            return False
    if need & {"LUNAR", "AE", "DEEPSVDD", "ECOD"} and not _has("pyod"):
        problems.append("package 'pyod' is missing (pip install pyod) -- needed for LUNAR / AE / DeepSVDD / ECOD "
                        "and for AURA's own LUNAR candidates")
    if "HSTREES" in need and not _has("river"):
        notes.append("package 'river' is missing: HSTREES will be skipped (pip install river)")
    if "DIF" in need and not (_has("deepod") or _has("pyod.models.dif")):
        notes.append("neither deepod nor pyod.models.dif is importable: DIF will be skipped")
    try:
        import torch
        notes.append(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
                     + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    except Exception as ex:
        problems.append(f"cannot import torch: {ex}")
    notes.append(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}")
    if verbose:
        for n_ in notes:
            log("preflight: " + n_)
        for p in problems:
            log("preflight PROBLEM: " + p)
    return E, core, X1, problems, notes


def exp7_default_args(E, **overrides):
    """Namespace with the release defaults of exp7_aura_v5.common_args(), then overrides.
    Tracks the release automatically instead of copying its defaults."""
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    E.common_args(p)
    ns = p.parse_args([])
    ns.baseline_list = []
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def format_exc(ex):
    return f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}"
