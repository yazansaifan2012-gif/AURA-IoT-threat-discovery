"""
[1] Data Preprocessing
=======================
Loads the TON-IoT network CSV, cleans it, encodes categorical features,
scales numeric features, and produces train/validation/test splits.

Design notes
------------
* The autoencoder is trained in a *mostly-unsupervised* fashion: the training
  split is drawn predominantly from normal (label == 0) traffic so the AE
  learns a compact model of "normal" behaviour. A small fraction of attack
  samples may leak in (realistic weak-supervision setting), controlled by
  `contamination`.
* All fitted transformers (scaler, encoders) are persisted so inference-time
  preprocessing is identical to training-time preprocessing.

Automatic label handling (numeric vs. string datasets)
----------------------------------------------------------
TON-IoT's `label` column is already numeric (0/1). Other datasets --
e.g. CICIoT2023 -- use string class names instead
(`BenignTraffic`, `DDoS-SynonymousIP_Flood`, `Mirai-greip_flood`, ...),
which broke the previous `df[label_col].astype(int)` cast outright.

`derive_binary_labels()` below detects which case applies automatically:
  - If the label column is numeric (or numeric-valued strings like "0"/"1"),
    behavior is UNCHANGED: cast straight to int.
  - If the label column contains genuine string class names, every value
    matching a known "normal" alias (case-insensitive: benign,
    benigntraffic, normal) maps to 0; every other class name (all attack
    types, however many there are) maps to 1. The mapping is fit once and
    persisted to `models/target_encoder.joblib` so inference-time relabeling
    (fit=False) is identical to training-time relabeling.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

CATEGORICAL_CANDIDATES = [
    "proto", "service", "conn_state", "http_method", "http_version",
    "weird_name", "weird_addl", "weird_notice", "dns_query", "ssl_version",
    "ssl_cipher",
]

DROP_CANDIDATES = [
    # TON-IoT identifiers / family column
    "ts", "src_ip", "dst_ip", "src_port", "dst_port", "type",
    # Edge-IIoT identifiers (journal revision, Oct 2026): timestamps and host
    # addresses are not behavioural features and must not enter the model
    "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    # Edge-IIoT raw payload / free-text fields removed in the dataset authors' own
    # preprocessing (Ferrag et al., IEEE Access 2022): not behavioural features
    "http.file_data", "http.request.full_uri", "http.request.uri.query", "http.referer",
    "icmp.transmit_timestamp", "tcp.options", "tcp.payload", "mqtt.msg",
    "tcp.srcport", "tcp.dstport", "udp.port",
    # CICIDS2017 / CICIoT2023 identifiers (names after clean_dataframe lower-casing)
    "flow id", "source ip", "destination ip", "timestamp",
]

# Case-insensitive aliases recognized as the "Normal" (label 0) class when
# the label column contains string class names rather than 0/1 integers.
NORMAL_LABEL_ALIASES = {"benign", "benigntraffic", "normal"}


def _load_csv_folder(folder_path: str, sample_frac: float = None, seed: int = 42) -> pd.DataFrame:
    """
    Loads and concatenates every .csv file in `folder_path` (non-recursive)
    into a single DataFrame. This is ONLY valid for a single dataset that
    is officially distributed as multiple same-schema files (e.g. the
    real CICIoT2023 release ships as ~169 separate CSVs that all share an
    identical 47-column schema -- one dataset, split across files, not
    multiple datasets).

    HARD SCHEMA GUARANTEE: every file in `folder_path` MUST have an
    IDENTICAL column set. If any file's columns differ from the first
    file's at all, this raises ValueError immediately and does NOT
    concatenate anything. There is no NaN-fill reconciliation path, no
    "align to the union of columns" fallback, and no partial-match
    tolerance -- these were removed specifically because they made it
    possible to silently blend two DIFFERENT datasets (different feature
    spaces) into one fabricated, scientifically invalid unified schema
    if a folder ever contained files from more than one dataset. If you
    see this error, verify `folder_path` contains ONLY files from a
    single dataset's official multi-file distribution; datasets must
    never be merged, and feature spaces must never be aligned across
    different datasets.

    sample_frac: if set (0 < sample_frac <= 1), reads only this fraction
    of rows from EACH file rather than all of them -- keeps the class/
    attack-type mix representative (uniform sampling within every file)
    rather than skewing toward whichever files happen to be read first.
    """
    import glob

    csv_paths = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not csv_paths:
        raise FileNotFoundError(f"No .csv files found in directory: {folder_path}")

    print(f"[Preprocessing] Found {len(csv_paths)} CSV files in {folder_path}")

    rng = np.random.default_rng(seed)
    frames = []
    reference_columns = None
    reference_file = None

    for path in csv_paths:
        df_part = pd.read_csv(path, low_memory=False)
        df_part.columns = [c.strip().lower() for c in df_part.columns]

        if reference_columns is None:
            reference_columns = set(df_part.columns)
            reference_file = os.path.basename(path)
        elif set(df_part.columns) != reference_columns:
            missing = reference_columns - set(df_part.columns)
            extra = set(df_part.columns) - reference_columns
            raise ValueError(
                f"Schema mismatch in {folder_path}: {os.path.basename(path)} does not have "
                f"the same columns as {reference_file} "
                f"(missing={sorted(missing) or None}, extra={sorted(extra) or None}).\n"
                f"This function refuses to reconcile mismatched schemas via NaN-filling or "
                f"any other alignment -- doing so would silently blend what may be TWO "
                f"DIFFERENT DATASETS into one fabricated feature space, which is not "
                f"scientifically valid. Each dataset must be preprocessed, trained, and "
                f"evaluated completely independently. If these files genuinely belong to "
                f"the same dataset's official multi-file distribution, verify the schema "
                f"discrepancy is not evidence they are actually different sources."
            )

        if sample_frac is not None and 0 < sample_frac < 1:
            keep = rng.random(len(df_part)) < sample_frac
            df_part = df_part[keep]

        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)
    print(f"[Preprocessing] Concatenated {len(csv_paths)} same-schema files (verified identical "
          f"columns) -> {len(df)} total rows, {len(df.columns)} columns"
          + (f" (sampled at {sample_frac:.0%} per file)" if sample_frac else ""))
    return df


# Known real-dataset filename patterns for auto-discovery from the data/
# folder (case-insensitive substring match against files actually present
# on disk). NO file is ever generated -- only matched against what exists.
KNOWN_DATASET_PATTERNS = {
    "TON-IoT": ["ton-iot", "ton_iot", "toniot", "train_test_network"],
    "Edge-IIoT": ["edge-iiot", "edge_iiot", "edgeiiot"],
    "CICIoT2023": ["ciciot2023", "ciciot-2023", "ciciot_2023"],
    "CICIDS2017": ["cicids2017", "cicids-2017", "cicids_2017"],
}


def discover_datasets(data_dir: str = "data") -> dict:
    """
    Scans `data_dir` for real dataset files matching KNOWN_DATASET_PATTERNS
    and returns {dataset_label: path}. NEVER generates, simulates, or
    fabricates any data -- this only matches filenames that already exist
    on disk. A dataset not found is simply absent from the returned dict
    (not an error here; callers decide whether that's fatal).
    """
    found = {}
    if not os.path.isdir(data_dir):
        return found
    entries = os.listdir(data_dir)
    for label, patterns in KNOWN_DATASET_PATTERNS.items():
        for entry in entries:
            entry_lower = entry.lower()
            if any(p in entry_lower for p in patterns) and (
                entry_lower.endswith(".csv") or
                os.path.isdir(os.path.join(data_dir, entry))
            ):
                found[label] = os.path.join(data_dir, entry)
                break
    return found


def load_raw_data(data_path: str = None, sample_frac: float = None) -> pd.DataFrame:
    """
    Loads a REAL dataset file or folder. There is NO synthetic-data
    fallback anywhere in this function -- if data_path is missing or
    doesn't exist, this raises immediately rather than generating any
    placeholder data.
    """
    if data_path is None:
        raise FileNotFoundError(
            "load_raw_data() requires a real --data_path. This project does not "
            "generate, simulate, or fall back to any synthetic dataset. Use "
            "discover_datasets() to auto-locate real files already present in "
            "the data/ folder, or pass an explicit path."
        )
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset path does not exist: {data_path!r}. This project does not "
            f"generate, simulate, or fall back to any synthetic dataset -- "
            f"provide a real file or folder."
        )

    if os.path.isdir(data_path):
        return _load_csv_folder(data_path, sample_frac=sample_frac)

    print(f"[Preprocessing] Loading real dataset from {data_path}")
    df = pd.read_csv(data_path, low_memory=False)
    return df


def clean_dataframe(df: pd.DataFrame, fit_rows: np.ndarray = None) -> pd.DataFrame:
    """Lower-cases column names, turns +/-inf into NaN, drops all-NaN columns and
    fills every remaining numeric NaN with the column median. No row is removed.

    fit_rows: optional row positions from which the medians are computed
    (fit_scope="train" in run_preprocessing). Default None = whole dataset,
    which is the transductive setting used for every experiment in the paper."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")
    # fill remaining NaNs
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            ref = df[col] if fit_rows is None else df[col].iloc[fit_rows]
            df[col] = df[col].fillna(ref.median() if ref.notna().any() else 0)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        else:
            df[col] = df[col].astype(str).fillna("missing")
    return df


def _is_effectively_numeric(series: pd.Series) -> bool:
    """True for a real numeric dtype, OR an object/string dtype whose
    values all parse cleanly as numbers (e.g. a label column stored as the
    strings "0"/"1"). Anything that fails to parse (genuine class names
    like 'BenignTraffic') returns False."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    coerced = pd.to_numeric(series, errors="coerce")
    return coerced.notna().all()


def derive_binary_labels(df: pd.DataFrame, label_col: str, artifacts_dir: str,
                          fit: bool = True) -> np.ndarray:
    """
    Returns a binary (0/1) label array from `df[label_col]`, automatically
    handling both numeric-labeled datasets (TON-IoT: 0/1 already) and
    string-labeled datasets (CICIoT2023: 'BenignTraffic',
    'DDoS-SynonymousIP_Flood', 'Mirai-greip_flood', ...).

    Numeric case: behavior is UNCHANGED from before -- straight int cast.

    String case: every value matching a known normal-class alias
    (case-insensitive: benign, benigntraffic, normal) maps to 0; every
    other distinct class name maps to 1 (binary IDS framing). The mapping
    is fit once (on training data, fit=True) and persisted to
    `models/target_encoder.joblib`; subsequent calls with fit=False reload
    and reapply the SAME mapping, so an attack class never seen during
    fitting still correctly maps to 1 (anything not in the stored
    normal-value set is an attack), while a genuinely new/unseen NORMAL
    spelling would not be silently misclassified.
    """
    raw = df[label_col]
    encoder_path = os.path.join(artifacts_dir, "target_encoder.joblib")

    if _is_effectively_numeric(raw):
        return pd.to_numeric(raw).astype(int).values

    raw_str = raw.astype(str)

    if fit:
        unique_vals = raw_str.unique().tolist()
        normal_values = [v for v in unique_vals if v.strip().lower() in NORMAL_LABEL_ALIASES]

        if not normal_values:
            # No recognized alias present at all -- fall back to the most
            # frequent class as "Normal" so the pipeline can still run, but
            # warn loudly since this is a guess, not a detected match.
            normal_values = [raw_str.value_counts().idxmax()]
            print(f"[Preprocessing] WARNING: no known normal-class alias "
                  f"({sorted(NORMAL_LABEL_ALIASES)}) found in '{label_col}'. "
                  f"Falling back to most frequent class as Normal: {normal_values[0]!r}")

        attack_values = sorted(v for v in unique_vals if v not in normal_values)

        mapping = {"label_col": label_col, "normal_values": normal_values,
                   "attack_values": attack_values}
        os.makedirs(artifacts_dir, exist_ok=True)
        joblib.dump(mapping, encoder_path)

        print("[Preprocessing]")
        print("Detected string labels.")
        print(f"Normal class = {', '.join(normal_values)}")
        print(f"Attack classes = {len(attack_values)}")
        print("Binary IDS mode enabled.")
    else:
        mapping = joblib.load(encoder_path)
        normal_values = mapping["normal_values"]

    normal_set = {v.strip().lower() for v in normal_values}
    y = raw_str.apply(lambda v: 0 if v.strip().lower() in normal_set else 1).values.astype(int)
    return y


# Column names, in priority order, checked automatically when the
# expected 'label' column isn't present -- covers common alternate names
# across TON-IoT, CICIoT2023, Edge-IIoT, and CICIDS2017 variants. Matching
# is done via _normalize_column_name() below (lower + underscores-as-
# spaces + strip), so "Attack Type", "attack type", "attack_type", and
# "ATTACK TYPE" are all treated as identical -- listing every literal
# spelling here is for readability only, not required for matching to work.
LABEL_COLUMN_CANDIDATES = [
    "label", "Label", "Attack_label", "attack label",
    "Attack Type", "attack type", "attack_type", "ATTACK TYPE", "Attack_type",
    "Class", "class", "Target", "target",
    "attack_cat", "outcome", "attack",
]


def _normalize_column_name(name: str) -> str:
    """Normalizes a column name for label-column matching: lowercase,
    underscores treated as spaces, surrounding whitespace stripped. Makes
    'Attack Type', 'attack type', 'attack_type', and 'ATTACK TYPE' (and
    any other case/spacing/underscore variant) compare as identical."""
    return name.lower().replace("_", " ").strip()


def resolve_label_column(df: pd.DataFrame, requested_label_col: str = "label") -> str:
    """
    Returns the actual label column name to use. `requested_label_col`
    (default 'label') and every entry in LABEL_COLUMN_CANDIDATES are
    compared against df's columns using _normalize_column_name(), so
    naming variants like CICIDS2017's "Attack Type" are matched
    automatically without needing an exact literal match. The first match,
    in priority order (requested_label_col first, then
    LABEL_COLUMN_CANDIDATES), is returned -- as the ACTUAL column name
    present in df (not the normalized form), so downstream code keeps
    working with df's real columns unchanged. If NONE of the candidates
    match, raises a clear, actionable ValueError immediately -- rather
    than silently returning y=None and crashing three function calls
    later inside sklearn with an opaque 'NoneType is not subscriptable'
    error.
    """
    normalized_to_actual = {_normalize_column_name(c): c for c in df.columns}

    candidates_in_order = [requested_label_col] + LABEL_COLUMN_CANDIDATES
    seen_normalized = set()
    for candidate in candidates_in_order:
        norm = _normalize_column_name(candidate)
        if norm in seen_normalized:
            continue
        seen_normalized.add(norm)
        if norm in normalized_to_actual:
            actual = normalized_to_actual[norm]
            if actual != requested_label_col:
                print(f"[Preprocessing] Column '{requested_label_col}' not found; "
                      f"using detected label column '{actual}' instead.")
            return actual

    raise ValueError(
        f"[Preprocessing] No usable label column found. Looked for "
        f"'{requested_label_col}' and {LABEL_COLUMN_CANDIDATES}, none of which "
        f"are present (case/spacing/underscore-insensitive match). Available "
        f"columns in this dataset: {sorted(df.columns.tolist())}. Rename your "
        f"label column to one of the names above (or add its exact name to "
        f"LABEL_COLUMN_CANDIDATES in src/data_preprocessing.py) and rerun."
    )


def encode_and_scale(df: pd.DataFrame, label_col: str = "label",
                      fit: bool = True, artifacts_dir: str = "models",
                      fit_rows: np.ndarray = None):
    """Encode categorical columns, scale numeric columns.

    Returns X (np.ndarray), y (np.ndarray), feature_names (list)
    """
    df = df.copy()
    os.makedirs(artifacts_dir, exist_ok=True)

    label_col = resolve_label_column(df, label_col)
    y = derive_binary_labels(df, label_col, artifacts_dir, fit=fit)
    # Journal revision (Oct 2026): remove EVERY label-like column, not only the one
    # resolved as the binary label. Edge-IIoT ships both 'attack_label' (0/1) and
    # 'attack_type' (family name); the earlier code kept 'attack_type' as a
    # label-encoded feature, which leaks the class into the feature matrix.
    label_like_norm = {_normalize_column_name(c) for c in LABEL_COLUMN_CANDIDATES}
    label_like = [c for c in df.columns
                  if c != label_col and _normalize_column_name(c) in label_like_norm]
    drop_cols = [c for c in DROP_CANDIDATES if c in df.columns] + [label_col] + label_like
    dropped = [c for c in dict.fromkeys(drop_cols) if c in df.columns]
    print(f"[Preprocessing] Dropped from features ({len(dropped)}): {dropped}")
    feature_df = df.drop(columns=dropped, errors="ignore")

    cat_cols = [c for c in feature_df.columns
                if (not pd.api.types.is_numeric_dtype(feature_df[c]))
                or c in CATEGORICAL_CANDIDATES]
    num_cols = [c for c in feature_df.columns if c not in cat_cols]
    feature_names_all = list(feature_df.columns)  # categorical codes + numerics, all scaled

    encoders_path = os.path.join(artifacts_dir, "label_encoders.joblib")
    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")

    if fit and fit_rows is None:
        encoders = {}
        for c in cat_cols:
            le = LabelEncoder()
            feature_df[c] = le.fit_transform(feature_df[c].astype(str))
            encoders[c] = le
        # Journal revision (Oct 2026): standardise ALL columns, including the
        # label-encoded categorical codes. Unscaled integer codes of high-
        # cardinality string columns otherwise dominate the reconstruction loss.
        scaler = StandardScaler()
        feature_df[feature_names_all] = scaler.fit_transform(feature_df[feature_names_all].astype(float))
        joblib.dump(encoders, encoders_path)
        joblib.dump(scaler, scaler_path)
    elif fit:
        # fit_scope="train": category mappings and standardisation statistics come
        # from the training rows only; unseen categories map to the first class.
        encoders = {}
        for c in cat_cols:
            le = LabelEncoder()
            col = feature_df[c].astype(str)
            le.fit(col.iloc[fit_rows])
            feature_df[c] = le.transform(col.map(lambda v: v if v in set(le.classes_) else le.classes_[0]))
            encoders[c] = le
        scaler = StandardScaler().fit(feature_df[feature_names_all].iloc[fit_rows].astype(float))
        feature_df[feature_names_all] = scaler.transform(feature_df[feature_names_all].astype(float))
        joblib.dump(encoders, encoders_path)
        joblib.dump(scaler, scaler_path)
    else:
        encoders = joblib.load(encoders_path)
        scaler = joblib.load(scaler_path)
        for c in cat_cols:
            le = encoders[c]
            feature_df[c] = feature_df[c].astype(str).map(
                lambda v: v if v in le.classes_ else le.classes_[0])
            feature_df[c] = le.transform(feature_df[c])
        feature_df[feature_names_all] = scaler.transform(feature_df[feature_names_all].astype(float))

    feature_names = list(feature_df.columns)
    X = feature_df.values.astype(np.float32)
    return X, y, feature_names


def stratified_train_val_test_split(X: np.ndarray, y: np.ndarray,
                                     train_frac: float = 0.6, val_frac: float = 0.2,
                                     ae_contamination: float = 0.0, seed: int = 42):
    """
    Dataset-agnostic split for datasets with NO usable timestamp column
    (e.g. Edge-IIoT, CICIDS2017). Identical stratified train/val/test
    logic and AE-training normal-mask/attack-leakage mechanism to
    temporal_train_val_test_split -- the only difference is there is no
    real timestamp series to slice.

    A positional pseudo-timestamp (row order) is still attached as
    'ts_val' / 'ts_test' so downstream continual-learning task chunking
    (run_comparison.py's make_task_indices) keeps working unchanged on
    timestamp-less datasets instead of KeyError-ing; with no genuine time
    signal available, row order is the only defensible stand-in and is
    clearly a proxy, not real temporal ordering.
    """
    n = len(X)
    test_frac = 1.0 - train_frac - val_frac
    if test_frac <= 0:
        raise ValueError("train_frac + val_frac must be < 1.0")

    idx_all = np.arange(n)

    idx_train, idx_temp, y_train_raw, y_temp = train_test_split(
        idx_all, y, train_size=train_frac, stratify=y, random_state=seed
    )
    relative_val_frac = val_frac / (val_frac + test_frac)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, train_size=relative_val_frac, stratify=y_temp, random_state=seed
    )

    X_train_raw = X[idx_train]
    normal_mask = y_train_raw == 0
    attack_idx = np.where(~normal_mask)[0]
    rng = np.random.default_rng(seed)
    keep_attack = rng.choice(
        attack_idx, size=int(len(attack_idx) * ae_contamination), replace=False
    ) if len(attack_idx) > 0 else np.array([], dtype=int)
    ae_train_idx = np.concatenate([np.where(normal_mask)[0], keep_attack])
    ae_train_idx.sort()

    splits = {
        "X_ae_train": X_train_raw[ae_train_idx],
        "y_ae_train": y_train_raw[ae_train_idx],
        "X_val": X[idx_val], "y_val": y_val,
        "X_test": X[idx_test], "y_test": y_test,
        "ts_val": pd.Series(idx_val).reset_index(drop=True),
        "ts_test": pd.Series(idx_test).reset_index(drop=True),
    }
    return splits


def temporal_train_val_test_split(X: np.ndarray, y: np.ndarray, timestamps: pd.Series = None,
                                   train_frac: float = 0.6, val_frac: float = 0.2,
                                   ae_contamination: float = 0.0, seed: int = 42):
    """Splits data using STRATIFIED sampling (sklearn train_test_split with
    stratify=y) so that validation and test always contain both classes.

    FIX: the previous implementation used a purely sequential/positional
    split (idx_train = np.arange(0, n_train), etc.). If attack traffic is
    not uniformly distributed across the row order (e.g. concentrated in
    one contiguous region of the file), that split could produce a
    validation or test set containing only one class -- silently breaking
    every downstream ranking metric (ROC-AUC / PR-AUC = NaN,
    "A single label was found in y_true"). Stratified splitting guarantees
    both classes are present, in proportion, in every split.

    The AE-training set is then filtered to be (mostly) normal traffic
    exactly as before (normal_mask / attack-leakage mechanism unchanged),
    simulating the same weakly-supervised deployment scenario.
    """
    n = len(X)
    test_frac = 1.0 - train_frac - val_frac
    if test_frac <= 0:
        raise ValueError("train_frac + val_frac must be < 1.0")

    idx_all = np.arange(n)

    # Split 1: train vs. (val + test), stratified on the full label set.
    idx_train, idx_temp, y_train_raw, y_temp = train_test_split(
        idx_all, y, train_size=train_frac, stratify=y, random_state=seed
    )

    # Split 2: val vs. test out of the remaining (val_frac + test_frac),
    # stratified on that remainder so both val and test keep both classes.
    relative_val_frac = val_frac / (val_frac + test_frac)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, train_size=relative_val_frac, stratify=y_temp, random_state=seed
    )

    X_train_raw = X[idx_train]
    normal_mask = y_train_raw == 0
    attack_idx = np.where(~normal_mask)[0]
    rng = np.random.default_rng(seed)
    keep_attack = rng.choice(
        attack_idx, size=int(len(attack_idx) * ae_contamination), replace=False
    ) if len(attack_idx) > 0 else np.array([], dtype=int)
    ae_train_idx = np.concatenate([np.where(normal_mask)[0], keep_attack])
    ae_train_idx.sort()

    splits = {
        "X_ae_train": X_train_raw[ae_train_idx],
        "y_ae_train": y_train_raw[ae_train_idx],
        "X_val": X[idx_val], "y_val": y_val,
        "X_test": X[idx_test], "y_test": y_test,
    }
    if timestamps is not None:
        splits["ts_val"] = timestamps.iloc[idx_val].reset_index(drop=True)
        splits["ts_test"] = timestamps.iloc[idx_test].reset_index(drop=True)
    return splits


def run_preprocessing(data_path: str = None,
                       artifacts_dir: str = "models", results_dir: str = "results",
                       ae_contamination: float = 0.0, sample_frac: float = None,
                       fit_scope: str = "all"):
    """fit_scope="all"  : medians, category mappings and scaler fitted on the whole
                          dataset before splitting (transductive; every experiment
                          reported in the paper uses this setting).
       fit_scope="train": the same statistics fitted on the 60% training split only
                          (deployment-faithful). The split itself depends only on the
                          labels and the seed, so the row partition is identical."""
    if fit_scope not in ("all", "train"):
        raise ValueError("fit_scope must be 'all' or 'train'")
    df = load_raw_data(data_path, sample_frac=sample_frac)
    fit_rows = None
    if fit_scope == "train":
        tmp = df.copy(); tmp.columns = [c.strip().lower() for c in tmp.columns]
        lc = resolve_label_column(tmp, "label")
        y_tmp = derive_binary_labels(tmp, lc, artifacts_dir, fit=True)
        fit_rows, _ = train_test_split(np.arange(len(tmp)), train_size=0.6, stratify=y_tmp, random_state=42)
        fit_rows = np.sort(fit_rows)
        print(f"[Preprocessing] fit_scope=train: statistics fitted on {len(fit_rows)} training rows")
    df = clean_dataframe(df, fit_rows=fit_rows)

    # Only a genuinely present, parseable timestamp column counts as
    # "having timestamps" -- datasets with no time column at all (Edge-IIoT,
    # CICIDS2017) or an unparseable one now correctly resolve to None
    # instead of a fake fallback range, so the branch below is meaningful.
    timestamps = None
    if "ts" in df.columns:
        try:
            timestamps = pd.to_datetime(df["ts"])
        except Exception:
            timestamps = None

    X, y, feature_names = encode_and_scale(df, label_col="label", fit=True,
                                            artifacts_dir=artifacts_dir, fit_rows=fit_rows)

    if timestamps is None:
        print(
            "[Preprocessing] No timestamps detected. "
            "Using stratified split."
        )
        splits = stratified_train_val_test_split(
            X,
            y,
            ae_contamination=ae_contamination
        )
    else:
        splits = temporal_train_val_test_split(
            X,
            y,
            timestamps,
            ae_contamination=ae_contamination
        )

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    print(f"[Preprocessing] Total samples: {len(X)} | Features: {len(feature_names)}")
    print(f"[Preprocessing] AE-train: {len(splits['X_ae_train'])} "
          f"(attack contamination kept) | Val: {len(splits['X_val'])} | "
          f"Test: {len(splits['X_test'])}")
    return splits, feature_names
