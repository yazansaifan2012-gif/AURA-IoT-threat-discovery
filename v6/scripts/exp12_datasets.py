r"""
exp12_datasets.py  --  Part 4 of the AURA v6 bundle: extra IoT datasets and non-random splits
==============================================================================================
Loaders that map three further IoT datasets into the release's preprocessing conventions, a
seeded, documented sub-sampling rule with a manifest, and the split builders used by
exp12_security.py (random stratified 60/20/20 as in the release, host-disjoint, time-ordered).

Datasets (file layout as distributed by the dataset authors)
  NF-ToN-IoT-v2, NF-BoT-IoT-v2   UQ NetFlow v2 CSVs (Sarhan et al.): 43 NetFlow features plus
                                 Label (0/1) and Attack (family name, "Benign" for normal flows).
                                 Folder searched recursively for NF-ToN-IoT-v2*.csv / NF-BoT-IoT-v2*.csv
                                 (a .csv.gz works too).
  IoT-23                         Zeek conn.log.labeled files (Stratosphere Lab, "lighter" version), one per
                                 capture folder; label column 'label' (Benign / Malicious) and
                                 'detailed-label' (family, '-' for benign). Folder searched recursively.
  TON-IoT, Edge-IIoT, CICIoT2023, CICIDS2017   the release datasets (only needed here for the
                                 host-disjoint / time-ordered split; the random split of these goes
                                 through the release's run_preprocessing unchanged).

Canonical frame returned by every loader: feature columns + 'label' (int 0/1) + three side columns that
NEVER enter the feature matrix: '__family' (str), '__host' (source address, str or missing),
'__ts' (float seconds or NaN). Identifier columns are dropped from the features:
  NF-v2   IPV4_SRC_ADDR, IPV4_DST_ADDR (addresses), L4_SRC_PORT (ephemeral port), L4_DST_PORT
          (port number used as an identifier; --keep_dst_port keeps it as a service feature),
          DNS_QUERY_ID (random transaction id), Attack (family name = label leak)
  IoT-23  ts, uid, id.orig_h, id.resp_h, id.orig_p, id.resp_p (same option), tunnel_parents,
          local_orig, local_resp, label, detailed-label
Everything else is passed to the release's clean_dataframe / encode_and_scale (categorical columns:
non-numeric dtype or the release's CATEGORICAL_CANDIDATES; all columns standardised).

Sub-sampling (two passes over the files, deterministic for a given seed; written to a manifest)
  pass 1 counts flows per family (benign = one family). Quotas: benign = min(#benign, benign_cap);
  attack budget = n_rows - benign quota, shared over the attack families as
  min(n_f, min_per_family) each, the rest proportionally to the remaining counts (largest remainder).
  For each family, the kept flows are a uniform random subset (numpy default_rng(seed)) of that
  family's occurrences, chosen by occurrence number; pass 2 keeps exactly those rows.
  Default n_rows 300,000, benign_cap 150,000, min_per_family 500 (rare families survive for hold-outs).
  The sample is cached as <cache_dir>/<name>_n<n>_b<cap>_m<min>_s<seed>.csv.gz with a .manifest.json
  (source files with size and mtime, per-family totals and kept counts, dropped columns, rule).

Splits (prepare_dataset)
  random  stratified 60/20/20 with random_state 42 (identical logic to the release split)
  host    host-disjoint: every SOURCE address goes to exactly one of train/val/test; the assignment
          is the best of n_trials seeded random host orders filled greedily toward 60/20/20 of the
          rows, subject to >= min_attack attacks and >= min_benign benign flows in val and test and
          >= min_benign benign flows in train. Destination addresses can be shared (servers,
          gateways); the manifest reports how many are.
  time    contiguous 60/20/20 in time order (needs a timestamp; IoT-23 has one, NF-v2 does not)
Preprocessing statistics (medians, category maps, scaler) are fitted on the TRAINING rows only by
default (fit_scope='train'; 'all' reproduces the release's transductive setting).
"""
import os
import re
import glob
import json
import time
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_preprocessing import clean_dataframe, encode_and_scale, load_raw_data

SIDE = ("__family", "__host", "__ts")
EXTRA_DATASETS = ("NF-ToN-IoT-v2", "NF-BoT-IoT-v2", "IoT-23")
RELEASE_DATASETS = ("TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017")

# ---------------------------------------------------------------------------------------------
# NF-v2 (UQ NetFlow v2)
# ---------------------------------------------------------------------------------------------
NF_V2_COLUMNS = [
    "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES",
    "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
    "Label", "Attack"]
NF_DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID", "Attack", "Label"]
# PROTOCOL and L7_PROTO are numeric codes of a category: encoded as categories
NF_CATEGORICAL = ["PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"]

# ---------------------------------------------------------------------------------------------
# IoT-23 (Zeek conn.log.labeled)
# ---------------------------------------------------------------------------------------------
IOT23_FIELDS = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration",
                "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history",
                "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents", "label",
                "detailed-label"]
IOT23_NUMERIC = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes",
                 "resp_pkts", "resp_ip_bytes"]
IOT23_DROP = ["ts", "uid", "id.orig_h", "id.resp_h", "id.orig_p", "id.resp_p", "tunnel_parents", "local_orig",
              "local_resp", "label", "detailed-label"]

# host / family / timestamp columns of the release datasets (names after lower-casing)
RELEASE_META = {
    "TON-IoT": {"host": ["src_ip"], "dst": ["dst_ip"], "family": ["type"], "ts": ["ts"]},
    "Edge-IIoT": {"host": ["ip.src_host"], "dst": ["ip.dst_host"], "family": ["attack_type"], "ts": []},
    "CICIoT2023": {"host": [], "dst": [], "family": ["label"], "ts": []},
    "CICIDS2017": {"host": ["source ip", "src ip"], "dst": ["destination ip", "dst ip"], "family": ["label"],
                   "ts": ["timestamp"]},
}


# =============================================================================================
# file discovery
# =============================================================================================
def find_files(root, name):
    root = os.path.expanduser(str(root))
    if os.path.isfile(root):
        return [root]
    if not os.path.isdir(root):
        return []
    if name == "IoT-23":
        pats = ["**/conn.log.labeled", "**/*.conn.log.labeled", "**/conn.log.labeled.csv", "**/*conn*.labeled*"]
    else:
        stem = name.lower().replace("-", "").replace("_", "")
        out = []
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            b = os.path.basename(p).lower()
            if os.path.isfile(p) and (b.endswith(".csv") or b.endswith(".csv.gz")) and \
                    b.replace("-", "").replace("_", "").startswith(stem):
                out.append(p)
        return out
    out = []
    for pat in pats:
        out += glob.glob(os.path.join(root, pat), recursive=True)
    return sorted(set(p for p in out if os.path.isfile(p)))


def _file_record(p):
    st = os.stat(p)
    return {"path": os.path.abspath(p), "bytes": int(st.st_size), "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                                      time.localtime(st.st_mtime))}


# =============================================================================================
# chunk readers: each yields (canonical-ish raw frame, family Series) per chunk
# =============================================================================================
def _nf_chunks(path, light, chunksize):
    cols = ["Label", "Attack"] if light else None
    for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        lab = pd.to_numeric(ch["Label"], errors="coerce").fillna(1).astype(int)
        fam = ch["Attack"].astype(str).str.strip()
        fam = fam.where(lab.values == 1, "Benign")
        yield ch, fam


def _zeek_header(path):
    """Field names of a Zeek log (the '#fields' line). IoT-23 writes the last three names
    ('tunnel_parents   label   detailed-label') separated by spaces instead of tabs."""
    opener = open
    if path.endswith(".gz"):
        import gzip
        opener = gzip.open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(50):
            line = f.readline()
            if not line:
                break
            if line.startswith("#fields"):
                names = line.rstrip("\n").split("\t")[1:]
                out = []
                for n in names:
                    out += n.split()
                return out, len(names)
    return None, None


def _split_tail(df, names, n_tab):
    """If the last tab field holds 'tunnel_parents label detailed-label' joined by spaces, split it."""
    if n_tab == len(names):
        return df
    last = df.columns[-1]
    k = len(names) - n_tab + 1
    parts = df[last].astype(str).str.strip().str.split(r"\s+", n=k - 1, expand=True)
    for i in range(k):
        df[names[n_tab - 1 + i]] = parts[i] if i in parts.columns else "-"
    if last not in names[n_tab - 1:]:
        df = df.drop(columns=[last])
    return df


def _iot23_chunks(path, light, chunksize):
    names, n_tab = _zeek_header(path)
    if names is None:                       # a CSV export with a header row
        it = pd.read_csv(path, chunksize=chunksize, low_memory=False)
        for ch in it:
            ch.columns = [c.strip().lower() for c in ch.columns]
            yield _iot23_finish(ch, light)
        return
    tab_names = names[:n_tab - 1] + ["__tail"] if n_tab != len(names) else names
    usecols = [len(tab_names) - 1] if light and n_tab != len(names) else (
        [tab_names.index("label"), tab_names.index("detailed-label")] if light else None)
    it = pd.read_csv(path, sep="\t", comment="#", header=None, names=tab_names, usecols=usecols,
                     chunksize=chunksize, dtype=str, na_filter=False, engine="c", quoting=3)
    for ch in it:
        if "__tail" in ch.columns:
            parts = ch["__tail"].astype(str).str.strip().str.split(r"\s+", n=2, expand=True)
            for i, nm in enumerate(names[n_tab - 1:]):
                ch[nm] = parts[i] if i in parts.columns else "-"
            ch = ch.drop(columns=["__tail"])
        yield _iot23_finish(ch, light)


def _iot23_finish(ch, light):
    lab = ch["label"].astype(str).str.strip().str.lower()
    det = ch["detailed-label"].astype(str).str.strip() if "detailed-label" in ch.columns else pd.Series("-", index=ch.index)
    mal = ~lab.str.startswith("benign")
    fam = np.where(mal, np.where(det.isin(["-", "", "nan", "(empty)"]), "Malicious-unspecified", det), "Benign")
    return ch, pd.Series(fam, index=ch.index)


READERS = {"NF-ToN-IoT-v2": _nf_chunks, "NF-BoT-IoT-v2": _nf_chunks, "IoT-23": _iot23_chunks}


# =============================================================================================
# canonical frame per dataset (from a raw chunk)
# =============================================================================================
def canonical_nf(ch, fam, keep_dst_port=False):
    ch = ch.copy()
    out = pd.DataFrame(index=ch.index)
    drop = [c for c in NF_DROP if not (keep_dst_port and c == "L4_DST_PORT")]
    for c in ch.columns:
        if c in drop:
            continue
        if c in NF_CATEGORICAL or (keep_dst_port and c == "L4_DST_PORT"):
            out[c.lower()] = ch[c].astype(str)
        else:
            out[c.lower()] = pd.to_numeric(ch[c], errors="coerce")
    out["label"] = pd.to_numeric(ch["Label"], errors="coerce").fillna(1).astype(int).values
    out["__family"] = fam.values
    out["__host"] = ch["IPV4_SRC_ADDR"].astype(str).values if "IPV4_SRC_ADDR" in ch.columns else None
    out["__dst"] = ch["IPV4_DST_ADDR"].astype(str).values if "IPV4_DST_ADDR" in ch.columns else None
    out["__ts"] = np.nan          # NF-v2 has no timestamps
    return out


def canonical_iot23(ch, fam, keep_dst_port=False):
    out = pd.DataFrame(index=ch.index)
    drop = [c for c in IOT23_DROP if not (keep_dst_port and c == "id.resp_p")]
    for c in ch.columns:
        if c in drop:
            continue
        if c in IOT23_NUMERIC:
            out[c] = pd.to_numeric(ch[c].replace({"-": np.nan, "": np.nan}), errors="coerce")
        else:
            out[c] = ch[c].astype(str).replace({"": "-"})
    out["label"] = (fam.values != "Benign").astype(int)
    out["__family"] = fam.values
    out["__host"] = ch["id.orig_h"].astype(str).values if "id.orig_h" in ch.columns else None
    out["__dst"] = ch["id.resp_h"].astype(str).values if "id.resp_h" in ch.columns else None
    out["__ts"] = pd.to_numeric(ch["ts"], errors="coerce").values if "ts" in ch.columns else np.nan
    return out


CANON = {"NF-ToN-IoT-v2": canonical_nf, "NF-BoT-IoT-v2": canonical_nf, "IoT-23": canonical_iot23}


# =============================================================================================
# two-pass seeded sub-sampling with manifest and cache
# =============================================================================================
def allocate(counts, n_rows, benign_cap, min_per_family):
    """counts: family -> total. Returns family -> kept count (rule in the module docstring)."""
    q = {}
    nb = counts.get("Benign", 0)
    q["Benign"] = int(min(nb, benign_cap if benign_cap else nb))
    att = {f: n for f, n in counts.items() if f != "Benign"}
    budget = max(0, int(n_rows) - q["Benign"]) if n_rows else sum(att.values())
    if sum(att.values()) <= budget:
        q.update({f: int(n) for f, n in att.items()})
        return q
    base = {f: int(min(n, min_per_family)) for f, n in att.items()}
    if sum(base.values()) >= budget:            # too many families for the floor: proportional floor
        tot = sum(base.values())
        raw = {f: budget * b / tot for f, b in base.items()}
    else:
        rest = budget - sum(base.values())
        rem = {f: att[f] - base[f] for f in att}
        tot = sum(rem.values())
        raw = {f: base[f] + (rest * rem[f] / tot if tot else 0.0) for f in att}
    fl = {f: int(np.floor(v)) for f, v in raw.items()}
    left = budget - sum(fl.values())
    for f in sorted(raw, key=lambda f: (-(raw[f] - fl[f]), f))[:max(0, left)]:
        fl[f] += 1
    q.update({f: int(min(fl[f], att[f])) for f in att})
    return q


def sample_dataset(name, root, cache_dir, n_rows=300_000, benign_cap=150_000, min_per_family=500, seed=0,
                   chunksize=1_000_000, keep_dst_port=False, include=None, max_files=None, verbose=True):
    """Seeded two-pass sample of an extra dataset -> (canonical DataFrame, manifest dict). Cached."""
    files = find_files(root, name)
    if include:
        files = [f for f in files if re.search(include, f, flags=re.I)]
    if max_files:
        files = files[:int(max_files)]
    if not files:
        raise FileNotFoundError(f"[exp12-data] no {name} files under {root!r} "
                                f"({'conn.log.labeled' if name == 'IoT-23' else name + '*.csv'})")
    tag = f"{name}_n{n_rows or 'all'}_b{benign_cap or 'all'}_m{min_per_family}_s{seed}{'_dport' if keep_dst_port else ''}"
    if include or max_files:
        h = hashlib.md5(json.dumps([include, max_files]).encode()).hexdigest()[:6]
        tag += f"_f{h}"
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, tag + ".csv.gz")
    mpath = os.path.join(cache_dir, tag + ".manifest.json")
    recs = [_file_record(f) for f in files]
    if os.path.exists(cpath) and os.path.exists(mpath):
        with open(mpath, "r", encoding="utf-8") as f:
            man = json.load(f)
        if [(r["path"], r["bytes"]) for r in man.get("files", [])] == [(r["path"], r["bytes"]) for r in recs]:
            if verbose:
                print(f"[exp12-data] {name}: cached sample {cpath} ({man['n_kept']} rows)")
            df = pd.read_csv(cpath, low_memory=False, float_precision="round_trip")
            for c in ("__family", "__host", "__dst"):
                if c in df.columns:
                    df[c] = df[c].astype(str)
            return _restore_types(name, df), man
        print(f"[exp12-data] {name}: source files changed since the cached sample; re-sampling")
    reader, canon = READERS[name], CANON[name]
    t0 = time.time()
    # ---- pass 1: counts per family
    counts = {}
    for f in files:
        for _, fam in reader(f, True, chunksize):
            for k, v in fam.value_counts().items():
                counts[k] = counts.get(k, 0) + int(v)
        if verbose:
            print(f"[exp12-data] pass 1 {os.path.basename(os.path.dirname(f)) or ''}/{os.path.basename(f)}: "
                  f"running total {sum(counts.values()):,} flows ({time.time() - t0:.0f}s)", flush=True)
    quota = allocate(counts, n_rows, benign_cap, min_per_family)
    rng = np.random.default_rng(seed)
    masks = {}
    for fam_name in sorted(counts):
        n, k = counts[fam_name], quota.get(fam_name, 0)
        m = np.zeros(n, dtype=bool)
        if k > 0:
            m[rng.choice(n, size=k, replace=False)] = True
        masks[fam_name] = m
    # ---- pass 2: keep the chosen occurrences
    seen = {f_: 0 for f_ in counts}
    parts = []
    for f in files:
        for ch, fam in reader(f, False, chunksize):
            ch = ch.reset_index(drop=True)
            fam = fam.reset_index(drop=True)
            ordn = fam.groupby(fam).cumcount().values
            keep = np.zeros(len(ch), dtype=bool)
            for fam_name, idx in fam.groupby(fam).groups.items():
                idx = np.asarray(idx)
                o = seen[fam_name] + ordn[idx]
                keep[idx] = masks[fam_name][o]
                seen[fam_name] += len(idx)
            if keep.any():
                sub = canon(ch[keep], fam[keep], keep_dst_port=keep_dst_port)
                sub["__file"] = os.path.relpath(f, os.path.expanduser(str(root))) if os.path.isdir(
                    os.path.expanduser(str(root))) else os.path.basename(f)
                parts.append(sub)
        if verbose:
            print(f"[exp12-data] pass 2 {os.path.basename(f)}: kept {sum(len(p) for p in parts):,} rows "
                  f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    kept = df["__family"].value_counts().to_dict()
    man = {"dataset": name, "root": os.path.abspath(os.path.expanduser(str(root))), "files": recs,
           "n_total": int(sum(counts.values())), "family_totals": {k: int(v) for k, v in sorted(counts.items())},
           "quota": quota, "family_kept": {k: int(v) for k, v in sorted(kept.items())}, "n_kept": int(len(df)),
           "rule": {"n_rows": n_rows, "benign_cap": benign_cap, "min_per_family": min_per_family, "seed": seed,
                    "description": "benign = min(total, cap); attacks: floor min(n_f, min_per_family), rest "
                                   "proportional (largest remainder); uniform random occurrences per family "
                                   "(numpy default_rng(seed)); two passes, file order sorted"},
           "dropped_identifier_columns": (NF_DROP if name.startswith("NF") else IOT23_DROP),
           "keep_dst_port": bool(keep_dst_port), "seconds": round(time.time() - t0, 1),
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = cpath + ".tmp.gz"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, cpath)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    if verbose:
        print(f"[exp12-data] {name}: {man['n_total']:,} flows -> sample of {len(df):,} "
              f"(benign {kept.get('Benign', 0):,}); cached in {cpath}")
    return _restore_types(name, df), man


def _restore_types(name, df):
    if name.startswith("NF"):
        for c in NF_CATEGORICAL + ["L4_DST_PORT"]:
            if c.lower() in df.columns:
                df[c.lower()] = df[c.lower()].astype(str)
    else:
        for c in df.columns:
            if c not in IOT23_NUMERIC and c not in ("label", "__ts") and df[c].dtype != object:
                df[c] = df[c].astype(str)
    return df


# =============================================================================================
# release datasets in canonical form (for host / time splits)
# =============================================================================================
def _first(cols, cands):
    low = {c.strip().lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None


def load_release_canonical(name, path):
    df = load_raw_data(path)
    df.columns = [c.strip().lower() for c in df.columns]
    meta = RELEASE_META.get(name, {"host": [], "dst": [], "family": [], "ts": []})
    hc = _first(df.columns, meta["host"])
    dc = _first(df.columns, meta["dst"])
    fc = _first(df.columns, meta["family"])
    tc = _first(df.columns, meta["ts"])
    from src.data_preprocessing import resolve_label_column
    lc = resolve_label_column(df, "label")
    lab = df[lc]
    if pd.api.types.is_numeric_dtype(lab) or pd.to_numeric(lab, errors="coerce").notna().all():
        y = pd.to_numeric(lab).astype(int).values
    else:
        y = (~lab.astype(str).str.strip().str.lower().isin(["benign", "benigntraffic", "normal"])).astype(int).values
    fam = df[fc].astype(str).str.strip() if fc is not None else pd.Series(np.where(y == 1, "attack", "Benign"))
    fam = pd.Series(np.where(y == 0, "Benign", fam.values), index=df.index)
    out = df.copy()
    out["label"] = y
    if lc != "label":
        out = out.drop(columns=[lc])
    if fc is not None and fc in out.columns and fc != "label":
        out = out.drop(columns=[fc])
    out["__family"] = fam.values
    out["__host"] = df[hc].astype(str).values if hc is not None else None
    out["__dst"] = df[dc].astype(str).values if dc is not None else None
    if tc is not None:
        ts = pd.to_numeric(df[tc], errors="coerce")
        if ts.isna().all():
            ts = pd.to_datetime(df[tc], errors="coerce", dayfirst=True).astype("int64") / 1e9
        out["__ts"] = ts.values
    else:
        out["__ts"] = np.nan
    return out


# =============================================================================================
# splits
# =============================================================================================
def random_split(y, seed=42):
    """Release logic: stratified 60/20/20, random_state = 42."""
    idx = np.arange(len(y))
    tr, tmp, _, ytmp = train_test_split(idx, y, train_size=0.6, stratify=y, random_state=seed)
    va, te, _, _ = train_test_split(tmp, ytmp, train_size=0.5, stratify=ytmp, random_state=seed)
    y = np.asarray(y)
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
    return tr, va, te, {"split": "random", "seed": seed, "rows_per_split": [len(tr), len(va), len(te)],
                        "attacks_per_split": [int(y[x].sum()) for x in (tr, va, te)],
                        "benign_per_split": [int((y[x] == 0).sum()) for x in (tr, va, te)]}


def host_split(hosts, y, seed=42, target=(0.6, 0.2, 0.2), min_attack=20, min_benign=50, n_trials=2000,
               dst=None):
    """Host-disjoint split by source address (see module docstring)."""
    hosts = pd.Series(hosts).astype(str).values
    y = np.asarray(y).astype(int)
    tab = pd.DataFrame({"h": hosts, "y": y}).groupby("h")["y"].agg(["size", "sum"])
    names = tab.index.values
    n_h = tab["size"].values.astype(float)
    a_h = tab["sum"].values.astype(float)
    b_h = n_h - a_h
    N = n_h.sum()
    tgt = np.asarray(target) * N
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(int(n_trials)):
        order = rng.permutation(len(names))
        cur = np.zeros(3)
        asg = np.empty(len(names), dtype=int)
        for i in order:
            j = int(np.argmax((tgt - cur) / np.maximum(tgt, 1)))
            asg[i] = j
            cur[j] += n_h[i]
        att = np.array([a_h[asg == j].sum() for j in range(3)])
        ben = np.array([b_h[asg == j].sum() for j in range(3)])
        ok = att[1] >= min_attack and att[2] >= min_attack and ben[1] >= min_benign and ben[2] >= min_benign \
            and ben[0] >= min_benign
        cost = np.abs(cur / N - np.asarray(target)).sum() + (0 if ok else 10.0)
        # prefer splits whose val/test attack shares are not extreme
        cost += 0.1 * abs(att[1] / max(att.sum(), 1) - target[1]) + 0.1 * abs(att[2] / max(att.sum(), 1) - target[2])
        if cost < best_cost:
            best, best_cost = asg.copy(), cost
    asg_map = dict(zip(names, best))
    part = np.array([asg_map[h] for h in hosts])
    tr, va, te = (np.where(part == j)[0] for j in range(3))
    rep = {"split": "host", "seed": seed, "n_hosts": int(len(names)), "trials": int(n_trials),
           "hosts_per_split": [int((best == j).sum()) for j in range(3)],
           "rows_per_split": [int(len(tr)), int(len(va)), int(len(te))],
           "row_share": [round(float(len(x) / N), 4) for x in (tr, va, te)],
           "attacks_per_split": [int(y[x].sum()) for x in (tr, va, te)],
           "benign_per_split": [int((y[x] == 0).sum()) for x in (tr, va, te)],
           "largest_host_share": round(float(n_h.max() / N), 4),
           "constraints_met": bool(best_cost < 10.0)}
    if dst is not None:
        d = pd.Series(dst).astype(str).values
        s_tr, s_te = set(d[tr]), set(d[te])
        rep["dst_hosts_shared_train_test"] = int(len(s_tr & s_te))
        rep["src_hosts_also_dst_in_other_split"] = int(len(set(hosts[te]) & s_tr) + len(set(hosts[tr]) & s_te))
    if not rep["constraints_met"]:
        print(f"[exp12-data] WARNING: host split could not meet the class constraints: {rep}")
    return np.sort(tr), np.sort(va), np.sort(te), rep


def time_split(ts, y, target=(0.6, 0.2, 0.2)):
    ts = np.asarray(ts, dtype=float)
    if not np.isfinite(ts).any():
        raise ValueError("time split needs timestamps; this dataset has none")
    order = np.argsort(np.where(np.isfinite(ts), ts, np.inf), kind="mergesort")
    n = len(order)
    a, b = int(round(target[0] * n)), int(round((target[0] + target[1]) * n))
    tr, va, te = np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:])
    y = np.asarray(y)
    rep = {"split": "time", "rows_per_split": [int(len(tr)), int(len(va)), int(len(te))],
           "attacks_per_split": [int(y[x].sum()) for x in (tr, va, te)],
           "benign_per_split": [int((y[x] == 0).sum()) for x in (tr, va, te)]}
    for nm, x in (("val", va), ("test", te)):
        if len(set(y[x].tolist())) < 2:
            raise ValueError(f"time split: the {nm} window holds one class only: {rep}")
    return tr, va, te, rep


# =============================================================================================
# canonical frame -> release-format splits
# =============================================================================================
def prepare_dataset(df, split="random", fit_scope="train", artifacts_dir="models_v6_part4", split_seed=42,
                    holdout_prefixes=None, host_kw=None):
    """Canonical frame -> dict with the keys exp12_security uses:
         X_tr_ben, X_tr_att, X_val, y_val, X_test, y_test, fam_val, fam_test, fam_tr_att,
         [X_h, y_h, fam_h] (family hold-out), feature_names, report.
    Hold-out: rows whose family starts with one of holdout_prefixes are removed before the split and
    encoded with the fitted transform (the exp2 protocol)."""
    os.makedirs(artifacts_dir, exist_ok=True)
    df = df.reset_index(drop=True)
    fam = df["__family"].astype(str).values
    held = np.zeros(len(df), dtype=bool)
    if holdout_prefixes:
        fl = pd.Series(fam).str.lower()
        for p in holdout_prefixes:
            held |= fl.str.startswith(p.lower()).values
        if not held.any():
            raise ValueError(f"no family matches {holdout_prefixes}; families: {sorted(set(fam))[:30]}")
    pool = df[~held].reset_index(drop=True)
    fam_p = pool["__family"].astype(str).values
    y = pool["label"].astype(int).values
    if split == "random":
        tr, va, te, rep = random_split(y, split_seed)
    elif split == "host":
        if pool["__host"].isna().all() or (pool["__host"].astype(str) == "None").all():
            raise ValueError("host split needs a source-address column; this dataset has none")
        tr, va, te, rep = host_split(pool["__host"].values, y, seed=split_seed,
                                     dst=pool["__dst"].values if "__dst" in pool.columns and pool["__dst"].notna().any() else None,
                                     **(host_kw or {}))
    elif split == "time":
        tr, va, te, rep = time_split(pool["__ts"].values, y)
    else:
        raise ValueError(split)
    side = [c for c in pool.columns if c.startswith("__")]
    feat = pool.drop(columns=side)
    fit_rows = tr if fit_scope == "train" else None
    feat_c = clean_dataframe(feat, fit_rows=fit_rows)
    X, yy, names = encode_and_scale(feat_c, label_col="label", fit=True, artifacts_dir=artifacts_dir, fit_rows=fit_rows)
    assert (yy == y).all()
    # With a host- or time-disjoint split a column can be entirely missing in the TRAINING rows, so its
    # train-fitted median is NaN and the NaN survives scaling. Such a column carries no training signal:
    # set it to 0 (the scaled training mean) everywhere and report how many columns were affected.
    X = np.asarray(X, dtype=np.float32)
    bad_cols = int(np.isnan(X).any(axis=0).sum())
    if bad_cols:
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"[exp12_datasets] {bad_cols} column(s) had no non-missing training value; set to 0", flush=True)
    ytr = y[tr]
    D = {"X_tr_ben": X[tr][ytr == 0], "X_tr_att": X[tr][ytr == 1], "fam_tr_att": fam_p[tr][ytr == 1],
         "X_val": X[va], "y_val": y[va], "fam_val": fam_p[va], "X_test": X[te], "y_test": y[te], "fam_test": fam_p[te],
         "feature_names": list(names)}
    if held.any():
        hd = df[held].reset_index(drop=True)
        hf = clean_dataframe(hd.drop(columns=side), fit_rows=None)
        # medians for NaN in the held rows come from the held rows themselves only if a column is all-NaN in the
        # pool; otherwise encode with the fitted transform (fit=False) as exp2 does
        Xh, yh, _ = encode_and_scale(hf, label_col="label", fit=False, artifacts_dir=artifacts_dir)
        Xh = np.nan_to_num(np.asarray(Xh, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        D.update({"X_h": Xh, "y_h": yh, "fam_h": hd["__family"].astype(str).values})
    rep.update({"fit_scope": fit_scope, "n_features": int(X.shape[1]), "n_pool": int(len(pool)),
                "n_heldout": int(held.sum()), "holdout_prefixes": holdout_prefixes or [],
                "n_train_benign": int((ytr == 0).sum()), "n_train_attack": int((ytr == 1).sum()),
                "n_val": int(len(va)), "n_test": int(len(te))})
    D["report"] = rep
    return D


def load_extra(name, args, cache_dir):
    """Sample (or read the cached sample of) an extra dataset with the CLI settings of exp12_security."""
    root = {"NF-ToN-IoT-v2": args.nf_root, "NF-BoT-IoT-v2": args.nf_root, "IoT-23": args.iot23_root}[name]
    n_rows = args.extra_rows
    return sample_dataset(name, root, cache_dir, n_rows=n_rows, benign_cap=args.extra_benign_cap,
                          min_per_family=args.extra_min_family, seed=args.extra_sample_seed,
                          keep_dst_port=args.keep_dst_port,
                          include=getattr(args, "iot23_include", None) if name == "IoT-23" else None,
                          max_files=getattr(args, "iot23_max_files", None) if name == "IoT-23" else None)
