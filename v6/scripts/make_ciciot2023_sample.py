# -*- coding: utf-8 -*-
r"""
make_ciciot2023_sample.py  --  documented, seeded CICIoT2023 sample (audit M6; run 4)
====================================================================================
The paper's CICIoT2023 file is an undocumented 79,935-flow sample with 1,859 benign flows, so the
benign calibration reference B has 93 flows and alpha = 0.01 cannot be reached. This script builds
a sample from the OFFICIAL CIC-IoT-2023 CSV release with a written-down rule and a manifest.

Input  --src : a folder with the official CSV files, either the 169 "part-*.csv" files of the
               CSV/ folder of the release or the merged files (MERGED_CSV/Merged01.csv ...).
               Sub-folders are searched (2 levels). Download: https://www.unb.ca/cic/datasets/iotdataset-2023.html
               Column `label` (any case) with 34 classes: BenignTraffic + 33 attack classes
               (DDoS-*, DoS-*, Mirai-*, Recon-*, Spoofing, Web, BruteForce ...).

Sampling rule (all random choices from numpy default_rng(--seed), default seed 2023)
  1. The CSV files are put in a seeded random order. Files are taken in that order until the
     benign rows of the files taken reach --n_benign (default 40,000). These files are the
     "files used"; no row of any other file is read for the sample.
  2. EVERY benign row of the files used is kept.
  3. The attack budget is --total (default 200,000) minus the number of benign rows. It is split
     over the attack classes in proportion to their counts in the files used, then clipped to
     [floor, cap] = [--min_per_class (500), --max_per_class (15,000)], and the remaining budget is
     re-distributed among the classes that are neither at their cap nor exhausted (water-filling),
     so the attack rows add up to the budget exactly unless the files used do not hold enough.
     A class with fewer rows than the floor is taken completely.
  4. Inside every attack class the rows are drawn uniformly without replacement.
  5. The output rows are shuffled (same generator) and written with the original columns.
  The schema of every file used must be identical (same rule as the release loader).
Two passes: pass 1 reads only the label column of the files (cheap) and fixes the rule above;
pass 2 reads the files used once more and copies exactly the chosen rows. Memory stays small.

Output (--out_dir, default <data_root>/CICIOT2023_v2)
  ciciot2023_v2.csv            the only .csv in that folder (the release loader concatenates every .csv)
  ciciot2023_v2_manifest.json  seed, rule parameters, files used (+ size, sha256), per-class counts in the
                               files used and in the sample, sha256 of the output
  ciciot2023_v2_README.txt     the rule in words, for the data section of the paper

Usage
  py make_ciciot2023_sample.py --src D:\CICIoT2023\CSV --data_root data
  python make_ciciot2023_sample.py --src ~/Yazan/datasets/CICIoT2023_official/CSV --data_root ~/Yazan/datasets
  ... --count_only           (pass 1 only: per-file and per-class counts, nothing written)
"""
import os
import re
import sys
import glob
import json
import time
import hashlib
import argparse
import datetime

import numpy as np
import pandas as pd

BENIGN_ALIASES = {"benign", "benigntraffic", "normal"}
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_path(s):
    s = os.path.expanduser(str(s).strip().strip('"'))
    if os.sep == "/" and not re.match(r"^[A-Za-z]:\\", s):
        s = s.replace("\\", "/")
    return s


def under(root, p):
    q = norm_path(p)
    return q if (os.path.isabs(q) or not root) else os.path.join(norm_path(root), q)


INSTRUCTIONS = r"""
The folder with the official CIC-IoT-2023 CSV files was not found: {src}

How to get it
  1. Open https://www.unb.ca/cic/datasets/iotdataset-2023.html and follow the download link
     (CICIoT2023 -> CSV). The CSV folder holds 169 files named part-00000-...csv
     (about 13 GB); the MERGED_CSV folder holds Merged01.csv ... Merged63.csv. Either works.
  2. Unpack them into one folder, e.g.
        Windows : D:\datasets\CICIoT2023\CSV\part-00000-....csv
        Linux   : ~/Yazan/datasets/CICIoT2023_official/CSV/part-00000-....csv
  3. Run again with --src pointing at that folder, e.g.
        py make_ciciot2023_sample.py --src D:\datasets\CICIoT2023\CSV --data_root data
        python make_ciciot2023_sample.py --src ~/Yazan/datasets/CICIoT2023_official/CSV --data_root ~/Yazan/datasets
"""


def find_csvs(src):
    files = []
    for pat in ("*.csv", "*/*.csv", "*/*/*.csv"):
        files += glob.glob(os.path.join(src, pat))
    files = sorted(set(os.path.normpath(f) for f in files))
    return files


def label_column(path):
    cols = pd.read_csv(path, nrows=0).columns
    for c in cols:
        if c.strip().lower() == "label":
            return c, list(cols)
    raise SystemExit(f"{path}: no 'label' column (columns: {list(cols)[:10]} ...)")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def allocate(counts, budget, floor, cap):
    """Water-filling allocation of `budget` rows over classes {name: available}. Proportional start,
    each class within [min(floor, available), min(cap, available)], the sum equals budget unless the
    classes cannot hold it. Deterministic (ties broken by class name)."""
    names = sorted(counts)
    avail = np.array([counts[n] for n in names], dtype=np.int64)
    hi = np.minimum(avail, cap)
    lo = np.minimum(avail, floor)
    if budget <= lo.sum():                       # budget below the floors: proportional to the floors
        alloc = np.floor(lo * budget / max(lo.sum(), 1)).astype(np.int64)
    else:
        alloc = lo.copy()
        rest = budget - alloc.sum()
        for _ in range(100):
            room = hi - alloc
            open_ = room > 0
            if rest <= 0 or not open_.any():
                break
            w = avail * open_
            share = np.floor(rest * w / w.sum()).astype(np.int64)
            share = np.minimum(share, room)
            if share.sum() == 0:                  # spread the last few rows one by one, largest classes first
                for i in np.argsort(-w, kind="mergesort"):
                    if rest == 0:
                        break
                    if room[i] > 0:
                        alloc[i] += 1
                        rest -= 1
                break
            alloc += share
            rest -= share.sum()
    total_cap = int(min(budget, hi.sum()))
    # exact top-up / trim against rounding (largest classes first)
    order = np.argsort(-avail, kind="mergesort")
    i = 0
    while alloc.sum() < total_cap and i < 10 * len(names):
        j = order[i % len(names)]
        if alloc[j] < hi[j]:
            alloc[j] += 1
        i += 1
    return {n: int(a) for n, a in zip(names, alloc)}


def main():
    p = argparse.ArgumentParser(description="Documented, seeded CICIoT2023 sample from the official CSV release",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=str, default=None, help="folder with the official part-*.csv or Merged*.csv files")
    p.add_argument("--data_root", type=str, default="data", help="project data folder (default: data)")
    p.add_argument("--out_dir", type=str, default="CICIOT2023_v2", help="relative to --data_root unless absolute")
    p.add_argument("--out_name", type=str, default="ciciot2023_v2.csv")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--n_benign", type=int, default=40000, help="collect files until at least this many benign rows")
    p.add_argument("--total", type=int, default=200000, help="target number of rows (benign + attack)")
    p.add_argument("--min_per_class", type=int, default=500)
    p.add_argument("--max_per_class", type=int, default=15000)
    p.add_argument("--max_files", type=int, default=None, help="optional upper bound on the number of files used")
    p.add_argument("--count_only", action="store_true")
    p.add_argument("--no_input_hash", action="store_true", help="skip sha256 of the input files (saves a few minutes)")
    p.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = p.parse_args()

    src = norm_path(a.src) if a.src else None
    if not src or not os.path.isdir(src):
        print(INSTRUCTIONS.format(src=src or "(no --src given)"))
        return 2
    files = find_csvs(src)
    if not files:
        print(INSTRUCTIONS.format(src=src + "  (folder exists but holds no .csv file)"))
        return 2
    out_dir = under(a.data_root, a.out_dir)
    out_csv = os.path.join(out_dir, a.out_name)
    if os.path.exists(out_csv) and not (a.force or a.count_only):
        raise SystemExit(f"{out_csv} exists; use --force to overwrite (or another --out_dir)")
    rng = np.random.default_rng(a.seed)
    order = [files[i] for i in rng.permutation(len(files))]
    log(f"{len(files)} CSV files under {src}; seeded order (seed {a.seed}) starts with "
        f"{[os.path.basename(f) for f in order[:3]]}")

    # ---------------- pass 1: labels only
    used, labels, schema, t0 = [], [], None, time.time()
    n_ben = 0
    for f in order:
        lc, cols = label_column(f)
        if schema is None:
            schema = cols
        elif [c.strip().lower() for c in cols] != [c.strip().lower() for c in schema]:
            raise SystemExit(f"schema of {os.path.basename(f)} differs from {os.path.basename(used[0])}; "
                             f"refusing to mix files of different schemas")
        lab = pd.read_csv(f, usecols=[lc], dtype=str)[lc].astype(str).str.strip()
        used.append(f)
        labels.append(lab.values)
        nb = int(lab.str.lower().isin(BENIGN_ALIASES).sum())
        n_ben += nb
        log(f"pass 1: {os.path.basename(f)}: {len(lab):,} rows, {nb:,} benign (total benign {n_ben:,})")
        if n_ben >= a.n_benign or (a.max_files and len(used) >= a.max_files):
            break
    if n_ben < a.n_benign:
        log(f"WARNING: all {len(used)} files read hold only {n_ben:,} benign rows (< {a.n_benign:,}); all are used")
    all_lab = np.concatenate(labels)
    file_id = np.concatenate([np.full(len(l), i, dtype=np.int32) for i, l in enumerate(labels)])
    row_in_file = np.concatenate([np.arange(len(l), dtype=np.int64) for l in labels])
    is_ben = pd.Series(all_lab).str.lower().isin(BENIGN_ALIASES).values
    classes, inv = np.unique(all_lab, return_inverse=True)
    cnt = {str(c): int(n) for c, n in zip(classes, np.bincount(inv))}
    att_cnt = {c: n for c, n in cnt.items() if c.lower() not in BENIGN_ALIASES}
    budget = max(a.total - n_ben, 0)
    alloc = allocate(att_cnt, budget, a.min_per_class, a.max_per_class)
    log(f"pass 1 done in {time.time() - t0:.0f}s: {len(used)} files, {len(all_lab):,} rows, {n_ben:,} benign, "
        f"{len(att_cnt)} attack classes, attack budget {budget:,} -> {sum(alloc.values()):,} allocated")
    for c in sorted(att_cnt, key=lambda c: -att_cnt[c]):
        log(f"    {c:32s} available {att_cnt[c]:>9,}  -> sampled {alloc[c]:>7,}")
    if a.count_only:
        return 0

    # ---------------- choose rows (global positions), then pass 2
    chosen = [np.where(is_ben)[0]]
    for ci, c in enumerate(classes):
        c = str(c)
        if c not in alloc or alloc[c] == 0:
            continue
        pos = np.where(inv == ci)[0]
        chosen.append(np.sort(rng.choice(pos, size=alloc[c], replace=False)))
    chosen = np.sort(np.concatenate(chosen))
    os.makedirs(out_dir, exist_ok=True)
    others = [x for x in glob.glob(os.path.join(out_dir, "*.csv")) if os.path.abspath(x) != os.path.abspath(out_csv)]
    if others:
        raise SystemExit(f"{out_dir} already holds other CSV files {others}; the release loader would concatenate them. "
                         f"Use an empty --out_dir.")
    parts, t0 = [], time.time()
    for i, f in enumerate(used):
        rows = row_in_file[chosen[file_id[chosen] == i]]
        if len(rows) == 0:
            continue
        df = pd.read_csv(f, low_memory=False)
        if len(df) != len(labels[i]):
            raise SystemExit(f"{f} changed between the two passes")
        part = df.iloc[rows]
        lc = [c for c in part.columns if c.strip().lower() == "label"][0]
        if not np.array_equal(part[lc].astype(str).str.strip().values, labels[i][rows]):
            raise SystemExit(f"{f}: labels differ between the two passes")
        parts.append(part)
        log(f"pass 2: {os.path.basename(f)}: {len(rows):,} rows taken")
        del df
    out = pd.concat(parts, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    tmp = out_csv + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    lc = [c for c in out.columns if c.strip().lower() == "label"][0]
    sample_cnt = out[lc].astype(str).str.strip().value_counts().to_dict()
    log(f"written {out_csv}: {len(out):,} rows x {out.shape[1]} columns in {time.time() - t0:.0f}s")

    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "script": os.path.basename(__file__),
        "source_folder": src, "n_files_in_source": len(files), "seed": a.seed,
        "rule": {"n_benign_target": a.n_benign, "total_target": a.total, "min_per_class": a.min_per_class,
                 "max_per_class": a.max_per_class, "max_files": a.max_files,
                 "text": "files in seeded random order until >= n_benign benign rows; all benign rows of those files; "
                         "attack budget = total - benign, proportional to class counts in those files, clipped to "
                         "[min_per_class, max_per_class] with water-filling; uniform without replacement inside a "
                         "class; rows shuffled"},
        "files_used": [{"file": os.path.relpath(f, src), "bytes": os.path.getsize(f), "rows": int(len(labels[i])),
                        "benign_rows": int(pd.Series(labels[i]).str.lower().isin(BENIGN_ALIASES).sum()),
                        "sha256": None if a.no_input_hash else sha256_file(f)} for i, f in enumerate(used)],
        "class_counts_in_files_used": cnt, "class_counts_in_sample": {k: int(v) for k, v in sample_cnt.items()},
        "n_rows": int(len(out)), "n_benign": int(sum(v for k, v in sample_cnt.items() if k.lower() in BENIGN_ALIASES)),
        "n_columns": int(out.shape[1]), "output": os.path.basename(out_csv), "output_sha256": sha256_file(out_csv),
    }
    mpath = os.path.join(out_dir, os.path.splitext(a.out_name)[0] + "_manifest.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    nb = manifest["n_benign"]
    with open(os.path.join(out_dir, os.path.splitext(a.out_name)[0] + "_README.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            f"CICIoT2023-v2 sample ({len(out):,} flows, {nb:,} benign, {len(sample_cnt) - 1} attack classes).\n"
            f"Built by {os.path.basename(__file__)} from {len(used)} of the {len(files)} official CIC-IoT-2023 CSV files, "
            f"chosen in a random order fixed by seed {a.seed} until at least {a.n_benign:,} benign flows were collected. "
            f"Every benign flow of those files is kept. The attack budget of {budget:,} flows is split over the attack "
            f"classes in proportion to their frequency, each class between {a.min_per_class:,} and {a.max_per_class:,} "
            f"flows (or all of a smaller class), and drawn uniformly inside each class. Files, counts and SHA-256 "
            f"digests are listed in {os.path.basename(mpath)}.\n")
    log(f"manifest {mpath}: {nb:,} benign, sha256 {manifest['output_sha256'][:16]}...")
    log("next: run the CICIoT2023-v2 commands of RUN_ME_V6_part2.txt / run_v6_part2.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
