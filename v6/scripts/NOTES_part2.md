# AURA v6 bundle, part 2: notes

Audit items covered: M5 (sensitivity on the four-evidence model), M6 (CICIoT2023 sample), M7
(statistics fitted on all rows), M8 (one fixed split), M11 (DoS rows left in validation when DDoS
is held out). It also covers the reviewer point that "baselines use defaults while AURA chooses
on validation". The run sheets are `RUN_ME_V6_part2.txt` for Windows and `run_v6_part2.sh` for
Linux, which uses nohup lanes C and D.

| File | Purpose |
|---|---|
| `exp9_common.py` | Shared code: preprocessing with an explicit split seed, resumable result log, preflight, path handling |
| `exp9_partitions.py` | Run 3. AURA and the baselines on P partitions × M seeds with train-only statistics. Optional `--tune_baselines` |
| `make_ciciot2023_sample.py` | Run 4. Documented, seeded CICIoT2023 sample from the official CSV release, with a manifest |
| `exp10_holdout_dos.py` | M11. Counts the DoS rows under the old protocol, then runs a resumable holdout with DDoS and DoS removed together |
| `exp10_sensitivity_v5.py` | Run 5. One-factor sweep of the current four-evidence model |
| `build_tables_v6_robust.py` | R1, R2, R3 LaTeX tables, `summary_v6_robust.txt` and `numbers_v6_robust.json` |

No release file is modified; the scripts only import from it. The other engineer's part-1 files
(`exp8_*`, `exp11_*`, `build_tables_v6_conformal.py`) were not touched. The two parts share the
same conventions: `--data_root` (default `data`), `--out_root` (default `results_v2`) and
`--datasets NAMES`, so one set of flags works for both.

## How the partition seed and fit_scope flow through the code

The release `run_preprocessing()` cannot take a split seed, because `random_state=42` is
hard-coded in two places:

1. The `train_test_split` that picks the statistics rows when `fit_scope="train"`.
2. The default `seed=42` of `stratified_train_val_test_split()`, which `run_preprocessing` never
   overrides.

`exp9_common.preprocess_partition(df_raw, split_seed, fit_scope)` repeats `run_preprocessing`
line by line using the same release functions (`resolve_label_column`, `derive_binary_labels`,
`clean_dataframe(fit_rows=…)`, `encode_and_scale(fit_rows=…)`,
`stratified_train_val_test_split(seed=…)`). The only difference is that `split_seed` is passed
into both places above. Because the 60 % training rows chosen for the statistics are exactly the
training rows of the split, train-only statistics never see validation or test rows.

The function also checks the result and refuses to continue if any of these fail:

- Train, validation and test are disjoint and cover every row.
- The AE training set is exactly the benign training rows.
- Both classes are present in validation and in test.
- The labels did not change during encoding.
- The matrix has no NaN or infinite values.

It records `partition_hash`, a SHA-1 of the test-row indices, on every result row. In `--quick`
mode, `selfcheck_preprocessing()` checks that for split seed 42 the arrays are bit-identical to
the release `run_preprocessing` under both `fit_scope="all"` and `fit_scope="train"`. It also
checks that seeds 42 and 101 give different partitions. All three checks passed.

Each (dataset, partition) is preprocessed once. The same `splits` dict feeds AURA (through
`exp7_aura_v5.run_setting`, so exp7's code path is used unchanged) and every baseline. Baselines
get `X_ae_train` (fit), `X_val` and `X_test` (score), and GBDT gets the labelled `X_val`. The
V_sel/V_cal rows come from `aura_v5_core.sel_cal_split(y_val, seed)`, so every method uses the
same calibration rows.

## Design decisions

### Rules per baseline

Each baseline is scored under three rules:

- **S:** exact best-Macro-F1 threshold on the whole validation window, which is the AURA-S rule.
  Computed with `aura_v5_core.baseline_rules`.
- **C at α = 0.05 and 0.01:** split-conformal p-value against V_cal. Same function.
- **Sclip:** the protocol of the paper's main table (`compute_method_row`: 1/99 percentile
  min-max clipped to [0, 1], then the threshold search). This lets the new numbers be set beside
  the printed ones. In the smoke test S and Sclip agreed to 0.0000.

GBDT gets rule S only. Its "calibration" rows are its own training rows, so a conformal rule would
be meaningless.

### Baseline tuning (`--tune_baselines`)

- LUNAR `n_neighbours` is chosen from {5, 10, 20, 50}.
- IForest `n_estimators` is chosen from {100, 200, 300}; 200 is the release default and is always
  included.
- The choice is made by best Macro-F1 on V_sel, the labelled rows AURA itself selects on. V_cal is
  never touched, so the conformal rule stays valid for the tuned detector.
- Ties go to the release default.
- Tuned rows are separate units (`LUNAR@tuned`) with `tuned=1` and `hparam=…`. The default fit is
  cached and reused as one of the candidates.
- Every candidate's score is logged in `partitions_tuning.jsonl`.

### Slow baselines

With `--baselines auto`, DIF and DAGMM are dropped on datasets with more than 1,000,000 rows (that
is, CICIDS2017). An explicit `--baselines` list is always used as given.

### Determinism

The release `exp7` is **not** repeatable run to run when a LUNAR candidate is involved. PyOD's
LUNAR draws its negative samples from numpy's global generator, and exp7 never seeds that
generator. On the same data and seed, two exp7 runs differed by up to 0.45 in Macro-F1 for some
variants, with 3-epoch smoke models.

The bundle calls `seed_everything(seed)` (python, numpy and torch) before every AURA and baseline
unit. With that, two runs give identical rows, and the sensitivity default row equals the exp9
AURA row for the same partition and seed (0.9628 / 0.8768 in the smoke test). The consequence is
that v6 numbers at split 42 match the paper only within seed noise, not bit for bit. That is worth
one sentence in the paper's reproducibility note.

### Sensitivity factors (exp10)

- **`latent_dim` and `k_clusters`** are attributes of exp7's args namespace. A fixed K bypasses
  `select_k` because exp7 only refines K when `k_clusters is None`. exp7 also uses K as the number
  of GMM components in the latent detector pool; `--fix_gmm_components` decouples the two.
- **`cal_frac`** is the share of benign validation rows that goes to V_cal. It changes V_sel, so it
  forces a refit. It reuses the release generator `30000+seed`, and for 0.5 the code asserts the
  split is identical to `sel_cal_split`.
- **`cal_size`** caps |V_cal| at 200 / 1000 / 4000, so |A| = |B| = 100 / 500 / 2000. It uses the
  same fitted model with no refit, read back from `sens_signals/*.npz` when resuming. It only
  shrinks V_cal, so the AURA-S threshold window loses those benign rows too (minor).
- **`grid_step`** wraps `aura_v5_core.simplex_grid` at run time; the original is restored
  afterwards.

### Joint holdout (`exp10_holdout_dos.py`)

- It uses `exp2_family_holdout.build_holdout_splits` unchanged, which is the paper protocol:
  statistics fitted on the pool, split 42. Results are therefore comparable with Table 11.
- The count reconstructs the old DDoS-only pool with the same function and indexes its `ts_val` /
  `ts_test`.
- Prefixes `DDoS,DoS` are both needed, because `dos` does not match `ddos-…`.

### CICIoT2023 sample rule

1. Put the CSV files in a seeded order (seed 2023).
2. Take files until at least 40,000 benign rows are collected, and keep every benign row of those
   files.
3. Fill the attack budget (200,000 − benign) in proportion to each class's count, clipped to
   [500, 15,000] per class, with water-filling so the budget is met exactly.
4. Draw uniformly within each class, then shuffle the rows.

The script makes two passes: the first reads only the label column, the second copies the chosen
rows. It checks the schema and verifies the labels between passes. The manifest lists the files
used with their sha256 and per-class counts, plus the output's sha256. Only one CSV is written to
the output folder, because the release loader concatenates every CSV in a folder.

### Result files and resume

- Fixed column list.
- Each unit's rows go out in one write, followed by flush and fsync, and only then is a ledger
  line appended.
- On restart, rows without a ledger line are removed. The original file is kept as `.bak`.
- A `*_config.json` aborts the run if the settings change between resumed runs; override with
  `--allow_config_change`.
- A failing unit is logged and the run continues. A baseline is disabled for that dataset after an
  ImportError or two failures in a row.
- A preflight check verifies the release API before any long run starts.

## Smoke test (this container: 2 CPU, no GPU, OMP_NUM_THREADS=1)

Setup: a scratch copy of the release plus the bundle in `smoke_B/`, the paper's TON-IoT file, and
`--quick` mode (20,000-row seeded subsample, one partition, one seed, 3 epochs, reduced grids).
Results:

- **`exp9_partitions --quick --tune_baselines`:** 12 units in 53 s. All three self-checks passed.
  At rule S: AURA 0.963, LUNAR 0.946, DAGMM 0.856, IForest 0.776 (0.808 tuned, 100 trees chosen),
  GBDT 0.992. At C(0.05), AURA reached 0.877 with a realised FPR of 0.054.
- **exp9 vs release on identical data:** the exp9 baselines equal `exp1_extended_baselines` (IForest
  0.7518 vs 0.7518, GBDT 0.9891 vs 0.9891). The AURA rows use `run_setting` itself.
- **Resume:**
  - A rerun after completion loads nothing.
  - For a simulated crash I tore the last CSV row, added a torn ledger line and dropped three
    ledger lines. The run removed the 12 orphan rows, recomputed only the 3 units, and the final
    file was identical to the uninterrupted one (maximum difference 0.0).
- **`exp10_sensitivity_v5 --quick`:** 6 configurations in 1 min 42 s. The default row equals the exp9
  row. A resume of `cal_size` and `grid_step` loaded the cached evidences and reproduced their
  rows.
- **`exp10_holdout_dos --quick`** on TON-IoT, which also has `ddos` and `dos` families: under the old
  protocol, 356 `dos` rows were in validation (13.2 % of validation attacks). The joint holdout and
  the DDoS-only holdout both ran.
- **`make_ciciot2023_sample`** on 12 synthetic part files with the 34 real class names:
  - Instructions are printed with exit code 2 when the folder is missing.
  - Rerunning gives an identical sha256.
  - The budget is met exactly.
  - All 12,000 rows were found in the sources.
  - The release loader reads the output and maps BenignTraffic to 0.
- **`build_tables_v6_robust`:** all three tables compile with pdflatex. R2's paper-sample column
  reproduces the release values (AURA-S 0.898, |B| = 93, AURA-C(0.01) 0.023).
- **`run_v6_part2.sh`:**
  - `check`, `start`, `status`, `stop` and restart were all tested; `stop` kills the whole
    process group.
  - `dryrun` was tested.
  - All files compile under Python 3.11 (no backslashes inside f-string expressions).

Every number in this section comes from 3-epoch models on 20,000 rows. They test the code, not
the method.

## Estimated run time (A5500, from the paper's own per-seed timings)

Window 1:

| Runs | Time |
|---|---|
| M11 on the paper file | 10 min |
| Sample build | 10 min |
| CICIoT2023-v2 reruns | 3 h |
| Partitions on the 4 IoT sets | 6 h |
| IoT sensitivity | 2 h |
| **Total** | **about 11–12 h** |

Window 2 (CICIDS2017):

| Runs | Time |
|---|---|
| D1: partitions with LUNAR, IForest, ECOD, GBDT and tuning | 9.6 h |
| D2: sensitivity, latent dim and K | 10.5 h |
| D3: remaining sensitivity factors | 6 h |
| D4: partitions with AE, HS-Trees, Deep SVDD | 12 h |
| **Total** | **about 34–38 h** |

That is about 46 h of compute, or 1.5 days of wall time with two windows. `exp9_partitions.py
--plan` prints the per-unit breakdown.

## Known limitations

- **Wilcoxon independence:** the R1 test treats the P×M runs as independent, but the M seeds of one
  partition share a split. The builder therefore also prints per-partition AURA-S means. With P = 5
  partitions, a partition-level test can reach at best one-sided p = 0.031.
- **Holdouts are transductive:** the holdout protocol keeps the paper's preprocessing (statistics on
  the whole pool, split 42), for comparability with Table 11.
- **No timings measured here:** time estimates scale the A5500 measurements. LUNAR with k = 50 on
  CICIDS2017 and HS-Trees on the Linux server were never measured. CICIoT2023-v2 times are
  extrapolated from TON-IoT.
- **Synthetic sample test:** `make_ciciot2023_sample.py` was tested on synthetic part files only. If
  the official files ever disagree on their column set, it stops (by design).
- **Optional packages:** HS-Trees needs `river`. DIF uses deepod, or PyOD's DIF as a fallback; both
  are reported by preflight.
- **Narrow tuning:** the validation search covers only LUNAR and IForest, the two named by the
  reviewer point. The other baselines stay at their release defaults.
