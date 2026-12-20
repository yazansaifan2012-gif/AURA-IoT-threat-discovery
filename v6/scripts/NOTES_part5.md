# AURA v6, part 5: Mondrian confirmation (exp13). Design notes, smoke test, server time

## Why this part exists

exp11 (part 3) found that Mondrian (cluster-conditional) final calibration lifts AURA on TON-IoT. `V3_mondrian_stouffer_C05` reached Macro-F1 0.945 against 0.741 for pooled `V3_smooth_stouffer_C05`, with a realised FPR of 0.044. The other three datasets did not change. Before the paper can headline this result, two reviewer objections need answers:

1. The gain was seen only on the development partition (split seed 42). **exp13 repeats it on five partitions × two seeds, using exp9's train-only preprocessing.**
2. Mondrian calibration over AURA's latent clusters could wrap any detector. **exp13 applies the same Mondrian rule, with the same categories, to LUNAR and kNN (AE optional). It also applies a version whose categories come from K-means on the raw features, so the result does not depend on AURA's representation.**

## Files (all new; no release file and no file of parts 1-4 was edited)

| File | Role |
| --- | --- |
| `exp13_mondrian_confirm.py` | The experiment. It imports `exp8_common`, `exp9_common`, `exp11_core` and `exp11_model_variants`. |
| `build_tables_v6_part5.py` | Produces tables P5a/P5b/P5c (LaTeX booktabs), `summary_v6_part5.txt`, `numbers_v6_part5.json`, the Wilcoxon and Holm tests, and the bridge check against exp11. |
| `run_v6_part5.sh` | Linux runner (conda `ai_lab`, nohup + setsid, two lanes, resume). Commands: `smoke`, `plan`, `start`, `status`, `tables`, `stop`, `step`. |

Copy these into the project root next to `exp7_aura_v5.py` and `src/`, together with the unchanged `exp8_common.py`, `exp9_common.py`, `exp11_core.py` and `exp11_model_variants.py`.

## What one run computes (dataset × split seed × model seed)

**Partition.** `exp9_common.preprocess_partition(df_raw, split_seed, fit_scope="train")` builds the partition exactly as exp9 does. It is built once per (dataset, split), and every method uses the same matrices. V_sel/V_cal come from `core.sel_cal_split(y_val, seed)` and A/B from `exp8_common.ab_halves` (the same rows as exp7 and exp11).

**AURA** (unit `AURA`). AURA is fitted once with `exp11_model_variants.fit_and_score`, the exp11 fit (`exp7.fit_representation`, global seeding, signal self-check). The rows are then produced by the exp11 functions themselves:
- `PSpace(..., "smooth")` on the unclipped signals
- `search_rule_weights` for Fisher and Stouffer
- `emit_two_stage` with `final="pooled"` (= `V3_smooth[_stouffer]`) and with `final="mondrian"` (= `V3_mondrian[_stouffer]`)

So the definitions are identical to the server run, and the variant names are kept in the `variant` column. AURA is also evaluated with the own-K categories (`V3_mondrianOwnK*`). Rules: S, and C at α ∈ {0.05, 0.01}.

**Baselines** (units `LUNAR`, `KNN`, `AE`; `IFOREST`, `ECOD_JOINT` and `DIF` are possible).
- Detectors come from `exp8_common.make_baseline`, with the release wrappers and release defaults; KNN is the k = 10 mean distance.
- They are fitted on the benign training rows of the same partition. Raw scores are left unclipped and passed through `exp8_common.sanitize`.
- Orientation is decided on V_sel. ECOD and DIF would be scored on validation and test in one call, the joint scoring of exp8/exp9.
- Rules:
  - **S**: exact Macro-F1 threshold on the whole validation window.
  - **C_pooled**: smoothed split-conformal p-value against reference B or A∪B.
  - **C_mondrian_auraK**: `exp11_core.mondrian_p` with AURA's categories.
  - **C_mondrian_ownK**: the same with own-K categories.
  - Each conformal rule is run with ref B and with ref AB, at both α.

**Categories.**
- auraK is the cluster each validation and test flow falls in under AURA's fitted K-means (`signals_assign`, as exp11 uses it). The taxonomy is fixed from the counts in A (`exp11_core.mondrian_categories`): clusters with fewer than `--mondrian_min` flows (default 100, the server value) are merged into one category calibrated on its own reference flows (`--mondrian_fallback merged`).
- ownK is `src.clustering.fit_minibatch_kmeans` on the preprocessed raw benign training rows (`X_ae_train`), with AURA's K and the release settings (random_state = seed, n_init 10, batch 256). It uses the same taxonomy rule.

**Draws.** Every method uses AURA's final-step smoothing draws, `uniform_draws(seed, "final_test", "pT")`. The draws do not depend on the data, so each rule stays exactly valid. Sharing them removes draw noise from the paired comparisons (common random numbers).

**Diagnostics.**
- `cat_fpr_max` is the largest benign test FPR over AURA's categories that have at least 30 benign test flows. Every method is measured on the same partition of test flows, so this conditional diagnostic is comparable across methods.
- `cat_fpr_max_ownK` is the same over the own-K categories.
- `n_categories` and `frac_test_merged` describe the rule's own taxonomy.

**Seeding.** `seed_all` / `seed_everything` (python, numpy, torch) runs before the AURA fit and before every baseline fit, as in exp9 and exp11. CPU runs are bit-identical.

**Output.** `<out_root>/aura_v6/mondrian_confirm_per_run.csv` holds the IoT datasets and the bridge; `mondrian_confirm_per_run_cicids.csv` holds CICIDS2017, so the two lanes never write one CSV. Each has a `_done.jsonl` ledger and a `_config.json` guard.
- The key is (setting, fit_scope, split_seed, seed, unit).
- After the AURA unit, the category assignments are cached in `<out_root>/models_v6_part5/exp13_categories/*.npz`, so a baseline unit resumes without refitting AURA. If the cache is lost, the representation is refitted with the same seeding.
- Score vectors go to `models_v6_part5/exp13_scores/` (`--no_save_scores` turns this off). They allow later analyses without a rerun.
- The per-run selection record (K, weights, own clusters, A/B counts, cross-check) goes to `aura_v6/per_seed/exp13_*.json`.

## Pre-specified tests (`build_tables_v6_part5.py`, α = 0.05; baselines use ref A∪B)

The baseline reference is A∪B, twice AURA's final reference, which favours the baselines. `--ref B` gives the like-for-like version, and the runner also writes the `_refB` and `_a01` tables.

| Id | Comparison | Answers |
| --- | --- | --- |
| H1 | AURA-Stouffer Mondrian(auraK) > LUNAR Mondrian(auraK) | Objection 2: same categories, same rule |
| H2 | AURA-Stouffer Mondrian(auraK) > LUNAR pooled | The headline against the strongest baseline as published |
| S1 to S3 | vs LUNAR Mondrian(ownK), KNN Mondrian(auraK), KNN pooled | Representation-independent categories; second detector |
| S4 / S5 | AURA Mondrian > AURA pooled, on all splits / on splits other than 42 | Objection 1 |
| DiD | (AURA Mondrian − pooled) > (LUNAR Mondrian − pooled) | Does Mondrian help AURA more than it helps LUNAR? |

- Each test is a one-sided Wilcoxon signed-rank test, run over runs (n ≤ 10) and over partition means (n ≤ 5, smallest attainable p = 0.031). Holm's correction is applied over the datasets, separately for each comparison and level.
- Section 5 of the summary prints the per-partition Mondrian gain with split 42 beside the other four.
- Section 1 prints the realised FPR of every conformal rule (mean and largest single run) and the mean `cat_fpr_max`.
- **Reading the outcome:**
  - If S5 holds on TON-IoT and H1 holds, the paper may headline Mondrian AURA.
  - If S5 fails, the TON-IoT gain is specific to split 42 and stays a remark.
  - If H1 fails but DiD shows LUNAR gains as much, Mondrian is a generic add-on. It should then be presented as such, and AURA compared with LUNAR+Mondrian.

## Smoke test (cloud workspace, 2 cores, OMP_NUM_THREADS=1, about 6 min of compute in total)

**Setup.** `final/smoke_E/` is a copy of `release/pkg` plus the bundle files, with `data/TON-IoT/TON_IoT.csv` linked to `final/data/TON_IoT.csv`. `--quick` means a 20,000-row seeded raw subsample, split 42, seed 0 and 3 epochs. That gives 2,777 AE rows, 4,000 validation and 4,000 test rows, |A| = |B| = 231 and 926 benign test flows. `--mondrian_min 20` was used so that the small run has real categories (auraK 5, ownK 6).

1. **`--quick --fit_scope all`, all units (AURA, LUNAR, KNN, AE): 37 s, no error.** The signal self-check gave 0. The in-process cross-check against `exp11_model_variants.run_groups(["smooth","mondrian"])` on the same fit gave 130 numbers with max|diff| = 0. The internal prediction re-check passed (every AURA row's prediction reproduces its Macro-F1).
2. **Match with exp11 (stated check).** `exp11_model_variants.py` was run as a separate process on the same 20,000-row file with the settings of step 1. Its own `run_preprocessing` was used, with fit_scope all, seed 0, 3 epochs, `--mondrian_min 20`, variants smooth and mondrian, and α 0.05/0.01. Its `model_variants_per_seed.csv` was then compared with exp13's AURA rows: **10 rows and 110 numbers (Macro-F1, recall, precision, ROC-AUC, PR-AUC, FPR, alarm rate, four weights), max|diff| = 0**. For example, `V3_mondrian_stouffer_C05` gave 0.9154 / FPR 0.0378 in both, and `V3_smooth_stouffer_C05` gave 0.9567 in both. `build_tables_v6_part5.py --exp11_csv` reproduces this check ("identical"). On the server the bridge step does the same against the real exp11 file for TON-IoT seeds 0 and 1. GPU training may introduce small differences there.
3. **Three partitions × two seeds (42, 101, 202 × 0, 1), fit_scope train, 3 epochs on the 20,000-row file: 2 min 46 s, 24 units.** Realised benign FPR, mean over the 6 runs, for every one of the 24 (method, rule, ref) combinations:
   - α = 0.05: between 0.044 and 0.054.
   - α = 0.01: between 0.006 and 0.015.
   - The largest single run was 0.078 (KNN own-K, ref AB). The sampling spread per run is about 0.016 with |B| = 231 and 926 benign test flows, so this is consistent with validity.
   - A synthetic check of `mondrian_p` (3 categories with shifted benign scores, 3,000 replications) gave per-category FPR 0.048 / 0.050 / 0.050 for Mondrian, against 0.0001 / 0.005 / 0.146 for pooled.
4. **Resume.**
   - The run was killed right after the AURA unit and a torn CSV line was appended. The rerun removed the torn row, did not refit AURA (the category cache was used), and gave rows identical to the uninterrupted run (53 rows, max diff 0).
   - Deleting the cache and one baseline's ledger line made the rerun refit the representation for the categories. The rows were again identical (CPU).
5. **`run_v6_part5.sh`** was tested with a stand-in `conda`:
   - `smoke` took 71 s and both cross-checks were IDENTICAL.
   - `plan` works and skips finished units.
   - `start`, `status` and `stop` work, and `stop` leaves no process behind.
   - A first version ignored `LANE_B=""`; this was fixed.
6. `build_tables_v6_part5.py` ran at α 0.05 and 0.01 with refs AB and B and the bridge. The tables compile with pdflatex (booktabs, amsmath).

The Macro-F1 values of 3-epoch, 20,000-row runs test the code only, and none of them is evidence. One point is worth noting all the same. In the smoke, the Mondrian rule moved LUNAR and kNN more than it moved AURA. Objection 2 is therefore a real possibility, which is why H1 and DiD are in the plan.

## Server time (lab server, RTX 4000 Ada, 32 cores) and priority

The estimates come from the server's own result files:
- **AURA unit**: exp11 `fit_s` (TON-IoT 23 s, Edge-IIoT 12 s, CICIoT2023 4.4 s, CICIDS2017 441 s), plus scoring (exp8 `score_s`), plus two weight searches (about 7 / 5 / 3 / 40 s each, from exp11's group times), plus own-K K-means.
- **LUNAR and AE**: exp9 `seconds` (TON 10.4 / 21.5 s, Edge 5.0 / 9.8 s, CICIoT 1.3 / 1.1 s, CICIDS 287 / 595 s).
- **KNN**: exp8 (≤ 1.2 s on IoT). On CICIDS2017 it was never run; about 2.5 min is estimated.

`bash run_v6_part5.sh plan` prints these per open unit.

| Order | Step (lane) | Runs | Estimate |
| --- | --- | --- | --- |
| 1 | `bridge` (A): TON-IoT, fit_scope all, split 42, seeds 0-1, LUNAR + KNN, cross-check | 2 | 3 min |
| 2 | `ton` (A): 5 splits × 2 seeds, LUNAR + KNN + AE | 10 | 14 min |
| 3 | `edge` (A) | 10 | 8 min |
| 4 | `ciciot` (A) | 10 | 4 min |
| 5 | `tables` (A): the IoT answer is available here | | **about 30 min in total, 45 min on a loaded server** |
| 6 | `cicids` (B, in parallel from the start): LUNAR + KNN | 10 | about 3 h |
| 7 | `cicids_ae` (B): AE only, AURA and categories reused | 10 | about 1.7 h |
| 8 | `tables` (B) | | |

- The scale is consistent with exp11 (4.6 h for 4 datasets × 10 seeds + temporal) and with exp9 (about 4 h for CICIDS2017 5×2 with baselines).
- CICIDS2017 needs about 25-30 GB of RAM at peak (as exp9).
- Lane B can be left out (`LANE_B=""`) if the server is busy; AE on CICIDS2017 is optional.
- The order puts the IoT answer first. TON-IoT is the dataset of the claim, so it comes right after the bridge.

## Commands (server)

```
cd ~/Yazan/AURA/<project root>          # the folder with exp7_aura_v5.py and src/
cp <bundle>/exp13_mondrian_confirm.py <bundle>/build_tables_v6_part5.py <bundle>/run_v6_part5.sh .
export DATA_ROOT=~/Yazan/AURA/data OUT_ROOT=~/Yazan/AURA/runs THREADS=8
bash run_v6_part5.sh smoke      # ~2 min: both cross-checks must read IDENTICAL, both runs end with "all requested units finished"
bash run_v6_part5.sh plan
bash run_v6_part5.sh start      # lanes A (IoT) and B (CICIDS2017) in the background
bash run_v6_part5.sh status     # any time; 'start' again resumes after a crash or reboot
bash run_v6_part5.sh tables     # tables_v6_part5{,_a01,_refB}.tex and summary_v6_part5*.txt in $OUT_ROOT/aura_v6
```

When the run finishes, send back `$OUT_ROOT/aura_v6/mondrian_confirm_per_run*.csv`, the `_done.jsonl` files, `tables_v6_part5*.tex`, `summary_v6_part5*.txt`, `numbers_v6_part5*.json`, `per_seed/exp13_*.json`, `exp13_log.txt` and `$OUT_ROOT/logs/part5_*.log`.

## Limitations and open points

- **CICIoT2023 says nothing about Mondrian at `--mondrian_min 100`.** |A| = 93, so every cluster is merged into one category and Mondrian equals pooled (exp11 also had `n_categories` = 1 there). A smaller minimum would give categories of a few dozen flows and very coarse p-values. It is left at the server value so that the definitions stay those of exp11.
- **Asymmetry in the ref-A∪B Mondrian rule.** For the baselines' ref A∪B Mondrian rule, the taxonomy is fixed from the cluster counts in A while A is also a calibration set. The dependence is only through which small clusters are merged, never through scores, but strictly speaking the per-category guarantee is exact for ref B only. The like-for-like ref-B tables are written as well (`_refB`).
- **Wilcoxon independence.** Runs of one partition share the split, so the run-level Wilcoxon treats dependent pairs as independent. The partition-level test is the conservative one, and with n = 5 its p cannot go below 0.031.
- **Baseline hyper-parameters.** LUNAR runs at the release default (n_neighbours 5); `LUNAR@tuned` was not repeated here. In exp9, tuning on V_sel changed LUNAR's mean Macro-F1 by at most 0.001 on CICIDS2017, Edge-IIoT and CICIoT2023. The exception is TON-IoT under C(0.05), where it rose from 0.611 to 0.627.
- **The S rule** of AURA does not depend on the final calibration, so pooled and Mondrian share one S row.
- **Not measured on the server:**
  - KNN and own-K K-means time on CICIDS2017; the per-run JSON records `own_kmeans_s`.
  - The exact wall time of this script.
  - Read `seconds` in the CSV after the first CICIDS2017 run.
- **GPU non-determinism** can make the bridge differ from exp11 in the third decimal. If a category cache is lost, it can also make a refit give slightly different clusters; the log warns when this happens.
