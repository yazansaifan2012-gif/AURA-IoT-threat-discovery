# AURA v6, part 1: every detector under the same conformal rule (exp8)

Scope: audit items C4 (LUNAR, AE and IForest under the conformal rule), M1 (LUNAR in the day-ordered test) and the clipping warning in "The result the paper should report". The work covers "Runs needed before submission" items 1 and 2. No file of the release is modified: the bundle imports `exp7_aura_v5`, `aura_v5_core`, `exp1_extended_baselines`, `exp3_temporal_cicids2017` and `src/` as they are.

## Files (copy to the project root)

| File | Role |
|---|---|
| `exp8_common.py` | Shared code: thread cap, conformal p-values, the S/C rules, clipped and unclipped AURA signals from one scoring pass, baseline factory, resumable CSV writer |
| `exp8_conformal_baselines.py` | Experiment 1 on the standard random split (4 datasets × 10 seeds) |
| `exp8_temporal_baselines.py` | Experiment 2: baselines in the day-ordered CICIDS2017 protocol (5 seeds) |
| `build_tables_v6_conformal.py` | T1 (α = 0.05), T2 (α = 0.01), extra α, rule-cost table, T3 (temporal), text summary, `numbers_v6_conformal.json` |
| `RUN_ME_V6_part1.txt` | Windows commands with time estimates |
| `run_v6_part1.sh` | Linux runner: `check`, `dryrun`, `start` (two nohup lanes), `status`, `tables`, `stop`; resume-safe |

Every script takes `--data_root` and `--out_root`, and uses pathlib with no hard-coded Windows paths. Dataset sub-folders are found by name, case-insensitively, from `exp8_common.DATA_DIR_CANDIDATES`. Spellings such as TON-IoT/TON_IoT, CICIOT2023/ciciot2023 and CICI20/CICIDS2017 are all accepted.

## Where clipping enters the conformal p-values

1. `aura_v5_core.raw_signals()` (lines 134–144) returns four evidences.
   * `r` (reconstruction MSE) and `c` (cluster distance) are raw, never clipped.
   * `d` is `compute_threat_discovery()["threat_discovery_score"]`.
   * `x` is `["raw_discovery_score"]`.
2. In `src/threat_discovery.py`, every candidate ends in `_percentile_minmax` (line 65–68): `np.clip((raw - lo)/(hi - lo), 0, 1)`.
   * `lo` and `hi` are the 1st and 99th percentiles of the detector's score on an internal benign hold-out of the training window.
   * Uses: kNN (l.178), LOF (l.209), LUNAR (l.292), IForest (l.306), and GMM on each sub-term (l.137, 140).
   * The GMM sum is clipped again (l.146), and both hybrids are clipped averages (l.217, l.225).
   * Result: `d` and `x` arrive at the conformal step already saturated at 1.0 above the training-benign 99th percentile, and at 0.0 below the 1st.
3. `aura_v5_core.ConformalSpace` (l.161 ff.) builds `refA` from these clipped values (l.168). It computes `p_k = (1 + #{a ∈ A: s_k(a) ≥ s_k(x)})/(|A|+1)` (l.177). `fit_T` builds the reference B of the fused statistic the same way (l.192).
   * `normalize_scores()` in `src/reconstruction_error.py` also clips, but at the 1st/99th percentile of V_sel. It is **not** on the conformal path: it only feeds the orientation test, the V0/V1 variants and the choice of the best single evidence.
4. **Consequence at the top end.** Let m_B be the number of B flows at the clip value 1.0.
   * Every test flow at 1.0 gets the same evidence p-value. For a one-hot (single-evidence) rule it therefore gets the same T, tied with those m_B reference flows.
   * The smallest attainable final p-value becomes (1 + m_B)/(|B| + 1). If that exceeds α, the rule raises **no alarm at all**.
   * On CICIoT2023 |B| = 93, so m_B ≥ 4 already blocks α = 0.05. This explains the five zero-alarm seeds of `V2_best_single_C05`.
   * The same thing is visible here on the full-size TON-IoT seed at α = 0.01: m_B = 33 of 2,500, so p_min = 34/2501 = 0.0136 > 0.01. The clipped best single evidence raised 0 alarms; unclipped it gives recall 0.069.
5. **Consequence at the bottom end** (not in the audit, and larger than expected). Clipping at 0 merges the low scores. On full-size TON-IoT 848/2500 (d) and 1221/2500 (x) of the B flows sit at 0.0.
   * This does not affect alarms, but it changes the evidence p-values of many V_sel rows, so the **weight search changes**.
   * Seed 0: the clipped weights are w = (0, .2, .4, .4); the unclipped weights are (0, .2, 0, .8).
   * Hence "unclipped AURA" is a different fused model, not just tie-breaking. At α = 0.01 it scored 0.409 against 0.710 clipped on that seed. Report it as a sensitivity result, with the weights (they are in `per_seed/*_selection.json`).
6. **Definition used for "unclipped".** Same fitted models, same selected detectors and K, and `d` and `x` equal to `(raw - lo)/(hi - lo)` without `np.clip`. GMM and the hybrids use unclipped sums of unclipped terms. Orientation, weights, the S threshold and both references are then re-derived from the unclipped evidences by the same core functions. The columns `n_ties_at_max` (B or A∪B), `n_ties_at_max_A`, `p_min_attainable`, `p_min_test` and `alpha_attainable` make the tie effect visible per row.

## Design decisions

* **Same split as `exp7 standard`.**
  * `run_preprocessing` is called with the same arguments.
  * `core.sel_cal_split(y_val, seed)` gives the same V_sel/V_cal.
  * The A and B halves are rebuilt exactly as in `evaluate_variants` (`default_rng(10000+seed)` permutation of `cal_idx`).
  * The representation comes from `exp7.fit_representation`.
* **Release numbers are produced by the release code.**
  * `core.evaluate_variants` runs on the clipped signals and writes `aura_released_variants_per_seed.csv`, in the columns of `standard_per_seed.csv`.
  * It runs again on the unclipped signals and writes `aura_unclipped_variants_per_seed.csv`.
  * The uniform rows (`conformal_baselines_per_seed.csv`) restate the V2 block with the core's own functions, so that extra α and the tie statistics are available. They are **cross-checked against `evaluate_variants` every seed**; the difference was 0.0 in every smoke run.
  * The signals are computed once for both versions and **self-checked against `core.raw_signals`** (difference 0.0).
* **Baselines** are built by `exp1_extended_baselines` wrapper classes (LUNAR, AE, IForest, DeepSVDD) and `src/official_baselines` (ECOD, DIF, DAGMM). The settings are therefore the paper's. Scores are raw and unclipped.
  * KNN = the release's raw-view kNN candidate (k = 10, ≤ 50,000 reference rows) without its clip.
  * Every baseline is cross-checked against `core.baseline_rules` (S and C/A∪B); the difference was 0.0.
* **Rules.**
  * S is the exact Macro-F1 threshold on the whole validation window (the release rule).
  * C/B uses AURA's final reference set.
  * C/A∪B uses all of V_cal, i.e. the same label budget AURA uses. This is what `core.baseline_rules` used for ECOD in the paper.
  * Single evidences are reported two ways. EV2_k is two-stage, as AURA (A then B; `AURA_best_single` = `V2_best_single`). EV1_k is one stage, the evidence as a plain detector.
* **Seeding.** PyOD's LUNAR draws its validation split and negative samples from NumPy's *global* generator, which the release never seeds. `exp8` seeds it per seed and group, so runs are repeatable and resume-order independent. As a result, LUNAR inside AURA is not bit-identical to the released run (it never was reproducible). `--no_global_seed` turns this off.
* **ECOD and ECOD_JOINT (new finding).**
  * `pyod ECOD.decision_function(X)` re-estimates its ECDFs on `X_train ∪ X` at every call. The release scores validation and test in two calls, so ECOD's calibration and test scores come from different functions and the conformal guarantee does not formally hold for ECOD as run.
  * `ECOD` reproduces the paper exactly. `ECOD_JOINT` scores validation and test in one call: one label-free score function, exchangeability restored.
  * In the first 30k smoke, ECOD at α = 0.05/ref B gave FPR 0.090 (z = 3.4). Treat ECOD's conformal FPR with care and prefer ECOD_JOINT in the paper's conformal table.
* **Crash safety.**
  * Rows are appended with fsync per (dataset, seed, method) group. A group is logged in `*_done.tsv` only after its rows are on disk.
  * On restart, rows of unlogged groups are removed and redone.
  * Pre-flight checks (paths, imports, a settings clash with an existing results folder) stop a bad run in seconds.
  * A failing group is logged in `exp8_failures.log` and the run continues; it exits 1 so that the runner retries once.

## Experiment 2 (temporal)

`exp7_aura_v5.py temporal --baselines LUNAR` does **not** work: `exp7.make_baseline` knows only DIF/ECOD/DAGMM, and `run_setting` catches the error and prints "baseline LUNAR failed". It would also refit AURA.

`exp8_temporal_baselines.py` uses `exp3.load_days/encode_split/stack`, `core.sel_cal_split` and **`core.baseline_rules`**. That is the function that produced the DAGMM/ECOD rows of `temporal_per_seed.csv`. So LUNAR, IForest and AE get exactly the same three rules: Wednesday threshold, C05/C01 on the V_cal benign Wednesday flows, and label-free re-calibration on Thursday tested on Friday. Uniform rows with ref B/A∪B are also written (`temporal_baselines_ext_per_seed.csv`).

**Smoke test caveat:** no CICIDS2017 per-day files exist here. I cut 40,000 TON-IoT rows into five pseudo-day CSVs with the CICIDS file-name layout and different attack families per day (helper `smoke_A/tools/make_pseudo_days.py`, not part of the bundle). I ran `exp7 temporal --baselines ECOD` and `exp8_temporal_baselines.py` on them, and the ECOD rows (S, C05, C01, both re-calibrated rows) **matched exactly (0.0)**. On the real files, `--verify_against results_v2\aura_v5\temporal_per_seed.csv` repeats this check. The ECOD line in the table builder will then be ~0; in the smoke it is not, because the data differ.

## Smoke tests (this container: 2 CPUs, no GPU, Python 3.13, torch 2.16 CPU, pyod 3.6.10, sklearn 1.9, pandas 3.0)

1. **Quick run as requested** (`--quick`: 20,000-row stratified subsample of TON-IoT, 1 seed, 3 epochs, OMP_NUM_THREADS = 1)
   * Methods: AURA, LUNAR, AE, IFOREST, ECOD, ECOD_JOINT, KNN; α = 0.10, 0.05, 0.02, 0.01.
   * 57 s, exit 0. Self-check and all cross-checks were 0.0, and the resume, crash-recovery and pre-flight paths were tested.
   * DIF, DAGMM and DeepSVDD were run separately (13 s, 0.0 cross-check).
   * All four table types compile with pdflatex.

   α = 0.05, reference B, quick run (|B| = 237; the numbers mean nothing beyond "it runs"):

| Detector [ref] | Macro-F1 | Recall | FPR | ties at max |
|---|---|---|---|---|
| AURA [B] | 0.472 | 0.322 | 0.044 | 1 |
| AURA unclipped [B] | 0.472 | 0.322 | 0.044 | 1 |
| Best single, two-stage [B] | 0.379 | 0.203 | 0.041 | 2 |
| LUNAR [B] / [A∪B] | 0.435 / 0.432 | 0.274 / 0.269 | 0.044 / 0.040 | 1 |
| AE [B] / [A∪B] | 0.222 / 0.245 | 0.035 / 0.058 | 0.044 / 0.052 | 1 |
| IForest [B] / [A∪B] | 0.259 / 0.280 | 0.070 / 0.092 | 0.033 / 0.037 | 1 |
| ECOD [B] / [A∪B] | 0.655 / 0.652 | 0.579 / 0.579 | 0.033 / 0.044 | 9 / 17 |
| ECOD_JOINT [B] | 0.669 | 0.601 | 0.039 | 9 |
| kNN [B] / [A∪B] | 0.456 / 0.501 | 0.297 / 0.359 | 0.033 / 0.035 | 1 |

2. **One full-size TON-IoT seed** (seed 0; run before the change of plan, 12.7 min on CPU)
   * Release-pipeline rows against `standard_per_seed.csv`: the same latent/raw detectors and K (knn/knn_raw, K = 2), slightly different weights.
   * |ΔMacro-F1|: V2_conf_S 0.0014, **V2_conf_C05 0.0008**, V2_best_single_C05 0.0099.
   * **ECOD S/C05/C01 0.0000** (exact).
   * V2_conf_C01 differs by 0.194 (0.710 here, 0.516 released). The α = 0.01 operating point is very sensitive to a 0.1 weight change; treat C01 single-seed values with caution.

   α = 0.05, reference B, full-size seed 0 (|B| = 2500; one seed, no test possible):

| Detector | Macro-F1 (S → C05) | Recall C05 | FPR C05 |
|---|---|---|---|
| AURA (released) | 0.961 → **0.756** | 0.726 | 0.039 |
| AURA unclipped | 0.962 → 0.758 | 0.729 | 0.038 |
| Best single evidence (two-stage) | → 0.658 | 0.585 | 0.040 |
| LUNAR | 0.957 → 0.601 | 0.501 | 0.038 |
| AE | 0.782 → 0.371 | 0.197 | 0.051 |
| IForest | 0.749 → 0.370 | 0.194 | 0.049 |
| ECOD | 0.660 → 0.660 | 0.586 | 0.032 |
| kNN distance | 0.961 → 0.667 | 0.599 | 0.038 |

   If this holds over 10 seeds and the other datasets, AURA-C beats every single detector under the same bound on TON-IoT, LUNAR included (0.756 against 0.601). That is the answer to reviewer 2's question. Realised FPR was 0.038–0.051 at α = 0.05 for every method.

## Known limitations and what the author must check

1. Run the dry run first, and check the three "0 / OK" lines listed in RUN_ME.
2. In the full runs, `verify_report.csv` must show ECOD ≈ 0. For AURA, expect differences in the 3rd decimal (GPU autoencoder, unseeded LUNAR in the release), and larger ones where a seed selects another detector (`same_selection` column).
3. **CICIoT2023**, |B| = 93:
   * α = 0.01 is unattainable for every two-stage/ref-B rule (1/94 > 0.01). T2 marks it ^u.
   * At α = 0.05 any rule with ≥ 4 B flows tied at the maximum raises no alarm (marked ^∘). The `n_ties_at_max` column shows which rows suffer from this.
   * Compare `AURA_best_single` with `AURA_best_single_unclipped` there: that comparison is the test of the audit's hypothesis.
4. Unclipped AURA changes the weights (bottom-end clipping, see above), so it is a different model. In the paper, describe it as "evidences without saturation", not as "the same model with ties broken".
5. Validity check in the table builder: the seeds share one test partition, so its z overstates evidence. ECOD (two-call scoring) is expected to fail it.
6. Wilcoxon over 10 seeds has a minimum one-sided p of 0.001; over 5 temporal seeds the minimum is 0.031.
7. CICIDS2017 is the long part: about 55 min/seed for the AURA group plus LUNAR/IForest/ECOD, and 38 min/seed for the AE baseline (separate lane, separate `--tag _ae` and models folder). Running both CICIDS2017 jobs at once needs roughly 25–30 GB of RAM.
8. Tested on Python 3.13, torch 2.16 and pyod 3.6.10, not on the server's Python 3.11, torch 2.5 and pyod version. `bash run_v6_part1.sh check` lists versions and the dataset folders it resolved.
9. `per_seed/*.npz` (test scores, conformal counts, labels per method) can reach a few hundred MB over all runs.
