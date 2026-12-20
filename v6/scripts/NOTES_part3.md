# AURA v6, part 3: model variants (exp11). Design notes, smoke test, limitations

Files of this part (all new; no release file and no file of parts 1 and 2 was edited):

| File | Role |
| --- | --- |
| `exp11_core.py` | NumPy core: smoothed p-values, fusion rules, generalised weight search, Mondrian, ACI, surrogate anomalies, per-cluster FPR |
| `exp11_model_variants.py` | CLI and orchestration; one exp7 fit per (dataset, seed), all variants on it |
| `build_tables_v6_model.py` | LaTeX tables M1 to M4 and the test CSVs |
| `run_v6_part3.sh`, `RUN_ME_V6_part3.txt` | Linux (conda `ai_lab`, nohup, resume) and Windows instructions, times, priority |
| `../fragments/method/method_additions.tex` | Section 4 text: smoothed p-values and the new Proposition 1, AURA-U, Mondrian, ACI, Section 5 setup paragraph |
| `../fragments/method/results_plan.md` | where each table goes and the claim allowed for each outcome |
| `../fragments/method/refs_method.bib` | one new reference (Steinwart et al. 2005), to be checked |

Dependency: `exp11_model_variants.py` imports `exp8_common.py` (part 1) for the thread limit, the unclipped detector scores (`_latent_pair`, `_raw_pair`, `sanitize`), `ScoreEval`, `ResumableCSV`, the dataset-folder resolver and `selfcheck_signals`. Copy it too.

## Design decisions

1. **One fit, many variants.** `exp7_aura_v5.fit_representation` is called exactly as exp7 calls it (V_sel from `core.sel_cal_split`, A and B from the same `default_rng(10000+seed)` halving). Every variant re-uses the fitted autoencoder, K-means, candidate detectors and selected detectors; AURA-U re-uses the fitted candidates and re-selects among them. Two built-in checks: the signals equal `core.raw_signals` (max diff 0 in the smoke), and `V3_det_clipped` reproduces `core.evaluate_variants`' `V2_conf_S/C05/C01` including the weights (max diff 0; `--crosscheck` in the standard protocol, automatic in the temporal one).
2. **Global seeding.** PyOD's LUNAR draws from NumPy's global generator, which exp7 never seeds, so two identical exp7 runs can differ (the part-2 engineer saw up to 0.45 Macro-F1 in a quick run). `seed_all()` calls `random.seed`, `np.random.seed` and `torch.manual_seed` / `torch.cuda.manual_seed_all` with the run seed before every fit and again at the start of every variant group, as `exp9_common.py` does. Two identical smoke runs gave bit-identical rows (68 rows, max diff 0.0 on Macro-F1, recall, FPR, ROC-AUC and weights). Consequence: exp11's fits are reproducible but are not the same draws as the released exp7 runs, so AURA rows can differ from `standard_per_seed.csv` in the third decimal, and a seed can select another detector. Compare variants within the exp11 file, not against the release file. `--no_global_seed` restores exp7's behaviour.
3. **Smoothed p-values on unclipped scores.** Unclipped = the release's affine percentile map without `np.clip` (part 1's definition, same functions). Smoothing at both stages, with draws `U ~ Uniform(0,1]` from `SeedSequence([51103, seed, crc32(window), crc32(slot)])`: they depend on the row position in its window, never on the data, so test and B draws are i.i.d. and independent of the scores (the condition the proof needs). Component smoothing is not needed for validity; it breaks the "every flow above max(A) shares p_k = 1/(|A|+1)" tie, which is what silenced the single evidence on CICIoT2023.
4. **Weights are searched again in each p-value space** with the release's grid (step 0.1, 286 points), objective J and subsample, generalised to any rule (`search_rule_weights`); for Fisher on release p-values it returns the release weights exactly.
5. **Fusion rules** (all re-conformalised on B with the smoothed final step): min-p of four (CoFIDS generalised), min-p of d and x (CoFIDS's two-branch form), weighted Bonferroni `min p_k/w_k` with J-learned weights (MCDE form), Cauchy/ACAT, Stouffer and Fisher, each with equal and learned weights. `V3_smooth` and `V3_fuse_fisher_learned` are the same model (identical rows; a built-in consistency check). As the coordinator asked, learned Stouffer is carried through smooth, wo_r, U, Mondrian, recal and ACI (`*_stouffer`), so the paper can switch its default without a rerun, and `V3_wo_r[_stouffer]` (no reconstruction evidence) tests the simplification.
6. **AURA-U generator.** Benign V_sel rows only (at most 20,000), halved: H1 = benign class, H2 = raw material (no synthetic row is a perturbed copy of a row of the same set). Half of H2: independent column permutation (keeps marginals, breaks dependence). Other half: 1 to ceil(0.25 d) features pushed beyond the benign 1st/99th percentile by `s_j * Exp(1)`, `s_j = max(h_j - l_j, sd_j, 0.1)`. The release's own selection functions (`select_k`, `_select_best_discovery_method`, `_select_best_raw_method`, `orientation_from_val`) and the weight search run on this set. GMM is refitted only if the surrogate K changes the component count, and K-means only if K changes. The S rule of AURA-U still uses the labelled validation threshold (isolates the selection); its C rule uses no attack label. Surrogate rows come from V_sel, so Proposition 1 holds unchanged.
7. **Mondrian taxonomy from A, not B.** A cluster with >= 100 flows in A is its own category; the rest are merged into one category calibrated on its own B flows (`--mondrian_fallback merged`, default). This keeps exact per-category validity (Proposition 2). The task's "fallback to pooled B" is available as `--mondrian_fallback pooled`, but it gives no conditional guarantee for the flows that use it, so it is not the default. The clusters are the label-assisted K-means of the fit (part of the fitted model).
8. **ACI with a random audit.** The analyst audits each flow with probability phi, independently of the data; only audited BENIGN flows update `alpha_t` (attacks carry no false-alarm information). The deterministic Gibbs-Candes bound then holds on the audited benign flows and transfers to all benign flows by a martingale argument (Proposition 3 and the remark after it). Labels used = phi x stream length, reported as `n_audited`. gamma = 0.005, alpha_1 = alpha.
9. **Chronological stream.** `load_days` concatenates files alphabetically (Afternoon before Morning, DDos before PortScan). `load_days_with_order` reproduces its concatenation exactly (so the encoded arrays, the V_sel split and the release re-calibration are those of exp7) and adds a key (day, Morning < Afternoon, PortScan < DDos, original row index); ACI runs on that order.
10. **Per-cluster FPR diagnostic** (`cat_fpr_min/max/maxdev`) on every C row, so the paper can show what Mondrian changes conditionally, not only marginally.
11. **Output layout**: the metric columns of `standard_per_seed.csv` plus `variant, rule, alpha, n_ref_B, n_unique_pT` and diagnostics; one `ResumableCSV` (part 1's class) per protocol, groups appended and fsynced, `_done.tsv` resume log; a config guard refuses to mix runs with different settings in one folder (use `--tag`). Models go to `<out_root>/models_v6_part3` so that parts 1 and 3 never write the same artefact files.

## Smoke test (cloud workspace, 2 CPU cores, OMP_NUM_THREADS=1, about 8 minutes of compute in total)

Set-up: `smoke_C/` = copy of `release/pkg` + `exp8_common.py` + the part-3 files; `data/TON-IoT/TON_IoT.csv` linked to `final/data/TON_IoT.csv` (the path `DATASET_FILES.md` gives). `--quick`: 20,000-row stratified subsample (AE window 2,843, validation 4,000, test 4,000 rows; |A| = |B| = 237; 948 benign test flows), 3 epochs.

1. One seed, all standard groups, `--crosscheck`: 34 s, no error; signal self-check 0; `V3_det_clipped` against `core.evaluate_variants` 0 (30 numbers).
2. Five seeds (0 to 4), all standard groups, `--mondrian_min 20` (so that the 20,000-row run has real Mondrian categories, 3.8 on average): 2.5 min. Mean benign FPR over the five seeds (min to max over seeds):

| Variant | alpha 0.05 | alpha 0.01 | alpha 0.10 | distinct p_T / 4,000 |
| --- | --- | --- | --- | --- |
| V3_det_clipped (= release) | 0.056 (0.039 to 0.084) | 0.012 | 0.092 | 123 |
| V3_smooth | 0.058 (0.040 to 0.084) | 0.012 | 0.097 | 4,000 |
| V3_fuse_minp | 0.052 | 0.006 | 0.099 | 4,000 |
| V3_fuse_stouffer_learned | 0.058 | 0.010 | 0.101 | 4,000 |
| V3_mondrian | 0.048 (0.035 to 0.062) | 0.010 | 0.095 | 4,000 |
| V3_U | 0.053 | 0.015 | 0.099 | 4,000 |
| V3_best_single | 0.057 | 0.017 | 0.106 | 4,000 |

Every C-rule variant (24 stems x 3 levels) had a mean realised FPR between 0.0057 and 0.0167 at alpha = 0.01, 0.043 and 0.058 at 0.05, and 0.092 and 0.106 at 0.10. With |B| = 237 and 948 benign test flows the per-seed sampling spread at 0.05 is about 0.016, so these are consistent with the nominal levels. Smoothed variants give every test flow its own p-value (4,000 of 4,000) against 123 for the release rule. Mondrian lowered the mean per-cluster deviation `cat_fpr_maxdev` at 0.05 from 0.062 (pooled) to 0.041. The Macro-F1 values of a 3-epoch, 20,000-row run say nothing about the full runs and are not reported.
3. Temporal path. **The data were faked**: `smoke_C/tools/make_fake_days.py` (not part of the bundle) cuts TON-IoT rows into CICIDS-style per-day files (Monday benign; Wednesday benign + dos/scanning/injection; Thursday-Morning benign + xss/backdoor; Friday-Morning and Friday-Afternoon-PortScan with attacks and a benign mix drawn mostly from the non-dominant protocol, to inject drift), with a string `Label` column. Run with `--train_days monday --sample_frac 1.0 --seeds 0-1 --quick --mondrian_min 20`: 52 s, every temporal group ran (release, det, smooth, mondrian, recal, aci with phi 0.01 and 0.05, Fisher and Stouffer); `V3_det_clipped` equals `REL_V2_conf` (0, 60 numbers); the chronological order put Friday-Morning (rank 0.0) before Friday-Afternoon-PortScan (rank 1.1); ACI audited 69 to 71 flows at phi 0.01 and about 290 at 0.05. The first attempt crashed in the log printer on the release rows (NaN `n_unique_pT`); this was fixed, and the resume then skipped the saved release group and completed the rest, which also exercised the resume path. The fake drift was mild (Friday FPR 0.054 to 0.055 for the pooled rules), so the smoke says nothing about how Mondrian or ACI behave on the real Friday.
4. `run_v6_part3.sh smoke` ran end to end (with a stand-in `conda`): 38 s; a second identical command skipped everything ("everything requested is done").
5. Determinism: two identical runs (det, smooth, fuse, U, mondrian) gave identical rows (item 2 of the design decisions).
6. `build_tables_v6_model.py` on the smoke CSVs produced all four tables; they compile with pdflatex (booktabs, graphicx).
7. Unit checks of `exp11_core` on synthetic data: with heavily tied scores and 93 references, P[p <= 0.05] was 0.000 for the release rule and 0.051 for the smoothed rule (4,000 replications); under a simulated drift where the fixed rule gave FPR 0.154, ACI gave 0.069 (phi 0.01) and 0.0505 (phi 0.05).

## Limitations and open points

- **Wall times are estimates** (from code paths and the smoke run, not measured on the server). Read `fit_s` and `group_s` after the first seed.
- **Randomised decisions.** Smoothed p-values make two runs on the same flow disagree near the threshold. The draws are seeded, so results are reproducible, but an operator sees a randomised rule. The paper text says so (remark after Proposition 1).
- **The AURA-U generator is a heuristic.** Its percentiles and shares were fixed before any run and not tuned; it may favour detectors sensitive to out-of-range values. In the smoke it often chose K = 2 (purity on surrogates prefers few clusters); watch the `same_selection_as_labelled` column.
- **Mondrian clusters come from the label-assisted K** (part of the fitted model). A fully label-free deployment would combine AURA-U's K-means with Mondrian; this is not implemented as a separate variant.
- **ACI assumes the audit is independent of the flows** and that the flow sequence is not chosen in response to the audits. It uses labels; the tables report how many.
- **Fixed partition.** Like exp7, all seeds share the `random_state=42` partition (audit M8); part 2 (`exp9`) handles new partitions. Five temporal seeds allow directional statements only.
- **Not covered here:** baselines under the conformal rule and in the temporal protocol (part 1, `exp8_*`); the sensitivity sweep (part 2).
- The new reference `steinwart2005classification` was written from memory; run the citation check before submission.
