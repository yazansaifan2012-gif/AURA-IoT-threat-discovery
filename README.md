# AURA: Adaptive Unified Risk Analytics for Cyber Threat Discovery in Heterogeneous IoT Environments

Code, per-seed results and table builders for the paper. Everything reported in the
paper is produced by the scripts in this folder from the four public datasets below;
nothing is tuned on the test split, and the per-seed CSVs under `results/` are the
exact run artefacts the tables were built from.

## Version used by the journal submission (v6)

The submitted manuscript (International Journal of Information Security) reports the v6
experiments. Their code and results are in `v6/`; the v5 files below are kept because the
v6 scripts import the v5 pipeline and because several supplementary tables (runtime,
ablation under the validation threshold) report the v5 model.

```
v6/scripts/exp8_*.py            every detector under the same conformal rule; day-ordered baselines
v6/scripts/exp9_*.py            five partitions with train-only preprocessing
v6/scripts/exp10_*.py           sensitivity sweep; joint DDoS+DoS hold-out
v6/scripts/exp11_*.py           smoothed p-values, merging rules, AURA-U, Mondrian and adaptive modes
v6/scripts/exp12_*.py           contamination, evasion, orientation, J weights, alarms per day,
                                NetFlow datasets, host-disjoint splits
v6/scripts/exp13_mondrian_confirm.py  held-out partitions (101, 202, 303, 404): pooled and
                                Mondrian conformal rules for AURA, LUNAR, kNN and AE
v6/scripts/run_v6_part1-5.sh    the five server runs, in order (setup_server.sh first)
v6/scripts/build_tables_v6_*.py table builders
v6/scripts/recompute_paper_numbers.py  recomputes every number and test quoted in the
                                paper from v6/results/per_run; its output is
                                v6/results/paper_numbers_output.txt
v6/results/per_run/             per-run CSVs (all methods, seeds and partitions)
v6/results/summary/             summary tables and paired tests used in the paper
v6/results/tables/              LaTeX tables written by the builders
```

Which file holds which manuscript table. Two partition experiments exist and must not be
mixed: exp9 (first replication, conservative p-values, split 42 plus the four new seeds) and
exp13 (confirmatory comparison, smoothed p-values, held-out split seeds 101-404 only).

| Manuscript | Source |
|---|---|
| Table 5 (held-out partitions, all detectors under the same rule) | `v6/results/summary/table5_heldout_partitions.csv`, tests in `table5_heldout_tests.csv`; built from `per_run/mondrian_confirm_per_run*.csv` (exp13) keeping `fit_scope == "train"` and `split_seed != 42` |
| Supplementary Table S7 (first replication) | `v6/results/summary/partitions_C_macro_f1.csv`, `partitions_S_macro_f1.csv` (exp9) |
| Every number and p-value quoted in the text | `v6/scripts/recompute_paper_numbers.py`, output `v6/results/paper_numbers_output.txt` |

The exp13 per-run files also contain two TON-IoT runs with the earlier all-rows preprocessing
(`fit_scope == "all"`), kept for reference only; no table uses them.

Large intermediate score files (`*.npz`) and run logs are not included; every script
regenerates them. `make_ciciot2023_sample.py` builds a documented CICIoT2023 sample from the
official release; it was not used for the reported results, which use the 79,935-flow sample
listed in `DATASET_FILES.md`.

Runtime: `results/runtime_v5/runtime_v5.csv` gives `fit_time_s` (e.g. 1,621.66 s for AURA on
CICIDS2017). The paper's end-to-end time (1,698 s) is the fit plus the scoring of the
validation and test windows; both figures appear in Supplementary Table S12.

## Layout (v5)

```
src/                       pipeline modules (preprocessing, autoencoder, clustering, detectors,
                           threshold search, baselines)
aura_v5_core.py            AURA v5: V_sel/V_cal split, orientation, split-conformal evidences,
                           weight search, fused p-value, AURA-S / AURA-C rules, ablation variants
exp7_aura_v5.py            AURA v5 driver: standard | holdout | temporal protocols
runtime_v5.py              fit time and scoring latency of the frozen four-evidence model
exp1_extended_baselines.py AutoEncoder, DeepSVDD, LUNAR, IForest, HST, GBDT (supervised reference)
run_comparison_FINAL.py    ECOD, DIF, DAGMM baselines (and the earlier three-signal AURA)
exp4_sensitivity.py        latent-dimension / cluster-count sweep (three-signal pipeline)
exp2_family_holdout.py     attack-family removal used by `exp7_aura_v5.py holdout`
exp3_temporal_cicids2017.py day-ordered CICIDS2017 loader used by `exp7_aura_v5.py temporal`
results/aura_v5/           AURA v5 per-seed CSVs (standard, calibration curve, selections,
                           7 holdouts, temporal, sensitivity)
results/baselines_v4/      baseline per-seed CSVs (exact threshold search for every method)
paper/build_tables_v5.py   builds every table of the paper and numbers.json from results/
paper/build_runtime_table.py builds the runtime table from results/runtime_v5/runtime_v5.csv
```

## Environment

Python 3.10+, `pip install -r requirements.txt` (PyTorch, scikit-learn, PyOD, DeepOD,
pandas, SciPy, psutil). The reported runs used an NVIDIA RTX A5500 for the autoencoder
and DAGMM; every other stage runs on the CPU. Fit times in the paper are for that machine.

## Datasets

Place each dataset as CSV file(s) in a folder; every CSV in a folder is concatenated
(schemas must be identical). The loader reads whole files, no sampling.

| Paper name  | Source                                              | Files used | Rows after loading | Binary rule |
|-------------|-----------------------------------------------------|------------|--------------------|-------------|
| TON-IoT     | Alsaedi et al. 2020, Train_Test_Network.csv          | 1 file     | 211,043            | numeric `label` (0 = normal) |
| Edge-IIoT   | Ferrag et al. 2022, ML-EdgeIIoT-dataset.csv          | 1 file     | 157,800            | `attack_label` (0/1); `attack_type` is the family column and is **removed** from the features |
| CICIoT2023  | Neto et al. 2023, CIC-IoT-2023 CSV release           | see `DATASET_FILES.md` | 79,935 | `label` = `BenignTraffic` → benign, else attack; family = prefix before `-` |
| CICIDS2017  | Sharafaldin et al. 2018, MachineLearningCVE CSVs     | see `DATASET_FILES.md` | 2,520,751 | `Label` = `BENIGN` → benign, else attack |

The exact file names and per-file row counts used for the reported runs are listed in
`DATASET_FILES.md`. The temporal protocol reads the eight official per-day MachineLearningCVE files from `data/CICIDS2017_days/`
through `exp3_temporal_cicids2017.py`, which assigns each file to its day by name.

### Preprocessing (`src/data_preprocessing.py`, identical for every method)

1. Column names lower-cased; `+inf`/`-inf` replaced by NaN; all-NaN columns dropped;
   every remaining numeric NaN filled with the **column median**. **No row is removed.**
2. Identifier, timestamp, payload and label-derived columns dropped (`DROP_CANDIDATES`
   and `LABEL_COLUMN_CANDIDATES` in the module; the Edge-IIoT `attack_type` column is removed).
3. Binary label: a label value equal (ignoring case) to `benign`, `benigntraffic` or
   `normal` is benign (0); every other value is an attack (1); a numeric 0/1 label is used as is.
   The fitted mapping is saved to `<artifacts>/target_encoder.joblib`.
4. Categorical columns label-encoded; **all** columns standardised to zero mean, unit variance.
5. Stratified 60/20/20 train/validation/test split with `random_state=42`; the autoencoder
   trains on the benign rows of the training split (`ae_contamination=0`).

Steps 1 and 4 fit their statistics on the whole dataset before splitting (transductive,
label-free; this is what every reported experiment used). `--fit_scope train` fits the
medians, category mappings and scaler on the 60% training split only; the row partition
is unchanged because the split depends only on the labels and the seed.

## Reproducing the v5 results

These commands reproduce the v5 model and the release runs. Table numbers in the comments
refer to the earlier v5 draft, not to the submitted manuscript; the submitted (IJIS) version
is reproduced with the scripts in `v6/` (see the section above), whose table builders and
`recompute_paper_numbers.py` follow the manuscript's own numbering. The v5 runs remain the
source of the supplementary ablation, runtime and baseline tables.

Run from this folder. Seeds are `0 … n_seeds-1`; the seed sets the autoencoder
initialisation, the V_sel/V_cal split (`30000 + seed`), the conformal reference halves
(`10000 + seed`) and the subsampling inside the detectors. Replace `data\...` by your paths.

```
# AURA v5, main protocol + calibration curve + ablation variants + selections (Tables 4-10)
py exp7_aura_v5.py standard --data_path data\TON-IoT,data\Edge-IIoT,data\CICIOT2023,data\CICIDS2017 ^
   --dataset_name TON-IoT,Edge-IIoT,CICIoT2023,CICIDS2017 --n_seeds 10 --results_dir results\aura_v5

# unseen-family protocol (Table 11), one call per family
py exp7_aura_v5.py holdout --data_path data\CICIOT2023 --dataset_name CICIoT2023 --family_column label --holdout Mirai --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\CICIOT2023 --dataset_name CICIoT2023 --family_column label --holdout DDoS  --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\CICIOT2023 --dataset_name CICIoT2023 --family_column label --holdout Recon --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\Edge-IIoT --dataset_name Edge-IIoT --family_column Attack_type --holdout Ransomware --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\Edge-IIoT --dataset_name Edge-IIoT --family_column Attack_type --holdout Backdoor   --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\TON-IoT --dataset_name TON-IoT --family_column type --holdout ransomware --n_seeds 10 --results_dir results\aura_v5
py exp7_aura_v5.py holdout --data_path data\TON-IoT --dataset_name TON-IoT --family_column type --holdout backdoor   --n_seeds 10 --results_dir results\aura_v5

# day-ordered CICIDS2017 (Table 12)
py exp7_aura_v5.py temporal --data_path data\CICIDS2017_days --n_seeds 5 --results_dir results\aura_v5

# baselines, exact threshold search (Tables 4-5)
py exp1_extended_baselines.py --data_path <4 paths> --dataset_name <4 names> --n_seeds 10 --results_dir results\baselines_v4\ext_v4
py run_comparison_FINAL.py    --data_path <4 paths> --dataset_name <4 names> --n_seeds 10 --fusion_mode linear --results_dir results\baselines_v4\main_v4

# sensitivity sweep (Table 13; exploratory: 3 seeds IoT, 1 seed CICIDS2017)
py exp4_sensitivity.py --data_path <3 IoT paths> --dataset_name TON-IoT,Edge-IIoT,CICIoT2023 --factors latent_dim,k_clusters --n_seeds 3 --results_dir results\aura_v5\sens_v4
py exp4_sensitivity.py --data_path data\CICIDS2017 --dataset_name CICIDS2017 --factors latent_dim,k_clusters --n_seeds 1 --results_dir results\aura_v5\sens_v4_cicids

# runtime of the frozen four-evidence model (Table 14), one call per dataset
py runtime_v5.py --data_path data\TON-IoT --dataset_name TON-IoT --results_dir results\runtime_v5

# tables and numbers.json from the per-seed CSVs
python paper\build_tables_v5.py
python paper\build_runtime_table.py results\runtime_v5\runtime_v5.csv paper\tables\tab_runtime.tex
```

## Fixed hyperparameters (no per-dataset tuning)

| Component | Setting |
|---|---|
| Autoencoder | 128-64-16-64-128, ReLU, Adam lr 1e-3, weight decay 1e-5, batch 256, ≤60 epochs, early stopping (patience 8) on the reconstruction loss of a random 10% of the benign training rows held out from the updates |
| Clustering | MiniBatch K-Means; K from {2,3,4,5,6,8,10,12} by silhouette on training latents, then refined on a 5,000-row V_sel sample by 0.5·silhouette + 0.5·size-weighted purity (V_sel labels) |
| Latent detector pool | GMM (4 full-covariance components, reg 1e-3), kNN (k=10), LOF (k=10), GMM+kNN, GMM+LOF, LUNAR (5 neighbours); reference sets capped at 50,000 rows |
| Raw detector pool | LUNAR, Isolation Forest (200 trees), kNN (k=10) on the standardised inputs |
| Selection objective (V_sel) | J = 0.35·F1* + 0.35·ROC-AUC + 0.20·PR-AUC + 0.10·(1 − detection error) |
| Evidences | reconstruction error, cluster distance, latent detector, raw detector; orientation chosen on V_sel; split-conformal p-values against reference A (half of V_cal) |
| Fusion | Fisher (−log p) by default, Stouffer reported as ablation; weights on the 4-simplex, step 0.1, chosen by J on V_sel |
| Alarm rules | AURA-S: exact Macro-F1 threshold search on the whole validation window (same rule as every baseline); AURA-C: p_T ≤ α against reference B (other half of V_cal) |
| Baselines | PyOD / DeepOD reference implementations at their default hyperparameters (ECOD, DIF, DAGMM, DeepSVDD, LUNAR, IForest, HST, AutoEncoder); GBDT is a supervised reference |
| Metrics | Macro-F1 at the selected threshold; ROC-AUC; PR-AUC = scikit-learn average precision with attacks positive; benign FPR |
| Statistics | one-sided paired Wilcoxon over the 10 seeds of one dataset; average ranks on per-dataset means rounded to 3 decimals |

## Results files

`results/aura_v5/standard_per_seed.csv` holds, per dataset, seed and variant, the test
metrics at the AURA-S threshold and under AURA-C at α ∈ {0.05, 0.01}; `selection_per_seed.csv`
records which detectors, orientations and weights each seed chose; `calibration_curve_per_seed.csv`
holds the realised benign FPR at six nominal levels; `holdout_*_per_seed.csv` and
`temporal_per_seed.csv` hold the unseen-family and day-ordered runs. `paper/build_tables_v5.py`
regenerates every table and `numbers.json` (every figure quoted in the text) from these files.

## Licence and citation

Code: MIT. Datasets remain under their providers' terms. Please cite the paper if you use this code.
