AURA v6 SERVER RUN KIT  (18 December 2026)
===========================================
Everything here is NEW code. Nothing in the released AURA code is changed: copy these files into the
project root, next to exp7_aura_v5.py and src/, and run them from there.

Three parts, each with its own sheet (Windows: RUN_ME_V6_partN.txt; Linux: run_v6_partN.sh):
  part 1  exp8_*            every detector (LUNAR, AE, IForest, ECOD, kNN) under the SAME conformal rule
                            as AURA-C; AURA with unclipped scores; LUNAR in the day-ordered CICIDS2017 test
                            -> audit C4, M1 (the item no rewording can fix)
  part 2  exp9_*, exp10_*   5 new partitions x 2 seeds with train-only preprocessing (+ tuned baselines);
          make_ciciot2023_sample.py  documented CICIoT2023 sample with >= 40,000 benign flows;
                            DoS+DDoS held out together; sensitivity sweep on the four-evidence model
                            -> audit M5, M6, M7, M8, M11
  part 3  exp11_*           model improvements on the same fit: smoothed (randomised) conformal p-values on
                            unclipped scores; 9 fusion rules incl. CoFIDS min-p, MCDE weighted min, Cauchy,
                            Stouffer, learned Stouffer; 3-evidence model without reconstruction; AURA-U
                            (no attack labels for selection); Mondrian (per-cluster) conformal; ACI under
                            drift with a 1% / 5% audit budget
                            -> novelty, "not label-free", "bound fails under drift", the CICIoT2023 tie artefact

ORDER  (do the dry runs first; each takes about 5 minutes and must finish without errors)
  1. part 3, CICIoT2023 then TON-IoT              (few hours; decides the paper's final model)
  2. part 1, three IoT datasets                   (~2 h)
  3. part 3 temporal + part 1 temporal            (~3-4 h)
  4. part 2 steps 1-3 (needs the official CIC-IoT-2023 CSV files for the new sample)
  5. part 2 partitions, part 1 CICIDS2017, part 3 CICIDS2017   (longest: ~1.5-2 days in total)
  Two windows / two nohup lanes can run at the same time; CICIDS2017 needs ~25-30 GB RAM at peak.

LINUX SERVER (example)  -- FIRST run:  bash setup_server.sh   (puts release + kit together, builds the data folder)
  conda activate ai_lab
  export DATA_ROOT=~/Yazan/datasets  OUT_ROOT=~/Yazan/aura_runs
  bash run_v6_part3.sh smoke ; bash run_v6_part1.sh check ; bash run_v6_part1.sh dryrun ; bash run_v6_part2.sh dryrun
  then:  bash run_v6_part3.sh ; bash run_v6_part1.sh start ; bash run_v6_part2.sh start
  Dataset folders are found by name (TON-IoT, Edge-IIoT, CICIOT2023, CICI20 = CICIDS2017, CICIDS2017_days).
  CICIoT2023 is not in ~/Yazan/datasets on the lab server: copy it from the Windows workstation first.

IMPORTANT
 * Seeds: the release exp7 never seeds numpy's global generator, which PyOD's LUNAR uses, so the v6
   scripts seed Python, NumPy and torch per run. v6 numbers will therefore not match the paper digit for
   digit; compare methods inside the new files.
 * Everything resumes: run the same command again after a crash or reboot.
 * When done, send back the folder <out_root>/aura_v6 (CSVs, *_done files, tables) and the logs.
   Then the paper is updated from those files (fragments/method/results_plan.md says which claim each
   outcome allows; fragments/method/method_additions.tex is the method text for the new variants).
 * Details per part: NOTES_part1.md, NOTES_part2.md, NOTES_part3.md.

PART 4 (added 19 December 2026): security experiments for the review items marked (c) "not planned"
  part 4  exp12_*           exp12_security.py with six sub-commands, exp12_datasets.py (new loaders), tables S1-S6
          contamination     R2-6  attacks at rate c = 0/.01/.05/.10 in the training window (+ contaminated B)
          orientation       R1-4  unseen-family hold-out with learned sigma_k vs sigma_k = +1
          jweights          R1-6  weights of the composite objective J (detectors + fusion weights re-chosen)
          evasion           R2-6  feature-space mimicry on attacker-controllable features (not realisable flows)
          alarms_per_day    R2-5  benign alarms per day / file / hour (hour needs TrafficLabelling timestamps)
          standard_extra    R2-7, R2-2  NF-ToN-IoT-v2, NF-BoT-IoT-v2, IoT-23 + host-disjoint splits
                            (also TON-IoT and Edge-IIoT host-disjoint; IoT-23 time-ordered)
  Sheets: RUN_ME_V6_part4.txt (Windows), run_v6_part4.sh (Linux: smoke / start / status / tables / stop),
  NOTES_part4.md (design, smoke test, limitations). Needs exp8_common.py from part 1.
  New data: NF-v2 CSVs in D:\Master\Datasets\NF-v2 (Linux NF_ROOT), IoT-23 in D:\Master\Datasets\IoT23
  (Linux ~/Yazan/datasets/IoT23); the first run samples 300,000 rows per dataset and caches the sample.
  Order inside part 4: standard_extra NF-ToN-IoT-v2 + TON-IoT host, contamination, evasion, alarms_per_day,
  orientation + jweights, then NF-BoT / IoT-23 / Edge host. ~3.5 h (lane B) and ~7-9 h (lane A) in parallel.
  Linux: bash run_v6_part4.sh smoke ; then bash run_v6_part4.sh start
