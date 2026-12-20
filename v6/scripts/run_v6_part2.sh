#!/usr/bin/env bash
# =============================================================================================
# run_v6_part2.sh  --  AURA v6, part 2: new partitions + train-only preprocessing (exp9),
#                      documented CICIoT2023 sample (make_ciciot2023_sample + reruns),
#                      joint DDoS+DoS holdout (exp10_holdout_dos), four-evidence sensitivity (exp10)
# Linux runner (lab server). Windows commands: RUN_ME_V6_part2.txt.
#
# Run from the PROJECT ROOT (the folder holding exp7_aura_v5.py, aura_v5_core.py, src/), after
# copying exp9_common.py, exp9_partitions.py, exp10_sensitivity_v5.py, exp10_holdout_dos.py,
# make_ciciot2023_sample.py, build_tables_v6_robust.py and this file there.
#
#   conda activate ai_lab
#   bash run_v6_part2.sh check                  # environment + dataset folders, 10 s
#   bash run_v6_part2.sh dryrun                 # 5-minute end-to-end dry run in the foreground (do this first)
#   bash run_v6_part2.sh sample /path/to/CSV    # build CICIOT2023_v2 from the official CSV release (foreground, ~10 min)
#   bash run_v6_part2.sh start                  # launches lanes C (IoT) and D (CICIDS2017) with nohup
#   bash run_v6_part2.sh start C                # only one lane
#   bash run_v6_part2.sh status                 # progress
#   bash run_v6_part2.sh tables                 # LaTeX tables + summary at any time (partial results are fine)
#   bash run_v6_part2.sh stop                   # stops the lanes (finished units are kept)
#
# Resume: `start` again after a crash, reboot or `stop`. exp9 / exp10 skip finished units; each
# exp7 step (not resumable by itself) leaves a marker $OUT_ROOT/aura_v6/.done_<step> when it ends
# with exit code 0 and is skipped afterwards (delete the marker to redo it).
#
# Settings (environment variables; defaults in brackets):
#   PY                python interpreter                                              [python]
#   DATA_ROOT         folder with TON-IoT/ Edge-IIoT/ CICIOT2023/ CICI20/ (+ CICIOT2023_v2/ after `sample`)
#                                                                                     [~/Yazan/datasets]
#   OUT_ROOT          results -> $OUT_ROOT/aura_v6, models -> $OUT_ROOT/models_v6, logs -> $OUT_ROOT/logs_v6
#                                                                                     [results_v2]
#   THREADS           BLAS / torch threads per lane                                   [8]
#   SPLIT_SEEDS       partitions of exp9                                              [42,101,202,303,404]
#   N_SEEDS_PART      model seeds per partition                                       [2]
#   N_SEEDS_SENS      seeds of the sensitivity sweep                                  [3]
#   CICIDS_FIRST      baselines of the first CICIDS2017 pass                          [LUNAR,IFOREST,ECOD,GBDT]
#   CICIDS_SECOND     baselines added in the second pass (slow there; DIF/DAGMM never) [AE,HSTREES,DEEPSVDD]
#   CUDA_VISIBLE_DEVICES is passed through (both lanes share one GPU; the models are small)
# =============================================================================================
set -u
PY="${PY:-python}"
DATA_ROOT="${DATA_ROOT:-$HOME/Yazan/datasets}"
OUT_ROOT="${OUT_ROOT:-results_v2}"
THREADS="${THREADS:-8}"
SPLIT_SEEDS="${SPLIT_SEEDS:-42,101,202,303,404}"
N_SEEDS_PART="${N_SEEDS_PART:-2}"
N_SEEDS_SENS="${N_SEEDS_SENS:-3}"
CICIDS_FIRST="${CICIDS_FIRST:-LUNAR,IFOREST,ECOD,GBDT}"
CICIDS_SECOND="${CICIDS_SECOND:-AE,HSTREES,DEEPSVDD}"
RES="$OUT_ROOT/aura_v6"
LOG="$OUT_ROOT/logs_v6"
mkdir -p "$LOG" "$RES"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" PYTHONUNBUFFERED=1
COMMON=(--data_root "$DATA_ROOT" --out_root "$OUT_ROOT" --threads "$THREADS")

ts() { date '+%Y-%m-%d %H:%M:%S'; }
note() { echo "[$(ts)] $*" | tee -a "$LOG/part2_steps.log"; }

# folder of a dataset name under DATA_ROOT (same candidates as exp9_common.DATA_DIR_CANDIDATES)
ds_dir() {
    "$PY" -c 'import sys; import exp9_common as C; print(C.resolve_dataset_dir(sys.argv[1], sys.argv[2]) or "")' "$DATA_ROOT" "$1" 2>/dev/null
}

# step NAME CMD... : resumable script -> always (re)run; it skips finished units itself
step() {
    local name="$1"; shift
    note "lane ${LANE:-?} START $name"
    "$@" >> "$LOG/lane${LANE:-X}_${name}.log" 2>&1
    local rc=$?
    note "lane ${LANE:-?} END   $name exit=$rc (0 ok, 2 = some units failed, see the log)"
    return 0
}

# once NAME CMD... : non-resumable command (exp7) -> skipped when its marker exists
once() {
    local name="$1"; shift
    if [ -f "$RES/.done_$name" ]; then note "lane ${LANE:-?} SKIP  $name (marker $RES/.done_$name)"; return 0; fi
    note "lane ${LANE:-?} START $name"
    "$@" >> "$LOG/lane${LANE:-X}_${name}.log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] && touch "$RES/.done_$name"
    note "lane ${LANE:-?} END   $name exit=$rc"
    return 0
}

lane_C() {   # IoT datasets: M11 counts + joint holdout, CICIoT2023-v2 reruns, partitions, sensitivity
    LANE=C
    local ciot v2
    ciot="$(ds_dir CICIoT2023)"; v2="$(ds_dir CICIoT2023-v2)"
    # 1. M11 on the paper's CICIoT2023 file: DoS rows in validation (minutes) + DDoS+DoS held out together (~10 min)
    if [ -n "$ciot" ]; then
        step holdout_dos_paper "$PY" exp10_holdout_dos.py "${COMMON[@]}" --datasets CICIoT2023 --n_seeds 10
    fi
    # 2. documented CICIoT2023-v2 sample (built beforehand with `bash run_v6_part2.sh sample <CSV folder>`)
    if [ -n "$v2" ]; then
        once v2_standard "$PY" exp7_aura_v5.py standard --data_path "$v2" --dataset_name CICIoT2023-v2 --n_seeds 10 \
             --results_dir "$RES/ciciot2023_v2" --models_dir "$OUT_ROOT/models_v6/exp7_v2"
        for fam in Mirai DDoS Recon; do
            once "v2_holdout_$fam" "$PY" exp7_aura_v5.py holdout --data_path "$v2" --dataset_name CICIoT2023-v2 \
                 --family_column label --holdout "$fam" --n_seeds 10 \
                 --results_dir "$RES/ciciot2023_v2" --models_dir "$OUT_ROOT/models_v6/exp7_v2"
        done
        step holdout_dos_v2 "$PY" exp10_holdout_dos.py "${COMMON[@]}" --datasets CICIoT2023-v2 --n_seeds 10
        # baselines on the identical partition as exp7 standard (split 42, statistics on all rows = paper protocol)
        step v2_baselines "$PY" exp9_partitions.py "${COMMON[@]}" --datasets CICIoT2023-v2 --split_seeds 42 --n_seeds 10 \
             --fit_scope all --no_aura --tune_baselines --out_name partitions_per_run_ciciot2023v2.csv
    else
        note "lane C: no CICIOT2023_v2 folder under $DATA_ROOT -> v2 steps skipped (run: bash run_v6_part2.sh sample <CSV folder>)"
    fi
    # 3. new partitions x seeds, train-only preprocessing, IoT datasets (+ v2 if present)
    local dsets="TON-IoT,Edge-IIoT,CICIoT2023"
    [ -n "$v2" ] && dsets="$dsets,CICIoT2023-v2"
    step partitions_iot "$PY" exp9_partitions.py "${COMMON[@]}" --datasets "$dsets" --split_seeds "$SPLIT_SEEDS" \
         --n_seeds "$N_SEEDS_PART" --tune_baselines
    # 4. sensitivity, IoT datasets
    step sens_iot "$PY" exp10_sensitivity_v5.py "${COMMON[@]}" --datasets TON-IoT,Edge-IIoT,CICIoT2023 --n_seeds "$N_SEEDS_SENS"
    note "lane C finished"
}

lane_D() {   # CICIDS2017, most important first
    LANE=D
    step partitions_cicids_1 "$PY" exp9_partitions.py "${COMMON[@]}" --datasets CICIDS2017 --split_seeds "$SPLIT_SEEDS" \
         --n_seeds "$N_SEEDS_PART" --tune_baselines --baselines "$CICIDS_FIRST" --out_name partitions_per_run_cicids.csv
    step sens_cicids_1 "$PY" exp10_sensitivity_v5.py "${COMMON[@]}" --datasets CICIDS2017 --n_seeds "$N_SEEDS_SENS" \
         --factors latent_dim,k_clusters --out_name sensitivity_v5_per_seed_cicids.csv
    step sens_cicids_2 "$PY" exp10_sensitivity_v5.py "${COMMON[@]}" --datasets CICIDS2017 --n_seeds "$N_SEEDS_SENS" \
         --factors cal_size,grid_step,cal_frac --out_name sensitivity_v5_per_seed_cicids.csv
    step partitions_cicids_2 "$PY" exp9_partitions.py "${COMMON[@]}" --datasets CICIDS2017 --split_seeds "$SPLIT_SEEDS" \
         --n_seeds "$N_SEEDS_PART" --baselines "$CICIDS_SECOND" --out_name partitions_per_run_cicids.csv
    note "lane D finished"
}

start_lane() {
    local L="$1"
    if [ -f "$LOG/lane$L.pid" ] && kill -0 "$(cat "$LOG/lane$L.pid")" 2>/dev/null; then
        echo "lane $L is already running (pid $(cat "$LOG/lane$L.pid"))"; return
    fi
    setsid nohup bash "$0" "_lane$L" >> "$LOG/lane$L.out" 2>&1 < /dev/null &
    echo $! > "$LOG/lane$L.pid"
    echo "lane $L started (pid $!), log: $LOG/lane$L.out and $LOG/lane${L}_<step>.log"
}

case "${1:-help}" in
  check)
    echo "python: $("$PY" -c 'import sys; print(sys.version.split()[0])')   DATA_ROOT=$DATA_ROOT   OUT_ROOT=$OUT_ROOT"
    "$PY" -c "
import exp9_common as C
E, core, X1, problems, notes = C.preflight(need_baselines=['LUNAR','AE','IFOREST','ECOD','DIF','DAGMM','HSTREES','DEEPSVDD','GBDT'], need_exp2=True)
for n in ['TON-IoT','Edge-IIoT','CICIoT2023','CICIoT2023-v2','CICIDS2017']:
    print(f'  {n:14s} ->', C.resolve_dataset_dir('$DATA_ROOT', n) or 'NOT FOUND')
print('PREFLIGHT', 'OK' if not problems else 'PROBLEMS: ' + '; '.join(problems))
" ;;
  dryrun)
    rm -rf "$OUT_ROOT/aura_v6_quick" "$OUT_ROOT/models_v6_quick"
    set -o pipefail
    rc=0
    "$PY" exp9_partitions.py "${COMMON[@]}" --quick --fresh --datasets TON-IoT --tune_baselines 2>&1 | tail -n 25 || rc=1
    "$PY" exp10_sensitivity_v5.py "${COMMON[@]}" --quick --fresh --datasets TON-IoT 2>&1 | tail -n 20 || rc=1
    "$PY" exp10_holdout_dos.py "${COMMON[@]}" --quick --fresh --datasets TON-IoT --family_column type --old_holdout ddos --count_prefix dos 2>&1 | tail -n 8 || rc=1
    "$PY" build_tables_v6_robust.py --out_root "$OUT_ROOT" --results_dir aura_v6_quick --include_quick 2>&1 | tail -n 6 || rc=1
    [ $rc -eq 0 ] && echo "DRY RUN OK (numbers of a dry run mean nothing). Now: bash run_v6_part2.sh start" \
                  || echo "DRY RUN FAILED -- send $OUT_ROOT/aura_v6_quick/*.txt and this output" ;;
  sample)
    [ -z "${2:-}" ] && { echo "usage: bash run_v6_part2.sh sample /path/to/official/CICIoT2023/CSV"; exit 1; }
    "$PY" make_ciciot2023_sample.py --src "$2" --data_root "$DATA_ROOT" 2>&1 | tee "$LOG/make_ciciot2023_sample.log" ;;
  start)
    case "${2:-CD}" in *C*) start_lane C ;; esac
    case "${2:-CD}" in *D*) start_lane D ;; esac ;;
  _laneC) lane_C ;;
  _laneD) lane_D ;;
  status)
    for L in C D; do
      if [ -f "$LOG/lane$L.pid" ] && kill -0 "$(cat "$LOG/lane$L.pid")" 2>/dev/null; then echo "lane $L: RUNNING (pid $(cat "$LOG/lane$L.pid"))"; else echo "lane $L: not running"; fi
    done
    echo "--- steps"; tail -n 12 "$LOG/part2_steps.log" 2>/dev/null
    echo "--- finished units"
    for f in "$RES"/partitions_per_run*_done.jsonl "$RES"/sensitivity_v5_per_seed*_done.jsonl "$RES"/holdout_dos_per_seed*_done.jsonl; do
      [ -f "$f" ] && echo "  $(basename "$f"): $(grep -c '"ok"' "$f") ok, $(grep -c '"failed"' "$f") failed"
    done
    echo "--- last progress lines"
    for f in "$RES/exp9_log.txt" "$RES/exp10_sens_log.txt" "$RES/exp10_holdout_log.txt"; do
      [ -f "$f" ] && { echo "  $(basename "$f"):"; grep -E '>>>|<<<|FAILED' "$f" | tail -n 3 | cut -c1-180; }
    done ;;
  tables)
    "$PY" build_tables_v6_robust.py --out_root "$OUT_ROOT" ;;
  stop)
    for L in C D; do
      if [ -f "$LOG/lane$L.pid" ]; then kill -TERM -- "-$(cat "$LOG/lane$L.pid")" 2>/dev/null && echo "lane $L stopped"; rm -f "$LOG/lane$L.pid"; fi
    done ;;
  *)
    sed -n '2,40p' "$0" ;;
esac
