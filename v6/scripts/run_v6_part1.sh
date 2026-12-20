#!/usr/bin/env bash
# =============================================================================================
# run_v6_part1.sh  --  AURA v6, part 1 (exp8): every detector under the same conformal rule
#                      + LUNAR / IForest / ECOD / AE in the day-ordered CICIDS2017 protocol
# Linux runner (lab server). Windows commands: RUN_ME_V6_part1.txt.
#
# Run from the PROJECT ROOT (the folder holding exp7_aura_v5.py, aura_v5_core.py, src/), after
# copying exp8_common.py, exp8_conformal_baselines.py, exp8_temporal_baselines.py,
# build_tables_v6_conformal.py and this file there.
#
#   conda activate ai_lab
#   bash run_v6_part1.sh check      # environment + dataset folders, 10 s
#   bash run_v6_part1.sh dryrun     # 5-minute end-to-end dry run in the foreground (do this first)
#   bash run_v6_part1.sh start      # launches lanes A and B with nohup, returns at once
#   bash run_v6_part1.sh status     # progress (rows written, last log lines)
#   bash run_v6_part1.sh tables     # LaTeX tables + summary, at any time (partial results are fine)
#   bash run_v6_part1.sh stop       # stops both lanes (finished groups are kept)
#
# Resume: everything is resume-safe. After a crash, reboot or `stop`, run `bash run_v6_part1.sh start`
# again: finished (dataset, seed, method) groups are skipped, an unfinished group is redone.
#
# Settings (environment variables; defaults in brackets):
#   PY         python interpreter                                  [python]
#   DATA_ROOT  folder with TON-IoT/ Edge-IIoT/ CICIOT2023/ CICI20/ CICIDS2017_days/  [~/Yazan/datasets]
#              (other spellings such as TON_IoT, ciciot2023, CICIDS2017 are found automatically)
#   OUT_ROOT   results -> $OUT_ROOT/aura_v6, logs -> $OUT_ROOT/logs_v6   [results_v2]
#   THREADS    BLAS / torch threads per lane                         [8]
#   N_SEEDS    seeds of experiment 1                                 [10]
#   VERIFY     released standard_per_seed.csv   [first of $OUT_ROOT/aura_v5/..., results/aura_v5/...]
#   CUDA_VISIBLE_DEVICES is passed through (both lanes share one GPU; the models are small)
# =============================================================================================
set -u
PY="${PY:-python}"
DATA_ROOT="${DATA_ROOT:-$HOME/Yazan/datasets}"
OUT_ROOT="${OUT_ROOT:-results_v2}"
THREADS="${THREADS:-8}"
N_SEEDS="${N_SEEDS:-10}"
LOG="$OUT_ROOT/logs_v6"
mkdir -p "$LOG"

if [ -z "${VERIFY:-}" ]; then
  for f in "$OUT_ROOT/aura_v5/standard_per_seed.csv" "results/aura_v5/standard_per_seed.csv" "results_v2/aura_v5/standard_per_seed.csv"; do
    if [ -f "$f" ]; then VERIFY="$f"; break; fi
  done
fi
VERIFY="${VERIFY:-}"
VT=""
for f in "$OUT_ROOT/aura_v5/temporal_per_seed.csv" "results/aura_v5/temporal_per_seed.csv" "results_v2/aura_v5/temporal_per_seed.csv"; do
  if [ -f "$f" ]; then VT="$f"; break; fi
done
VARG=();  [ -n "$VERIFY" ] && VARG=(--verify_against "$VERIFY")
VTARG=(); [ -n "$VT" ] && VTARG=(--verify_against "$VT")
COMMON=(--data_root "$DATA_ROOT" --out_root "$OUT_ROOT" --threads "$THREADS")

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# run one step; a step that ends with failed groups (exit 1) is retried once (the retry only redoes those groups)
step() {
  local name="$1"; shift
  local lf="$LOG/$name.log"
  echo "[$(ts)] START $name" | tee -a "$LOG/lanes.log"
  for attempt in 1 2; do
    echo "===== $(ts) attempt $attempt: $*" >> "$lf"
    "$@" >> "$lf" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then echo "[$(ts)] DONE  $name" | tee -a "$LOG/lanes.log"; return 0; fi
    echo "[$(ts)] $name exited with $rc (attempt $attempt); see $lf" | tee -a "$LOG/lanes.log"
    [ $rc -eq 130 ] && return $rc
  done
  return 1
}

lane_a() {   # experiment 1: three IoT datasets, then CICIDS2017 without the autoencoder baseline
  step exp8_iot     "$PY" exp8_conformal_baselines.py "${COMMON[@]}" --datasets TON-IoT,Edge-IIoT,CICIoT2023 \
                    --n_seeds "$N_SEEDS" --methods LUNAR,AE,IFOREST,ECOD,ECOD_JOINT,KNN --alphas 0.10,0.05,0.02,0.01 "${VARG[@]}"
  step exp8_cicids  "$PY" exp8_conformal_baselines.py "${COMMON[@]}" --datasets CICIDS2017 \
                    --n_seeds "$N_SEEDS" --methods LUNAR,IFOREST,ECOD,ECOD_JOINT --alphas 0.10,0.05,0.02,0.01 "${VARG[@]}"
  echo "[$(ts)] lane A finished" | tee -a "$LOG/lanes.log"
}

lane_b() {   # experiment 2 (temporal), then the slow CICIDS2017 autoencoder baseline of experiment 1
  step exp8_temporal "$PY" exp8_temporal_baselines.py "${COMMON[@]}" --n_seeds 5 \
                     --methods LUNAR,IFOREST,ECOD,AE --alphas 0.05,0.01 "${VTARG[@]}"
  step exp8_cicids_ae "$PY" exp8_conformal_baselines.py "${COMMON[@]}" --datasets CICIDS2017 --n_seeds "$N_SEEDS" \
                     --no_aura --methods AE --alphas 0.10,0.05,0.02,0.01 --tag _ae --models_dir "$OUT_ROOT/models_v6_ae"
  echo "[$(ts)] lane B finished" | tee -a "$LOG/lanes.log"
}

case "${1:-help}" in
  check)
    echo "python: $(command -v "$PY")"; "$PY" - <<'EOF'
import sys, importlib
print("python", sys.version.split()[0])
for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "pyod", "joblib", "matplotlib"):
    try:
        mod = importlib.import_module(m); print(f"  {m:10s} {getattr(mod, '__version__', '?')}")
    except Exception as ex:
        print(f"  {m:10s} MISSING ({ex})")
import torch; print("  cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
for f in ("exp7_aura_v5.py", "aura_v5_core.py", "src/threat_discovery.py", "exp1_extended_baselines.py", "exp3_temporal_cicids2017.py",
          "exp8_common.py", "exp8_conformal_baselines.py", "exp8_temporal_baselines.py", "build_tables_v6_conformal.py"):
    import os; print(f"  {'ok ' if os.path.exists(f) else 'MISSING'} {f}")
EOF
    "$PY" -c "
import sys; sys.argv=['x']
import exp8_common as c8
root='$DATA_ROOT'
print('DATA_ROOT', root, '->', c8.list_dir(root))
for n in ('TON-IoT','Edge-IIoT','CICIoT2023','CICIDS2017','CICIDS2017_days'):
    print(f'  {n:16s} ->', c8.resolve_dataset_dir(root, n))
"
    echo "OUT_ROOT=$OUT_ROOT  THREADS=$THREADS  N_SEEDS=$N_SEEDS"
    echo "VERIFY=${VERIFY:-<none found>}   temporal VERIFY=${VT:-<none found>}"
    ;;
  dryrun)
    "$PY" exp8_conformal_baselines.py "${COMMON[@]}" --datasets TON-IoT --n_seeds 1 --quick "${VARG[@]}" 2>&1 | tee "$LOG/dryrun_exp8.log"
    rc=${PIPESTATUS[0]}
    if "$PY" -c "import sys; sys.argv=['x']; import exp8_common as c8; sys.exit(0 if c8.resolve_dataset_dir('$DATA_ROOT','CICIDS2017_days') else 1)"; then
      "$PY" exp8_temporal_baselines.py "${COMMON[@]}" --n_seeds 1 --quick --methods LUNAR,ECOD 2>&1 | tee "$LOG/dryrun_temporal.log"
    else
      echo "(no CICIDS2017_days folder under $DATA_ROOT: temporal dry run skipped)"
    fi
    "$PY" build_tables_v6_conformal.py --v6 "$OUT_ROOT/aura_v6_quick" --out "$OUT_ROOT/aura_v6_quick/tables" > "$LOG/dryrun_tables.log" 2>&1 \
      && echo "dry-run tables: $OUT_ROOT/aura_v6_quick/tables" || echo "table builder FAILED, see $LOG/dryrun_tables.log"
    echo "dry run exit code (experiment 1): $rc   -- the numbers of a dry run are meaningless; only 'it ran' matters"
    ;;
  start)
    if [ -f "$LOG/lane_a.pid" ] && kill -0 "$(cat "$LOG/lane_a.pid")" 2>/dev/null; then echo "lane A is already running"; exit 1; fi
    if [ -f "$LOG/lane_b.pid" ] && kill -0 "$(cat "$LOG/lane_b.pid")" 2>/dev/null; then echo "lane B is already running"; exit 1; fi
    nohup bash "$0" _lane_a > "$LOG/lane_a.out" 2>&1 &  echo $! > "$LOG/lane_a.pid"
    nohup bash "$0" _lane_b > "$LOG/lane_b.out" 2>&1 &  echo $! > "$LOG/lane_b.pid"
    echo "started lane A (pid $(cat "$LOG/lane_a.pid")) and lane B (pid $(cat "$LOG/lane_b.pid")); logs in $LOG/"
    echo "follow with:  tail -f $LOG/lanes.log   or   bash $0 status"
    ;;
  _lane_a) lane_a ;;
  _lane_b) lane_b ;;
  status)
    for l in a b; do
      if [ -f "$LOG/lane_$l.pid" ] && kill -0 "$(cat "$LOG/lane_$l.pid")" 2>/dev/null; then echo "lane $l: running (pid $(cat "$LOG/lane_$l.pid"))"; else echo "lane $l: not running"; fi
    done
    echo "--- finished groups (dataset seed method):"
    for f in "$OUT_ROOT"/aura_v6/*_done.tsv; do [ -f "$f" ] && echo "$(basename "$f"): $(wc -l < "$f") groups"; done
    echo "--- lanes.log:"; tail -n 12 "$LOG/lanes.log" 2>/dev/null
    for f in "$LOG"/exp8_*.log; do [ -f "$f" ] && { echo "--- $(basename "$f"):"; grep -E "^\[exp8\]" "$f" | tail -n 3; }; done
    true
    ;;
  tables)
    V5ARG=(); [ -n "$VERIFY" ] && V5ARG=(--v5 "$(dirname "$VERIFY")")
    "$PY" build_tables_v6_conformal.py --out_root "$OUT_ROOT" "${V5ARG[@]}" 2>&1 | tee "$LOG/tables.log"
    ;;
  stop)
    for l in a b; do
      if [ -f "$LOG/lane_$l.pid" ]; then p=$(cat "$LOG/lane_$l.pid"); pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo "stopped lane $l"; fi
    done
    ;;
  *)
    sed -n '2,30p' "$0"
    ;;
esac
