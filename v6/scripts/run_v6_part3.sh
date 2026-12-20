#!/usr/bin/env bash
# =====================================================================================
# run_v6_part3.sh  --  AURA v6, part 3: model variants (exp11_model_variants.py)
#
# Run from the PROJECT ROOT (the folder holding exp7_aura_v5.py, aura_v5_core.py and src/),
# after copying into it: exp8_common.py, exp11_core.py, exp11_model_variants.py,
# build_tables_v6_model.py and this script.
#
#   bash run_v6_part3.sh                 # everything, in priority order, in the background
#   bash run_v6_part3.sh smoke           # 1-2 minute installation check only (foreground)
#   STEPS="ciciot ton" bash run_v6_part3.sh   # only some steps
#
# Resume-safe: every (dataset, seed, variant group) is appended and flushed when it finishes;
# start the same command again after a crash or reboot and finished groups are skipped.
# Logs: $OUT_ROOT/logs/part3_<step>.log ; results: $OUT_ROOT/aura_v6/
# =====================================================================================
set -u

DATA_ROOT="${DATA_ROOT:-$HOME/Yazan/datasets}"     # holds TON-IoT/, Edge-IIoT/, CICIOT2023/, CICI20/, CICIDS2017_days/
OUT_ROOT="${OUT_ROOT:-$HOME/Yazan/aura_runs}"
CONDA_ENV="${CONDA_ENV:-ai_lab}"
THREADS="${THREADS:-8}"                            # CPU threads for BLAS / torch
STEPS="${STEPS:-ciciot ton edge temporal cicids tables}"

# ---- environment
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then source "$HOME/anaconda3/etc/profile.d/conda.sh"
else eval "$(conda shell.bash hook 2>/dev/null)"; fi
set +u; conda activate "$CONDA_ENV" || { echo "cannot activate conda env $CONDA_ENV"; exit 1; }
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_ROOT/logs"

for f in exp7_aura_v5.py aura_v5_core.py exp8_common.py exp11_core.py exp11_model_variants.py build_tables_v6_model.py src/threat_discovery.py; do
  [ -f "$f" ] || { echo "missing $f: run this script from the project root after copying the bundle files"; exit 1; }
done

PY="python exp11_model_variants.py --data_root $DATA_ROOT --out_root $OUT_ROOT --threads $THREADS"

if [ "${1:-}" = "smoke" ]; then
  # 20,000 rows, 3 epochs, one seed: checks the installation (results go to aura_v6_quick)
  $PY --datasets TON-IoT --seeds 0 --quick --crosscheck 2>&1 | tee "$OUT_ROOT/logs/part3_smoke.log"
  exit ${PIPESTATUS[0]}
fi

run_step () {
  local step="$1"
  local log="$OUT_ROOT/logs/part3_${step}.log"
  echo "=== $(date '+%F %T') start $step" | tee -a "$log"
  case "$step" in
    ciciot)   $PY --datasets CICIoT2023 --seeds 0-9 --crosscheck >> "$log" 2>&1 ;;
    ton)      $PY --datasets TON-IoT    --seeds 0-9 --crosscheck >> "$log" 2>&1 ;;
    edge)     $PY --datasets Edge-IIoT  --seeds 0-9 --crosscheck >> "$log" 2>&1 ;;
    temporal) $PY --datasets CICIDS2017-temporal --temporal_seeds 0-4 >> "$log" 2>&1 ;;
    cicids)   $PY --datasets CICIDS2017 --seeds 0-4 >> "$log" 2>&1 && \
              $PY --datasets CICIDS2017 --seeds 5-9 >> "$log" 2>&1 ;;
    tables)   python build_tables_v6_model.py --results_dir "$OUT_ROOT/aura_v6" >> "$log" 2>&1 ; \
              python build_tables_v6_model.py --results_dir "$OUT_ROOT/aura_v6" --rule stouffer --alpha_tag C05 >> "$log" 2>&1 ;;
    *) echo "unknown step $step" >> "$log"; return 1 ;;
  esac
  local rc=$?
  echo "=== $(date '+%F %T') end $step (exit $rc)" | tee -a "$log"
  return $rc
}

if [ "${1:-}" != "_inner" ]; then
  nohup bash "$0" _inner > "$OUT_ROOT/logs/part3_master.log" 2>&1 &
  echo "started in the background (pid $!). Follow with:  tail -f $OUT_ROOT/logs/part3_master.log"
  echo "per-step logs: $OUT_ROOT/logs/part3_<step>.log ; re-run the same command to resume."
  exit 0
fi

for s in $STEPS; do
  run_step "$s" || echo "step $s returned an error; continuing with the next step (re-run to retry the failed groups)"
done
echo "=== $(date '+%F %T') part 3 finished. Tables: $OUT_ROOT/aura_v6/tables_v6_model.tex"
