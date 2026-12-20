#!/usr/bin/env bash
# =====================================================================================
# run_v6_part5.sh  --  AURA v6, part 5: Mondrian confirmation (exp13_mondrian_confirm.py)
#
# Run from the PROJECT ROOT (the folder holding exp7_aura_v5.py, aura_v5_core.py and src/),
# after copying into it: exp8_common.py, exp9_common.py, exp11_core.py, exp11_model_variants.py
# (parts 1-3, unchanged), exp13_mondrian_confirm.py, build_tables_v6_part5.py and this script.
#
#   bash run_v6_part5.sh smoke        # ~2 min installation check, foreground (-> aura_v6_quick)
#   bash run_v6_part5.sh plan         # open units and expected time, runs nothing
#   bash run_v6_part5.sh start        # two background lanes (nohup): A = IoT (priority), B = CICIDS2017
#   bash run_v6_part5.sh status       # finished units per file, lane state, last log lines
#   bash run_v6_part5.sh tables       # tables + tests from whatever is finished
#   bash run_v6_part5.sh stop         # stops both lanes (finished units stay; 'start' resumes)
#   bash run_v6_part5.sh step ton     # one step in the foreground
#   LANE_A="bridge ton" LANE_B="" bash run_v6_part5.sh start      # only some steps
#
# Priority (lane A, about 30-45 min on the lab server): bridge (TON-IoT, split 42, fit_scope all,
# seeds 0-1: must reproduce exp11's V3_mondrian_stouffer rows) -> TON-IoT -> Edge-IIoT -> CICIoT2023
# -> tables. Lane B (about 3 h, then about 1.7 h for AE): CICIDS2017 with LUNAR + KNN, then AE.
# The two lanes write DIFFERENT result files (CICIDS2017 -> mondrian_confirm_per_run_cicids.csv), so
# they never write the same CSV at the same time. Without a second lane:  LANE_B="" and
# LANE_A="bridge ton edge ciciot cicids cicids_ae".
#
# Resume-safe: every unit (AURA or one baseline for one dataset x split x seed) is appended, flushed
# and fsynced, then logged in <csv>_done.jsonl; run the same command again after a crash or reboot.
# Logs: $OUT_ROOT/logs/part5_<step>.log ; results: $OUT_ROOT/aura_v6/mondrian_confirm_per_run*.csv
# =====================================================================================
set -u

DATA_ROOT="${DATA_ROOT:-$HOME/Yazan/AURA/data}"   # holds TON-IoT/, Edge-IIoT/, CICIOT2023/, CICI20/ (as for exp9 / exp11)
OUT_ROOT="${OUT_ROOT:-$HOME/Yazan/AURA/runs}"     # same out_root as parts 1-4: results go to $OUT_ROOT/aura_v6
CONDA_ENV="${CONDA_ENV:-ai_lab}"
THREADS="${THREADS:-8}"
LANE_A="${LANE_A-bridge ton edge ciciot}"
LANE_B="${LANE_B-cicids cicids_ae}"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then source "$HOME/anaconda3/etc/profile.d/conda.sh"
else eval "$(conda shell.bash hook 2>/dev/null)"; fi
set +u; conda activate "$CONDA_ENV" 2>/dev/null || { echo "cannot activate conda env $CONDA_ENV"; exit 1; }
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_ROOT/logs"

for f in exp7_aura_v5.py aura_v5_core.py exp1_extended_baselines.py exp8_common.py exp9_common.py exp11_core.py \
         exp11_model_variants.py exp13_mondrian_confirm.py build_tables_v6_part5.py src/threat_discovery.py; do
  [ -f "$f" ] || { echo "missing $f: run this script from the project root after copying the bundle files"; exit 1; }
done

PY="python exp13_mondrian_confirm.py --data_root $DATA_ROOT --out_root $OUT_ROOT --threads $THREADS"
EXTRA=""                                             # set to --retry_failed for the second attempt of a step
RES="$OUT_ROOT/aura_v6"
CICIDS_CSV="--out_name mondrian_confirm_per_run_cicids.csv"

tables () {   # $1 = results dir
  local x11=""
  [ -f "$1/model_variants_per_seed.csv" ] && x11="--exp11_csv $1/model_variants_per_seed.csv"
  python build_tables_v6_part5.py --results_dir "$1" $x11
  python build_tables_v6_part5.py --results_dir "$1" --alpha 0.01 --suffix _a01
  python build_tables_v6_part5.py --results_dir "$1" --ref B --suffix _refB
}

run_step () {
  local step="$1"
  local log="$OUT_ROOT/logs/part5_${step}.log"
  local rc=0
  echo "=== $(date '+%F %T') start $step" | tee -a "$log"
  case "$step" in
    bridge)    # development partition, paper preprocessing: reproduces exp11 (seeds 0-1) + LUNAR/KNN on it
               $PY --datasets TON-IoT --fit_scope all --split_seeds 42 --seeds 0,1 --baselines LUNAR,KNN --crosscheck $EXTRA >> "$log" 2>&1 || rc=$? ;;
    ton)       $PY --datasets TON-IoT    $EXTRA >> "$log" 2>&1 || rc=$? ;;
    edge)      $PY --datasets Edge-IIoT  $EXTRA >> "$log" 2>&1 || rc=$? ;;
    ciciot)    $PY --datasets CICIoT2023 $EXTRA >> "$log" 2>&1 || rc=$? ;;
    cicids)    $PY --datasets CICIDS2017 --baselines LUNAR,KNN $CICIDS_CSV $EXTRA >> "$log" 2>&1 || rc=$? ;;
    cicids_ae) $PY --datasets CICIDS2017 --baselines AE $CICIDS_CSV $EXTRA >> "$log" 2>&1 || rc=$? ;;
    tables)    tables "$RES" >> "$log" 2>&1 || rc=$? ;;
    *) echo "unknown step $step" | tee -a "$log"; return 1 ;;
  esac
  echo "=== $(date '+%F %T') end $step (exit $rc)" | tee -a "$log"
  return $rc
}

run_lane () {
  for s in $1; do
    run_step "$s" || { echo "step $s returned an error; retrying its failed units once (finished units are skipped)";
      EXTRA="--retry_failed" run_step "$s" || echo "step $s failed twice; see $OUT_ROOT/logs/part5_$s.log"; }
  done
  run_step tables
}

case "${1:-}" in
  smoke)
    log="$OUT_ROOT/logs/part5_smoke.log"
    {
      $PY --datasets TON-IoT --quick
      $PY --datasets TON-IoT --quick --fit_scope all --baselines LUNAR,KNN
      python build_tables_v6_part5.py --results_dir "${RES}_quick"
    } 2>&1 | tee "$log"
    echo "smoke log: $log"
    echo "every exp13 call must end with '[exp13] all requested units finished.' and the"
    echo "'cross-check vs exp11_model_variants.run_groups' lines must read 'max|diff| = 0.00e+00 ... IDENTICAL'"
    exit 0 ;;
  plan)
    $PY --plan --datasets TON-IoT,Edge-IIoT,CICIoT2023
    $PY --plan --datasets TON-IoT --fit_scope all --split_seeds 42 --seeds 0,1 --baselines LUNAR,KNN --crosscheck
    $PY --plan --datasets CICIDS2017 --baselines LUNAR,KNN $CICIDS_CSV
    $PY --plan --datasets CICIDS2017 --baselines AE $CICIDS_CSV
    exit 0 ;;
  start)
    for l in A B; do
      eval lane=\$LANE_$l
      [ -z "$lane" ] && continue
      pf="$OUT_ROOT/logs/part5_lane$l.pid"
      if [ -f "$pf" ] && kill -0 "$(cat "$pf")" 2>/dev/null; then echo "lane $l already running (pid $(cat "$pf"))"; continue; fi
      nohup setsid bash "$0" _lane "$lane" > "$OUT_ROOT/logs/part5_lane$l.log" 2>&1 &
      echo $! > "$pf"
      echo "lane $l ($lane): pid $(cat "$pf")"
    done
    echo "follow: tail -f $OUT_ROOT/logs/part5_lane{A,B}.log ; re-run 'bash run_v6_part5.sh start' to resume"
    exit 0 ;;
  _lane)
    run_lane "$2"; exit 0 ;;
  step)
    run_step "$2"; exit $? ;;
  tables)
    run_step tables; echo "tables: $RES/tables_v6_part5.tex  summary: $RES/summary_v6_part5.txt"; exit 0 ;;
  status)
    for f in "$RES"/mondrian_confirm_per_run*_done.jsonl; do
      [ -f "$f" ] && echo "$(basename "$f"): $(grep -c '"status": "ok"' "$f") units done, $(grep -c '"status": "failed"' "$f") failed"
    done
    for l in A B; do
      pf="$OUT_ROOT/logs/part5_lane$l.pid"
      [ -f "$pf" ] && { p=$(cat "$pf"); if kill -0 "$p" 2>/dev/null; then echo "lane $l running (pid $p)"; else echo "lane $l not running"; fi; }
    done
    tail -n 4 "$OUT_ROOT"/logs/part5_*.log 2>/dev/null | tail -n 40
    exit 0 ;;
  stop)
    for l in A B; do
      pf="$OUT_ROOT/logs/part5_lane$l.pid"
      [ -f "$pf" ] && { p=$(cat "$pf"); kill -TERM -- "-$p" 2>/dev/null || { pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; };
                        echo "stopped lane $l ($p)"; rm -f "$pf"; }
    done
    exit 0 ;;
  *)
    sed -n '2,30p' "$0"; exit 1 ;;
esac
