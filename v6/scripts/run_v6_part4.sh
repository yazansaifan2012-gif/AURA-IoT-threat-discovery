#!/usr/bin/env bash
# =====================================================================================
# run_v6_part4.sh  --  AURA v6, part 4: security experiments (exp12_security.py)
#
# Run from the PROJECT ROOT (the folder holding exp7_aura_v5.py, aura_v5_core.py and src/),
# after copying into it: exp8_common.py, exp12_datasets.py, exp12_security.py,
# build_tables_v6_security.py and this script.
#
#   bash run_v6_part4.sh smoke           # ~6-8 minute installation check, foreground (aura_v6_quick)
#   bash run_v6_part4.sh start           # everything, two background lanes (nohup), priority order
#   bash run_v6_part4.sh status          # progress per step (done groups) and the last log lines
#   bash run_v6_part4.sh tables          # LaTeX tables S1-S6 from what is finished so far
#   bash run_v6_part4.sh stop            # stops the two lanes started by 'start'
#   bash run_v6_part4.sh step extra_nfton   # one step in the foreground
#   LANE_A="extra_nfton alarms" LANE_B="contam" bash run_v6_part4.sh start   # only some steps
#
# Resume-safe: every (setting, seed, group) is appended and fsynced when it finishes and logged in
# <csv>_done.tsv; run the same command again after a crash or reboot and finished groups are skipped.
# Logs: $OUT_ROOT/logs/part4_<step>.log ; results: $OUT_ROOT/aura_v6/security_*_per_seed.csv
# =====================================================================================
set -u

DATA_ROOT="${DATA_ROOT:-$HOME/Yazan/datasets}"     # TON-IoT/, Edge-IIoT/, CICIOT2023/, CICIDS2017_days/
NF_ROOT="${NF_ROOT:-$DATA_ROOT/NF-v2}"              # NF-ToN-IoT-v2*.csv, NF-BoT-IoT-v2*.csv (any sub-folder)
IOT23_ROOT="${IOT23_ROOT:-$DATA_ROOT/IoT23}"        # IoT-23 capture folders with bro/conn.log.labeled
DAYS_TS="${DAYS_TS:-}"                             # optional: TrafficLabelling per-day CSVs (with Timestamp) for per-hour counts
OUT_ROOT="${OUT_ROOT:-$HOME/Yazan/aura_runs}"
CONDA_ENV="${CONDA_ENV:-ai_lab}"
THREADS="${THREADS:-8}"
SEEDS="${SEEDS:-0-4}"
LANE_A="${LANE_A:-extra_nfton alarms extra_more}"   # mostly new data + the day-ordered protocol
LANE_B="${LANE_B:-contam evasion orient jw}"         # the three small release datasets

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then source "$HOME/anaconda3/etc/profile.d/conda.sh"
else eval "$(conda shell.bash hook 2>/dev/null)"; fi
set +u; conda activate "$CONDA_ENV" 2>/dev/null || { echo "cannot activate conda env $CONDA_ENV"; exit 1; }
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_ROOT/logs"

for f in exp7_aura_v5.py aura_v5_core.py exp2_family_holdout.py exp3_temporal_cicids2017.py exp8_common.py \
         exp12_datasets.py exp12_security.py build_tables_v6_security.py src/threat_discovery.py; do
  [ -f "$f" ] || { echo "missing $f: run this script from the project root after copying the bundle files"; exit 1; }
done

PY="python exp12_security.py --data_root $DATA_ROOT --out_root $OUT_ROOT --threads $THREADS --nf_root $NF_ROOT --iot23_root $IOT23_ROOT"
RES="$OUT_ROOT/aura_v6"

have_nf ()    { ls "$NF_ROOT" >/dev/null 2>&1 && find "$NF_ROOT" -iname "NF-$1-v2*.csv*" | grep -q . ; }
have_iot23 () { find "$IOT23_ROOT" -name "*conn.log.labeled*" 2>/dev/null | grep -q . ; }

run_step () {
  local step="$1"
  local log="$OUT_ROOT/logs/part4_${step}.log"
  local rc=0
  echo "=== $(date '+%F %T') start $step" | tee -a "$log"
  case "$step" in
    extra_nfton)   # R2-7 + R2-2: fifth dataset (random + host-disjoint) and TON-IoT host-disjoint
      if have_nf ToN-IoT; then $PY standard_extra --datasets NF-ToN-IoT-v2 --splits random,host --seeds $SEEDS --crosscheck >> "$log" 2>&1 || rc=$?
      else echo "NF-ToN-IoT-v2 not found under $NF_ROOT -- skipped" | tee -a "$log"; fi
      $PY standard_extra --datasets TON-IoT --splits host --seeds $SEEDS >> "$log" 2>&1 || rc=$? ;;
    extra_more)    # the other new datasets and Edge-IIoT host-disjoint
      if have_nf BoT-IoT; then $PY standard_extra --datasets NF-BoT-IoT-v2 --splits random,host --seeds $SEEDS >> "$log" 2>&1 || rc=$?; fi
      if have_iot23; then $PY standard_extra --datasets IoT-23 --splits random,host,time --seeds $SEEDS >> "$log" 2>&1 || rc=$?
      else echo "IoT-23 not found under $IOT23_ROOT -- skipped" | tee -a "$log"; fi
      $PY standard_extra --datasets Edge-IIoT --splits host --seeds $SEEDS >> "$log" 2>&1 || rc=$? ;;
    contam)   $PY contamination --datasets TON-IoT,Edge-IIoT,CICIoT2023 --seeds $SEEDS --crosscheck >> "$log" 2>&1 || rc=$? ;;
    evasion)  $PY evasion       --datasets TON-IoT,Edge-IIoT,CICIoT2023 --seeds $SEEDS --targets nn,centroid >> "$log" 2>&1 || rc=$? ;;
    orient)   $PY orientation   --datasets TON-IoT,Edge-IIoT,CICIoT2023 --seeds $SEEDS --crosscheck >> "$log" 2>&1 || rc=$? ;;
    jw)       $PY jweights      --datasets TON-IoT,Edge-IIoT,CICIoT2023 --seeds $SEEDS --crosscheck >> "$log" 2>&1 || rc=$? ;;
    alarms)   $PY alarms_per_day --seeds $SEEDS >> "$log" 2>&1 || rc=$?
              if [ -n "$DAYS_TS" ]; then
                $PY alarms_per_day --seeds $SEEDS --temporal_path "$DAYS_TS" --tag _ts >> "$log" 2>&1 || rc=$?
              fi ;;
    tables)   python build_tables_v6_security.py --results_dir "$RES" >> "$log" 2>&1 || rc=$?
              python build_tables_v6_security.py --results_dir "$RES" --target nn --feat_set all --suffix _allfeat >> "$log" 2>&1
              python build_tables_v6_security.py --results_dir "$RES" --target centroid --feat_set attacker --suffix _centroid >> "$log" 2>&1
              [ -n "$DAYS_TS" ] && python build_tables_v6_security.py --results_dir "$RES" --tag _ts >> "$log" 2>&1 ;;
    *) echo "unknown step $step" | tee -a "$log"; return 1 ;;
  esac
  echo "=== $(date '+%F %T') end $step (exit $rc)" | tee -a "$log"
  return $rc
}

run_lane () {
  for s in $1; do
    run_step "$s" || { echo "step $s returned an error; retrying once (finished groups are skipped)"; run_step "$s" || \
      echo "step $s failed twice; continuing (see $OUT_ROOT/logs/part4_$s.log and $RES/exp8_failures.log)"; }
  done
  run_step tables
}

case "${1:-}" in
  smoke)
    log="$OUT_ROOT/logs/part4_smoke.log"
    {
      $PY contamination  --datasets TON-IoT --seeds 0 --quick --crosscheck --rates 0,0.05
      $PY orientation    --datasets TON-IoT --seeds 0 --quick --crosscheck --holdouts ransomware
      $PY jweights       --datasets TON-IoT --seeds 0 --quick --crosscheck
      $PY evasion        --datasets TON-IoT --seeds 0 --quick --lams 0,0.5
      $PY alarms_per_day --seeds 0 --quick --sample_frac ${SMOKE_FRAC:-0.03}
      if have_nf ToN-IoT; then $PY standard_extra --datasets NF-ToN-IoT-v2 --splits random,host --seeds 0 --quick --crosscheck
      else $PY standard_extra --datasets TON-IoT --splits host --seeds 0 --quick --crosscheck; fi
      python build_tables_v6_security.py --results_dir "${RES}_quick"
    } 2>&1 | tee "$log"
    echo "smoke log: $log  -- every command must end with '[exp12] all requested groups finished.'"
    echo "and every 'cross-check' / 'max|diff|' line must read 0.00e+00"
    exit 0 ;;
  start)
    nohup bash "$0" _lane "$LANE_A" > "$OUT_ROOT/logs/part4_laneA.log" 2>&1 &
    echo $! > "$OUT_ROOT/logs/part4_laneA.pid"
    nohup bash "$0" _lane "$LANE_B" > "$OUT_ROOT/logs/part4_laneB.log" 2>&1 &
    echo $! > "$OUT_ROOT/logs/part4_laneB.pid"
    echo "lane A ($LANE_A): pid $(cat "$OUT_ROOT/logs/part4_laneA.pid")"
    echo "lane B ($LANE_B): pid $(cat "$OUT_ROOT/logs/part4_laneB.pid")"
    echo "follow: tail -f $OUT_ROOT/logs/part4_lane{A,B}.log ; re-run 'bash run_v6_part4.sh start' to resume"
    exit 0 ;;
  _lane)
    run_lane "$2"; exit 0 ;;
  step)
    run_step "$2"; exit $? ;;
  tables)
    run_step tables; echo "tables: $RES/tables_v6_security.tex"; exit 0 ;;
  status)
    for f in "$RES"/security_*_per_seed*_done.tsv; do
      [ -f "$f" ] && echo "$(basename "$f"): $(wc -l < "$f") groups done"
    done
    for l in A B; do
      [ -f "$OUT_ROOT/logs/part4_lane$l.pid" ] && { p=$(cat "$OUT_ROOT/logs/part4_lane$l.pid");
        if kill -0 "$p" 2>/dev/null; then echo "lane $l running (pid $p)"; else echo "lane $l not running"; fi; }
    done
    tail -n 3 "$OUT_ROOT"/logs/part4_*.log 2>/dev/null | tail -n 40
    exit 0 ;;
  stop)
    for l in A B; do
      [ -f "$OUT_ROOT/logs/part4_lane$l.pid" ] && { p=$(cat "$OUT_ROOT/logs/part4_lane$l.pid"); pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo "stopped lane $l ($p)"; }
    done
    exit 0 ;;
  *)
    sed -n '2,20p' "$0"; exit 1 ;;
esac
