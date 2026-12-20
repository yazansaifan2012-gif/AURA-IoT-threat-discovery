#!/usr/bin/env bash
# AURA v6 -- one-time setup on the Linux lab server.
#   bash setup_server.sh            (run from the folder that holds the kit files)
#
# 1. puts the released AURA code and the v6 kit together in one project folder
# 2. builds a clean data folder of symlinks to EXACTLY the files the paper used
#    (the release loader reads every *.csv in a dataset folder, so the raw dataset
#    folders must not be used directly)
# 3. checks file sizes against DATASET_FILES.md and the Python packages
# Nothing is deleted or copied over existing files. Safe to run again.
set -u

KIT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE="${BASE:-$HOME/Yazan/AURA}"
PROJ="${PROJ:-$BASE/aura_v6}"                 # project root (release + kit)
SRC_DATA="${SRC_DATA:-$HOME/Yazan/datasets}"  # raw datasets already on the server
DATA="${DATA:-$BASE/data}"                    # clean data root used by every script
REPO="https://github.com/yazansaifan2012-gif/AURA-IoT-threat-discovery.git"

ok()   { echo "  [ok]      $*"; }
miss() { echo "  [MISSING] $*"; MISSING=$((MISSING+1)); }
MISSING=0

echo "== 1. project folder: $PROJ"
mkdir -p "$BASE"
if [ ! -f "$PROJ/exp7_aura_v5.py" ]; then
  if command -v git >/dev/null 2>&1 && git clone -q "$REPO" "$PROJ"; then
    ok "release cloned from GitHub"
  else
    miss "could not clone $REPO -- copy the release folder (exp7_aura_v5.py, aura_v5_core.py, src/ ...) to $PROJ by hand"
  fi
else
  ok "release already present"
fi
if [ -d "$PROJ" ]; then
  for f in "$KIT_DIR"/*.py "$KIT_DIR"/*.sh "$KIT_DIR"/*.txt "$KIT_DIR"/*.md; do
    [ -e "$f" ] || continue
    b="$(basename "$f")"
    [ "$b" = "README.md" ] && continue          # keep the release README
    cp -p "$f" "$PROJ/$b"
  done
  [ -d "$KIT_DIR/paper_fragments" ] && cp -rp "$KIT_DIR/paper_fragments" "$PROJ/"
  ok "kit files copied into the project"
fi

echo "== 2. clean data folder: $DATA"
mkdir -p "$DATA"/{TON-IoT,Edge-IIoT,CICIOT2023,CICI20,CICIDS2017_days}

# link_one <target dir> <link name> <expected bytes or 0> <find -iname patterns...>
link_one () {
  local dir="$1" name="$2" size="$3"; shift 3
  if [ -e "$dir/$name" ]; then ok "$dir/$name (already there)"; check_size "$dir/$name" "$size"; return; fi
  local hit=""
  for pat in "$@"; do
    hit="$(find -L "$SRC_DATA" -type f -iname "$pat" 2>/dev/null | head -1)"
    [ -n "$hit" ] && break
  done
  if [ -n "$hit" ]; then
    ln -s "$hit" "$dir/$name" && ok "$dir/$name -> $hit"; check_size "$dir/$name" "$size"
  else
    miss "$dir/$name  (searched $SRC_DATA for: $*)"
  fi
}
check_size () {
  local f="$1" want="$2"; [ "$want" = "0" ] && return
  local got; got="$(stat -L -c %s "$f" 2>/dev/null || echo 0)"
  if [ "$got" != "$want" ]; then
    echo "            WARNING size $got bytes, paper file has $want -- not the same file; results will differ"
  fi
}

link_one "$DATA/TON-IoT"   TON_IoT.csv               29902775 "Train_Test_Network.csv" "TON_IoT.csv"
link_one "$DATA/Edge-IIoT" ML-EdgeIIoT-dataset.csv   82184390 "ML-EdgeIIoT-dataset.csv"
for f in Monday-WorkingHours.pcap_ISCX.csv Tuesday-WorkingHours.pcap_ISCX.csv \
         Wednesday-workingHours.pcap_ISCX.csv \
         Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv \
         Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv \
         Friday-WorkingHours-Morning.pcap_ISCX.csv \
         Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv \
         Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv; do
  # MachineLearningCVE copies only (TrafficLabelling files have the same names but extra columns)
  if [ ! -e "$DATA/CICIDS2017_days/$f" ]; then
    hit="$(find -L "$SRC_DATA" -type f -iname "$f" 2>/dev/null | grep -i "MachineLearning" | head -1)"
    [ -z "$hit" ] && hit="$(find -L "$SRC_DATA" -type f -iname "$f" 2>/dev/null | grep -vi "TrafficLabel" | head -1)"
    if [ -n "$hit" ]; then ln -s "$hit" "$DATA/CICIDS2017_days/$f" && ok "CICIDS2017_days/$f"; else miss "CICIDS2017_days/$f"; fi
  else ok "CICIDS2017_days/$f (already there)"; fi
done
# the two files that exist only on the A5500 workstation (C:\Users\research.user1\AURA_CTD\AURA_CTD\data)
link_one "$DATA/CICIOT2023" ciciot2023.csv          23534013  "ciciot2023.csv"
link_one "$DATA/CICI20"     cicids2017_cleaned.csv  717247573 "cicids2017_cleaned.csv"
# extra data for part 4 (optional)
[ -d "$SRC_DATA/IoT23" ] && [ ! -e "$DATA/IoT23" ] && ln -s "$SRC_DATA/IoT23" "$DATA/IoT23" && ok "IoT23 linked (part 4)"
if [ -d "$DATA/NF-v2" ] || find -L "$SRC_DATA" -maxdepth 3 -iname "NF-ToN-IoT-v2*.csv*" 2>/dev/null | grep -q .; then
  ok "NF-v2 files found (part 4)"
else
  echo "  [optional] NF-ToN-IoT-v2 / NF-BoT-IoT-v2 not on the server: copy D:\\Master\\Datasets\\NF-v2 to $DATA/NF-v2 for part 4"
fi

echo "== 3. Python packages (conda env: ${CONDA_DEFAULT_ENV:-none})"
python - <<'PY'
import importlib.util
need = ["numpy","pandas","scipy","sklearn","torch","pyod","joblib"]
opt  = ["deepod","river"]
bad = [m for m in need if importlib.util.find_spec(m) is None]
o   = [m for m in opt  if importlib.util.find_spec(m) is None]
print("  required missing:", bad or "none")
print("  optional missing:", o or "none", "(deepod -> DIF, river -> HS-Trees; skipped if absent)")
if bad or o:
    names = {"sklearn": "scikit-learn"}
    print("  install (no sudo needed):  pip install --user " + " ".join(names.get(m, m) for m in bad + o))
try:
    import torch; print("  torch", torch.__version__, "cuda:", torch.cuda.is_available())
except Exception as e:
    print("  torch import failed:", e)
PY

echo
if [ "$MISSING" -gt 0 ]; then
  echo "== $MISSING item(s) missing. Typical fix: copy from the A5500 workstation data folder:"
  echo "     data\\CICIOT2023\\ciciot2023.csv      -> $DATA/CICIOT2023/"
  echo "     data\\CICI20\\cicids2017_cleaned.csv  -> $DATA/CICI20/"
  echo "   (WinSCP drag-and-drop into those folders)"
  echo "   Then run this script again."
else
  echo "== everything found."
fi
echo
echo "Next:"
echo "  cd $PROJ"
echo "  export DATA_ROOT=$DATA OUT_ROOT=$BASE/runs"
echo "  bash run_v6_part3.sh smoke     # ~5 min, must finish without errors"
echo "  bash run_v6_part1.sh check && bash run_v6_part1.sh dryrun"
echo "  bash run_v6_part2.sh dryrun ; bash run_v6_part4.sh smoke"
