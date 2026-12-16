#!/usr/bin/env bash
# Daily routine: refresh public programs -> merge -> run our LNS for N hours -> submit if better.
#   ./scripts/daily.sh            # refresh + merge + submit (no search)
#   ./scripts/daily.sh 6          # ... plus 6 hours of LNS sweeps before submitting
# Public sources are listed in scripts/public_sources.txt ("kernel <ref>" or "dataset <ref>").
# Only their OUTPUT files (CSVs) are used; their code is never run.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
KG=.venv/Scripts/kaggle
HOURS=${1:-0}

echo "== refresh public sources"
while read -r kind ref; do
  [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
  out="data/pub/$(basename "$ref")"; mkdir -p "$out"
  if [[ "$kind" == kernel ]]; then timeout 300 $KG kernels output "$ref" -p "$out" >/dev/null 2>&1
  else timeout 300 $KG datasets download "$ref" -p "$out" --unzip -q >/dev/null 2>&1; fi
  echo "  $ref -> $?"
done < scripts/public_sources.txt

echo "== merge"
$PY src/merge_csv.py $(find data/pub -name "*.csv")

if [[ "$HOURS" != 0 ]]; then
  echo "== LNS for $HOURS h"
  end=$(( $(date +%s) + HOURS * 3600 ))
  seed=$(date +%s)
  while (( $(date +%s) < end )); do
    $PY src/lnsrun.py --secs 20 --seed $seed | tail -3
    seed=$((seed + 1))
  done
fi

echo "== submit (only uploads if better than the last submission)"
$PY src/submit.py --go -m "daily $(date +%F)"
