#!/usr/bin/env bash
# Daily routine: refresh public programs -> merge -> run our LNS for N hours -> submit if better.
#   ./scripts/daily.sh            # refresh + merge + submit (no search)
#   ./scripts/daily.sh 6          # ... plus 6 hours of LNS sweeps before submitting
# Public sources are listed in scripts/public_sources.txt ("kernel <ref>" or "dataset <ref>").
# Only their OUTPUT files (CSVs) are used; their code is never run.
# Works on Ubuntu (bash) and Windows 11 (Git Bash / MSYS2): the venv layout and python name are detected.
set -uo pipefail
cd "$(dirname "$0")/.."

# --- environment detection
if   [[ -x .venv/bin/python ]];         then PY=.venv/bin/python              # Linux / macOS venv
elif [[ -x .venv/Scripts/python.exe ]]; then PY=.venv/Scripts/python.exe      # Windows venv
elif command -v python3 >/dev/null;     then PY=python3; echo "warn: no .venv found, using $(command -v python3)"
else PY=python; echo "warn: no .venv found, using $(command -v python)"; fi
KG="$PY -m kaggle"

# Kaggle credentials: export KEY=VALUE pairs from kaggle/.env and santa-2026/.env (CRLF-safe; existing vars win)
for envf in ../.env .env; do
  [[ -f "$envf" ]] || continue
  while IFS='=' read -r k v || [[ -n "$k" ]]; do   # || ...: keep a last line with no trailing newline
    k="${k%$'\r'}"; v="${v%$'\r'}"; k="${k#export }"
    [[ -z "$k" || "$k" == \#* ]] && continue
    [[ -z "${!k:-}" ]] && export "$k=${v//\"/}"
  done < "$envf"
done

TIMEOUT=""; command -v timeout >/dev/null && TIMEOUT="timeout 300"
HOURS=${1:-0}

echo "== environment"
$PY src/osenv.py || exit 1

echo "== refresh public sources"
while read -r kind ref; do
  [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
  out="data/pub/$(basename "$ref")"; mkdir -p "$out"
  if [[ "$kind" == kernel ]]; then $TIMEOUT $KG kernels output "$ref" -p "$out" >/dev/null 2>&1
  else $TIMEOUT $KG datasets download "$ref" -p "$out" --unzip -q >/dev/null 2>&1; fi
  echo "  $ref -> $?"
done < <(tr -d '\r' < scripts/public_sources.txt)

echo "== merge"
mkdir -p data/pub
$PY src/merge_csv.py data/pub

if [[ "$HOURS" != 0 ]] && ! $PY -c "import sys; sys.path.insert(0, 'src'); import osenv; osenv.binary('lns')"; then
  echo "!! could not build the lns binary; skipping the search phase"; HOURS=0
fi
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
