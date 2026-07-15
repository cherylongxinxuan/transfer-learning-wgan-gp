#!/usr/bin/env bash
# Run the full 12-script pipeline for one Expansion-1 episode (1-4) -- the
# 8 training/eval-save scripts plus the 4 compare/plot scripts that turn
# those results into comparison_table.csv + PNGs under plots/ -- so you
# don't have to manually run and babysit each step.
#
# Usage:
#   ./experiments/run_episode.sh <episode_id>
#
# To run in the background and walk away, from the repo root:
#   nohup ./experiments/run_episode.sh 1 > logs/episode_1/run_episode.out 2>&1 &
#   disown
#   # later: tail -f logs/episode_1/run_episode.out
#
# Stops immediately on the first failing step (so you don't waste hours
# training PU/RK on top of a broken pretrain/baseline). Each script's full
# stdout/stderr goes to its own logfile under logs/episode_<id>/; the
# terminal only shows concise start/OK/FAILED lines per step.
#
# Does NOT run episode 0 (the original study) -- this script is specifically
# for the 4 new episodes.

set -euo pipefail

EPISODE_ID="${1:-}"

if [[ -z "$EPISODE_ID" ]]; then
    echo "Usage: $0 <episode_id>   (episode_id must be 1, 2, 3, or 4)" >&2
    exit 1
fi

if ! [[ "$EPISODE_ID" =~ ^[0-9]+$ ]] || [[ "$EPISODE_ID" -eq 0 ]]; then
    echo "episode_id must be a positive integer (1-4). Episode 0 is the" >&2
    echo "original study and already has results -- this script is only" >&2
    echo "for the 4 new episodes." >&2
    exit 1
fi

export EPISODE_ID

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

LOG_DIR="logs/episode_${EPISODE_ID}"
mkdir -p "$LOG_DIR"

PYTHON_BIN="python"
if [[ -x ".venv/bin/python3" ]]; then
    PYTHON_BIN=".venv/bin/python3"
fi

run_step() {
    local script="$1"
    local name
    name="$(basename "$script" .py)"
    local logfile="$LOG_DIR/${name}.log"
    local start_ts
    start_ts="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "=== [$start_ts] START  $script  (EPISODE_ID=$EPISODE_ID) ==="
    if "$PYTHON_BIN" "experiments/$script" > "$logfile" 2>&1; then
        echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] OK     $script  (log: $logfile) ==="
    else
        echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] FAILED $script  -- see $logfile ===" >&2
        echo "" >&2
        echo "--- last 30 lines of $logfile ---" >&2
        tail -n 30 "$logfile" >&2
        exit 1
    fi
}

echo "############################################################"
echo "# Episode $EPISODE_ID pipeline starting. Logs -> $LOG_DIR/"
echo "############################################################"

echo "--- downloading episode $EPISODE_ID price data ---"
"$PYTHON_BIN" experiments/00_prepare_data.py --episode "$EPISODE_ID" \
    > "$LOG_DIR/00_prepare_data.log" 2>&1
echo "    done (log: $LOG_DIR/00_prepare_data.log)"

run_step 01_pretrain_source.py
run_step 02_finetune_baseline.py
run_step 04_evaluate_baseline.py
run_step 07_train_sf.py
run_step 08_train_sf_ada.py
run_step 09_compare_sf.py
run_step 14_train_pu.py
run_step 15_train_pu_ada.py
run_step 16_compare_pu.py
run_step 21_train_rk.py
run_step 22_train_rk_ada.py
run_step 23_compare_rk.py

echo "############################################################"
echo "# Episode $EPISODE_ID pipeline COMPLETE. All logs in $LOG_DIR/"
echo "############################################################"
