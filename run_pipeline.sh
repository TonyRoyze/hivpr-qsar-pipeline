#!/usr/bin/env bash
# =============================================================================
# HIVPR Drug Discovery Pipeline
# =============================================================================
#
# Usage:
#   ./run_pipeline.sh [--from N] [--to N] [--only N]
#
# Steps:
#   1  parse       src/parse_data.py
#   2  featurize   src/featurize_50.py
#   # ── add your steps below ─────────────────────────────────────────────────
#
# Examples:
#   ./run_pipeline.sh                  # all steps
#   ./run_pipeline.sh --only 1        # parse only
#   ./run_pipeline.sh --only 2        # featurize only
#   ./run_pipeline.sh --from 1 --to 2 # parse + featurize
# =============================================================================

set -euo pipefail

PYTHON=/Users/viduragunawardana/miniforge3/envs/octaveenv/bin/python3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"

FROM_STEP=1
TO_STEP=2      # ← bump this as you add more steps

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM_STEP="$2"; shift 2 ;;
    --to)   TO_STEP="$2";   shift 2 ;;
    --only) FROM_STEP="$2"; TO_STEP="$2"; shift 2 ;;
    --help|-h) sed -n '3,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown flag: $1  (use --help)"; exit 1 ;;
  esac
done

banner() {
  local w=60
  printf "\n%s\n  STEP %s — %s\n%s\n" \
    "$(printf '=%.0s' $(seq 1 $w))" "$1" "$2" "$(printf '=%.0s' $(seq 1 $w))"
}
should_run() { [[ "$1" -ge "$FROM_STEP" && "$1" -le "$TO_STEP" ]]; }

echo "Pipeline : steps $FROM_STEP → $TO_STEP"
echo "Python   : $PYTHON"

# =============================================================================
# STEP 1 — PARSE
# =============================================================================
if should_run 1; then
  banner 1 "Parse ISM files  →  parsed.csv"
  "$PYTHON" "$SRC/parse_data.py"
fi

# =============================================================================
# STEP 2 — FEATURIZE
# =============================================================================
if should_run 2; then
  banner 2 "Extract features  →  features_50.csv"
  "$PYTHON" "$SRC/featurize_50.py"
fi

# =============================================================================
# STEP 3 — (your step)
# =============================================================================
# if should_run 3; then
#   banner 3 "Your step name  →  your_output.csv"
#   "$PYTHON" "$SRC/your_script.py"
# fi

# =============================================================================
# STEP 4 — (your step)
# =============================================================================
# if should_run 4; then
#   banner 4 "Your step name"
#   "$PYTHON" "$SRC/your_script.py"
# fi

echo ""
echo "Done."
