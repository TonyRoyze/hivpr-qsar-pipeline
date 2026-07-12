#!/usr/bin/env bash
# =============================================================================
# HIVPR Drug Discovery Pipeline
# =============================================================================
#
# Usage:
#   ./run_pipeline.sh [--from N] [--to N] [--only N] [--featuresubset NAME] [--featuremode MODE] [--clean]
#
# Steps:
#   1  parse       src/parse_data.py
#   2  split       src/split_data.py
#   3  featurize   src/featurize_50.py  (train + test separately)
#   4  profile     src/profile_data.py  (train only)
#   5  plots       src/plot_split_distributions.py  (train only)
#   6  cluster     src/cluster_data.py  (train only)
#   7  eda-set1    src/eda_set1_clusters.py  (train-derived clusters)
#   8  eda-set2-3  src/eda_set2_set3_clusters.py  (train-derived clusters)
#   9  modeling    marimo notebooks for training, tuning, testing, ensembling, evaluation
#   # ── add more steps below ─────────────────────────────────────────────────
#
# Examples:
#   ./run_pipeline.sh                  # all steps
#   ./run_pipeline.sh --only 1         # parse only
#   ./run_pipeline.sh --only 2         # train/test split only
#   ./run_pipeline.sh --only 3         # featurize train + test only
#   ./run_pipeline.sh --only 4         # train profiling only
#   ./run_pipeline.sh --only 5         # train split-distribution plots only
#   ./run_pipeline.sh --only 6         # train clustering only
#   ./run_pipeline.sh --only 7         # Set 1 cluster EDA only
#   ./run_pipeline.sh --only 8         # Set 2 + Set 3 cluster EDA only
#   ./run_pipeline.sh --only 9         # advanced modeling notebooks only
#   ./run_pipeline.sh --only 9 --featuremode combined   # all cluster_label groups together
#   ./run_pipeline.sh --only 9 --featuremode separate   # one run per cluster_label
#   ./run_pipeline.sh --only 9 --featuremode both       # combined run plus per-cluster runs
#   ./run_pipeline.sh --only 9 --featuresubset all       # all descriptor features
#   ./run_pipeline.sh --only 9 --featuresubset all --featuremode separate
#   ./run_pipeline.sh --clean          # remove generated outputs
#   ./run_pipeline.sh --clean --processed  # also remove data/processed CSVs
#   ./run_pipeline.sh --from 1 --to 3  # parse + split + featurize
#   ./run_pipeline.sh --from 3 --to 8  # featurize + train EDA + cluster EDA
# =============================================================================

set -euo pipefail

PYTHON=/Users/vidura/.python-global/.venv/bin/python

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"
NOTEBOOKS="$SCRIPT_DIR/notebooks"

FROM_STEP=1
TO_STEP=9      # bump this as you add more steps
CLEAN=0
CLEAN_PROCESSED=0
FEATURE_SUBSET=property_clusters
FEATURE_MODE=combined

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM_STEP="$2"; shift 2 ;;
    --to)   TO_STEP="$2";   shift 2 ;;
    --only) FROM_STEP="$2"; TO_STEP="$2"; shift 2 ;;
    --featuresubset) FEATURE_SUBSET="$2"; shift 2 ;;
    --featuremode) FEATURE_MODE="$2"; shift 2 ;;
    --clean) CLEAN=1; shift ;;
    --processed) CLEAN_PROCESSED=1; shift ;;
    --help|-h) sed -n '3,41p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown flag: $1  (use --help)"; exit 1 ;;
  esac
done

if [[ "$CLEAN_PROCESSED" -eq 1 && "$CLEAN" -ne 1 ]]; then
  echo "--processed can only be used together with --clean"
  exit 1
fi

if [[ "$CLEAN" -eq 1 ]]; then
  if [[ "$CLEAN_PROCESSED" -eq 1 ]]; then
    "$PYTHON" "$SRC/clean_outputs.py" --yes --processed
  else
    "$PYTHON" "$SRC/clean_outputs.py" --yes
  fi
  exit 0
fi

banner() {
  local w=60
  printf "\n%s\n  STEP %s — %s\n%s\n" \
    "$(printf '=%.0s' $(seq 1 $w))" "$1" "$2" "$(printf '=%.0s' $(seq 1 $w))"
}
should_run() { [[ "$1" -ge "$FROM_STEP" && "$1" -le "$TO_STEP" ]]; }

echo "Pipeline : steps $FROM_STEP → $TO_STEP"
echo "Python   : $PYTHON"
echo "Features : $FEATURE_SUBSET"
echo "Mode     : $FEATURE_MODE"

# =============================================================================
# STEP 1 — PARSE
# =============================================================================
if should_run 1; then
  banner 1 "Parse ISM files  →  parsed.csv"
  "$PYTHON" "$SRC/parse_data.py"
fi

# =============================================================================
# STEP 2 — TRAIN/TEST SPLIT
# =============================================================================
if should_run 2; then
  banner 2 "Train/test split  →  parsed_train.csv + parsed_test.csv"
  "$PYTHON" "$SRC/split_data.py"
fi

# =============================================================================
# STEP 3 — FEATURIZE
# =============================================================================
if should_run 3; then
  banner 3 "Extract features  →  features_50_train.csv + features_50_test.csv"
  "$PYTHON" "$SRC/featurize_50.py" \
    --in "$SCRIPT_DIR/data/processed/parsed_train.csv" \
    --out "$SCRIPT_DIR/data/processed/features_50_train.csv"
  "$PYTHON" "$SRC/featurize_50.py" \
    --in "$SCRIPT_DIR/data/processed/parsed_test.csv" \
    --out "$SCRIPT_DIR/data/processed/features_50_test.csv"
fi

# =============================================================================
# STEP 4 — DATA PROFILING
# =============================================================================
if should_run 4; then
  banner 4 "Train data profiling  →  reports/data_profile"
  "$PYTHON" "$SRC/profile_data.py" \
    --input "$SCRIPT_DIR/data/processed/features_50_train.csv"
fi

# =============================================================================
# STEP 5 — SPLIT DISTRIBUTION PLOTS
# =============================================================================
if should_run 5; then
  banner 5 "Train split-distribution plots  →  plots/split_distributions_train"
  "$PYTHON" "$SRC/plot_split_distributions.py" \
    --input "$SCRIPT_DIR/data/processed/features_50_train.csv" \
    --out-dir "$SCRIPT_DIR/plots/split_distributions_train" \
    --kind both
fi

# =============================================================================
# STEP 6 — CLUSTERING
# =============================================================================
if should_run 6; then
  banner 6 "Train descriptor clustering  →  reports/clustering + plots/clustering"
  "$PYTHON" "$SRC/cluster_data.py" \
    --input "$SCRIPT_DIR/data/processed/features_50_train.csv"
fi

# =============================================================================
# STEP 7 — SET 1 CLUSTER EDA
# =============================================================================
if should_run 7; then
  banner 7 "Set 1 train cluster EDA  →  reports/eda_set1 + plots/eda_set1"
  "$PYTHON" "$SRC/eda_set1_clusters.py"
fi

# =============================================================================
# STEP 8 — SET 2 + SET 3 CLUSTER EDA
# =============================================================================
if should_run 8; then
  banner 8 "Set 2 + Set 3 train cluster EDA  →  reports/eda_set2, reports/eda_set3"
  "$PYTHON" "$SRC/eda_set2_set3_clusters.py"
fi

# =============================================================================
# STEP 9 — ADVANCED MODELING
# =============================================================================
if should_run 9; then
  CLUSTER_LABELS=()
  case "$FEATURE_MODE" in
    combined)
      FEATURE_SUBSETS=("$FEATURE_SUBSET")
      CLUSTER_LABELS=("__combined__")
      ;;
    separate)
      FEATURE_SUBSETS=("$FEATURE_SUBSET")
      while IFS= read -r label; do
        CLUSTER_LABELS+=("$label")
      done < <("$PYTHON" - "$SCRIPT_DIR" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from modeling_utils import available_cluster_labels
for label in available_cluster_labels():
    print(label)
PY
)
      ;;
    both)
      FEATURE_SUBSETS=("$FEATURE_SUBSET")
      CLUSTER_LABELS=("__combined__")
      while IFS= read -r label; do
        CLUSTER_LABELS+=("$label")
      done < <("$PYTHON" - "$SCRIPT_DIR" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from modeling_utils import available_cluster_labels
for label in available_cluster_labels():
    print(label)
PY
)
      ;;
    *)
      echo "Unknown feature mode: $FEATURE_MODE  (use combined, separate, or both)"
      exit 1
      ;;
  esac

  echo "Modeling subsets: ${FEATURE_SUBSETS[*]}"
  for subset in "${FEATURE_SUBSETS[@]}"; do
    for cluster_label in "${CLUSTER_LABELS[@]}"; do
      NOTEBOOK_ARGS=(--featuresubset "$subset")
      cluster_text="combined"
      if [[ "$cluster_label" != "__combined__" ]]; then
        NOTEBOOK_ARGS+=(--clusterlabel "$cluster_label")
        cluster_text="$cluster_label"
      fi

      banner 9 "Advanced modeling feature subset: $subset | cluster_label: $cluster_text"
      "$PYTHON" "$NOTEBOOKS/model_training.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_tuning.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_testing.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_ensemble_voting.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_ensemble_stacking.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_ensemble_blending.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_evaluation.py" "${NOTEBOOK_ARGS[@]}"
      "$PYTHON" "$NOTEBOOKS/model_feature_importance.py" "${NOTEBOOK_ARGS[@]}"
    done
  done
fi

echo ""
echo "Done."
