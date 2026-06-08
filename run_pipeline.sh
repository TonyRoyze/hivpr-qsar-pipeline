#!/usr/bin/env bash
# =============================================================================
# HIVPR Drug Discovery Pipeline
# =============================================================================
# Usage:
#   ./run_pipeline.sh [--from STEP] [--to STEP] [--only STEP]
#
# Steps:
#   1  parse      Parse ISM files → combined DataFrame
#   2  featurize  Compute ECFP4 fingerprints + physicochemical descriptors
#   3  eda        Exploratory plots (class balance, property dists, UMAP)
#   4  classify   Active vs. Decoy classification (RF, XGBoost, SVM)
#   5  regress    pIC50 regression on actives (RF, XGBoost)
#
# Examples:
#   ./run_pipeline.sh                        # run all steps 1→5
#   ./run_pipeline.sh --from 1 --to 2        # parse + featurize only
#   ./run_pipeline.sh --only 2               # featurize only
#   ./run_pipeline.sh --from 3               # eda → classify → regress
#   ./run_pipeline.sh --from 4 --to 4        # classify only
# =============================================================================

set -euo pipefail

# ── project root (directory of this script) ──────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"
DATA_RAW="$SCRIPT_DIR/data/raw"
DATA_PRO="$SCRIPT_DIR/data/processed"
RESULTS="$SCRIPT_DIR/results"

ACTIVES="$DATA_RAW/actives_nM_combined.ism"
DECOYS="$DATA_RAW/decoys_tabbed.ism"
FEATURES_CSV="$DATA_PRO/features.csv"
FP_NPY="$DATA_PRO/fingerprints.npy"

# ── defaults ──────────────────────────────────────────────────────────────────
FROM_STEP=1
TO_STEP=5

# ── argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from)   FROM_STEP="$2"; shift 2 ;;
    --to)     TO_STEP="$2";   shift 2 ;;
    --only)   FROM_STEP="$2"; TO_STEP="$2"; shift 2 ;;
    --help|-h)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "Unknown option: $1  (use --help for usage)"; exit 1 ;;
  esac
done

# ── helpers ───────────────────────────────────────────────────────────────────
banner() {
  local width=58
  printf "\n%s\n  STEP %s — %s\n%s\n" \
    "$(printf '=%.0s' $(seq 1 $width))" \
    "$1" "$2" \
    "$(printf '=%.0s' $(seq 1 $width))"
}

should_run() { [[ "$1" -ge "$FROM_STEP" && "$1" -le "$TO_STEP" ]]; }

need_file() {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: Required file not found: $1"
    echo "       Run step $2 first (--from $2 --to $2)"
    exit 1
  fi
}

mkdir -p "$DATA_PRO" \
         "$RESULTS/plots" \
         "$RESULTS/models" \
         "$RESULTS/reports"

echo "Pipeline: steps $FROM_STEP → $TO_STEP"

# =============================================================================
# STEP 1 — PARSE
# =============================================================================
if should_run 1; then
  banner 1 "Parse ISM files"

  need_file "$ACTIVES" 0
  need_file "$DECOYS"  0

  python3 - <<PYEOF
import sys
sys.path.insert(0, "$SRC")
from parse_data import load_combined
import pandas as pd

df = load_combined("$ACTIVES", "$DECOYS")
print(f"  Actives : {(df['label']==1).sum()}")
print(f"  Decoys  : {(df['label']==0).sum()}")
print(f"  Total   : {len(df)}")

out = "$DATA_PRO/parsed.csv"
df.to_csv(out, index=False)
print(f"  Saved   : {out}")
PYEOF
fi

# =============================================================================
# STEP 2 — FEATURIZE
# =============================================================================
if should_run 2; then
  banner 2 "Featurize molecules (ECFP4 + physicochemical)"

  need_file "$DATA_PRO/parsed.csv" 1

  python3 - <<PYEOF
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from featurize import featurize_dataframe, PHYSCHEM_COLS
import pandas as pd
import numpy as np

df = pd.read_csv("$DATA_PRO/parsed.csv")
df_feat, fp_matrix = featurize_dataframe(df)

# save descriptors
feat_out = "$FEATURES_CSV"
df_feat.to_csv(feat_out, index=False)
print(f"  Saved descriptors : {feat_out}")
print(f"  Columns           : {list(df_feat[PHYSCHEM_COLS].columns)}")
print(f"  Valid molecules   : {df_feat['valid_mol'].sum()}/{len(df_feat)}")

# save fingerprint matrix (binary, compressed)
fp_out = "$FP_NPY"
np.save(fp_out, fp_matrix)
print(f"  Saved fingerprints: {fp_out}  shape={fp_matrix.shape}")

# quick stats
print()
print(df_feat[PHYSCHEM_COLS].groupby(df_feat['split']).mean().round(2).to_string())
PYEOF
fi

# =============================================================================
# STEP 3 — EDA
# =============================================================================
if should_run 3; then
  banner 3 "Exploratory Data Analysis"

  need_file "$FEATURES_CSV" 2
  need_file "$FP_NPY"       2

  python3 - <<PYEOF
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from eda import run_eda
import pandas as pd, numpy as np

df      = pd.read_csv("$FEATURES_CSV")
fp_mat  = np.load("$FP_NPY")
run_eda(df, fp_mat)
PYEOF
fi

# =============================================================================
# STEP 4 — CLASSIFY
# =============================================================================
if should_run 4; then
  banner 4 "Classification — Active vs Decoy"

  need_file "$FEATURES_CSV" 2
  need_file "$FP_NPY"       2

  python3 - <<PYEOF
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from classify import run_classification
from featurize import PHYSCHEM_COLS
import pandas as pd, numpy as np

df     = pd.read_csv("$FEATURES_CSV")
fp_mat = np.load("$FP_NPY")
cv_res = run_classification(df, fp_mat, PHYSCHEM_COLS)

out = "$RESULTS/reports/cv_classification.csv"
cv_res.to_csv(out, index=False)
print(f"\nSaved CV results: {out}")
print("\nMean CV metrics:")
print(cv_res.groupby("model").mean(numeric_only=True).round(3).to_string())
PYEOF
fi

# =============================================================================
# STEP 5 — REGRESS
# =============================================================================
if should_run 5; then
  banner 5 "QSAR Regression — pIC50"

  need_file "$FEATURES_CSV" 2
  need_file "$FP_NPY"       2

  python3 - <<PYEOF
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from regress import run_regression
import pandas as pd, numpy as np

df     = pd.read_csv("$FEATURES_CSV")
fp_mat = np.load("$FP_NPY")
reg_res = run_regression(df, fp_mat)

out = "$RESULTS/reports/regression_results.csv"
reg_res.to_csv(out, index=False)
print(f"\nSaved regression results: {out}")
PYEOF
fi

# =============================================================================
echo ""
echo "Done. Outputs:"
echo "  data/processed/parsed.csv"
echo "  data/processed/features.csv"
echo "  data/processed/fingerprints.npy"
echo "  results/plots/"
echo "  results/models/"
echo "  results/reports/"
