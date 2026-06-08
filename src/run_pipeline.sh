#!/usr/bin/env bash
# =============================================================================
# HIVPR Drug Discovery Pipeline
# =============================================================================
# Usage:
#   ./run_pipeline.sh [OPTIONS]
#
# Step flags:
#   --from  N   start at step N  (default: 1)
#   --to    N   stop  at step N  (default: 5)
#   --only  N   run only step N
#
# Feature flags (step 2):
#   --mordred   also compute Mordred 2D descriptors (~2h for 37k mols)
#
# Steps:
#   1  parse      Parse ISM files → parsed.csv
#   2  featurize  Extract ALL features → features.csv + fp_*.npy
#   3  eda        Exploratory plots
#   4  classify   Active vs. Decoy classification
#   5  regress    pIC50 regression
#
# Examples:
#   ./run_pipeline.sh                     # all steps
#   ./run_pipeline.sh --from 1 --to 2     # parse + featurize only
#   ./run_pipeline.sh --only 2            # featurize only
#   ./run_pipeline.sh --only 2 --mordred  # featurize + mordred descriptors
#   ./run_pipeline.sh --from 3            # eda onward (features already done)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"
DATA_RAW="$SCRIPT_DIR/data/raw"
DATA_PRO="$SCRIPT_DIR/data/processed"
RESULTS="$SCRIPT_DIR/results"

ACTIVES="$DATA_RAW/actives_nM_combined.ism"
DECOYS="$DATA_RAW/decoys_tabbed.ism"

# ── defaults ──────────────────────────────────────────────────────────────────
FROM_STEP=1
TO_STEP=5
USE_MORDRED=0

# ── argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from)    FROM_STEP="$2"; shift 2 ;;
    --to)      TO_STEP="$2";   shift 2 ;;
    --only)    FROM_STEP="$2"; TO_STEP="$2"; shift 2 ;;
    --mordred) USE_MORDRED=1;  shift ;;
    --help|-h)
      sed -n '3,22p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "Unknown option: $1  (use --help)"; exit 1 ;;
  esac
done

# ── helpers ───────────────────────────────────────────────────────────────────
banner() {
  local w=60
  printf "\n%s\n  STEP %s — %s\n%s\n" \
    "$(printf '=%.0s' $(seq 1 $w))" "$1" "$2" "$(printf '=%.0s' $(seq 1 $w))"
}
should_run() { [[ "$1" -ge "$FROM_STEP" && "$1" -le "$TO_STEP" ]]; }
need_file() {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: required file missing: $1"
    echo "       Run step $2 first  (--from $2 --to $2)"
    exit 1
  fi
}

mkdir -p "$DATA_PRO" "$RESULTS/plots" "$RESULTS/models" "$RESULTS/reports"
echo "Pipeline: steps $FROM_STEP → $TO_STEP  (mordred=$USE_MORDRED)"

# =============================================================================
# STEP 1 — PARSE
# =============================================================================
if should_run 1; then
  banner 1 "Parse ISM files"
  need_file "$ACTIVES" 0
  need_file "$DECOYS"  0

  python3 - <<PYEOF
import sys; sys.path.insert(0, "$SRC")
from parse_data import load_combined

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
  banner 2 "Featurize — extract all features from SMILES"
  need_file "$DATA_PRO/parsed.csv" 1

  MORDRED_FLAG="$USE_MORDRED"

  python3 - <<PYEOF
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from featurize import featurize_dataframe, feature_summary, FP_GROUPS
import pandas as pd, numpy as np

use_mordred = bool(int("$MORDRED_FLAG"))

df     = pd.read_csv("$DATA_PRO/parsed.csv")
df_out, fp_dict = featurize_dataframe(df, use_mordred=use_mordred)

# ── save scalar descriptors ──────────────────────────────────────────────────
feat_path = "$DATA_PRO/features.csv"
df_out.to_csv(feat_path, index=False)
print(f"\n  Saved descriptors : {feat_path}")
print(f"  Shape             : {df_out.shape}")

# ── save each fingerprint group as its own .npy ──────────────────────────────
for name, arr in fp_dict.items():
    fp_path = f"$DATA_PRO/fp_{name}.npy"
    np.save(fp_path, arr)
    print(f"  Saved {name:<12}: {fp_path}  {arr.shape}")

# ── save concatenated all-FP matrix ─────────────────────────────────────────
all_fp = np.hstack(list(fp_dict.values()))
all_fp_path = "$DATA_PRO/fp_all.npy"
np.save(all_fp_path, all_fp)
print(f"\n  Saved fp_all      : {all_fp_path}  {all_fp.shape}")

feature_summary(df_out, fp_dict)
PYEOF
fi

# =============================================================================
# STEP 3 — EDA
# =============================================================================
if should_run 3; then
  banner 3 "Exploratory Data Analysis"
  need_file "$DATA_PRO/features.csv"   2
  need_file "$DATA_PRO/fp_ecfp4.npy"  2

  python3 - <<PYEOF
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from eda import run_eda
import pandas as pd, numpy as np

df     = pd.read_csv("$DATA_PRO/features.csv")
fp_mat = np.load("$DATA_PRO/fp_ecfp4.npy")
run_eda(df, fp_mat)
PYEOF
fi

# =============================================================================
# STEP 4 — CLASSIFY
# =============================================================================
if should_run 4; then
  banner 4 "Classification — Active vs. Decoy"
  need_file "$DATA_PRO/features.csv"  2
  need_file "$DATA_PRO/fp_ecfp4.npy" 2

  python3 - <<PYEOF
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from classify import run_classification
from featurize import SCALAR_COLS
import pandas as pd, numpy as np

df     = pd.read_csv("$DATA_PRO/features.csv")
fp_mat = np.load("$DATA_PRO/fp_ecfp4.npy")

cv_res = run_classification(df, fp_mat, SCALAR_COLS)
out    = "$RESULTS/reports/cv_classification.csv"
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
  need_file "$DATA_PRO/features.csv"  2
  need_file "$DATA_PRO/fp_ecfp4.npy" 2

  python3 - <<PYEOF
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "$SRC")
from regress import run_regression
import pandas as pd, numpy as np

df     = pd.read_csv("$DATA_PRO/features.csv")
fp_mat = np.load("$DATA_PRO/fp_ecfp4.npy")

reg_res = run_regression(df, fp_mat)
out     = "$RESULTS/reports/regression_results.csv"
reg_res.to_csv(out, index=False)
print(f"\nSaved: {out}")
PYEOF
fi

# =============================================================================
echo ""
echo "Done. data/processed/ contains:"
ls -lh "$DATA_PRO/" | awk '{print "  "$NF, $5}' | grep -v "^  $"
