"""
parse_data.py
=============
Step 1 — Parse ISM files into a unified CSV.

Reads:
  data/raw/actives_nM_combined.ism   (space-separated)
  data/raw/decoys_tabbed.ism         (tab-separated)

Writes:
  data/processed/parsed.csv

Run directly:
  python src/parse_data.py
"""

import re
import math
import argparse
import pandas as pd
from pathlib import Path

# ── project root (two levels up from this file) ───────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_RAW  = ROOT / "data" / "raw"
DATA_PRO  = ROOT / "data" / "processed"

ACTIVES_PATH = DATA_RAW / "actives_nM_combined.ism"
DECOYS_PATH  = DATA_RAW / "decoys_tabbed.ism"
OUT_PATH     = DATA_PRO / "parsed.csv"

_ASSAY_RE = re.compile(
    r"(Ki|Kd|IC50)\s*[=<>]+\s*([\d.]+(?:e[+-]?\d+)?)\s*nM",
    re.IGNORECASE,
)


def _parse_activity(raw: str):
    m = _ASSAY_RE.search(raw)
    if m:
        return m.group(1), float(m.group(2))
    if re.search(r"(Ki|Kd|IC50)\s*=\s*0\s*nM", raw, re.IGNORECASE):
        t = re.search(r"(Ki|Kd|IC50)", raw, re.IGNORECASE).group(1)
        return t, 0.001
    return None, None


def load_actives(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts      = line.split()
            smiles     = parts[0]
            cid        = parts[1] if len(parts) > 1 else None
            raw_assay  = " ".join(parts[2:]) if len(parts) > 2 else ""
            atype, val = _parse_activity(raw_assay)
            rows.append({"smiles": smiles, "compound_id": cid,
                         "assay_type": atype, "activity_nM": val, "label": 1})
    df = pd.DataFrame(rows)
    mask = df["activity_nM"].notna() & (df["activity_nM"] > 0)
    df.loc[mask, "pIC50"] = 9 - df.loc[mask, "activity_nM"].apply(math.log10)
    return df


def load_decoys(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            rows.append({"smiles": parts[0],
                         "compound_id": parts[1] if len(parts) > 1 else None,
                         "assay_type": None, "activity_nM": None,
                         "pIC50": None, "label": 0})
    return pd.DataFrame(rows)


def run(actives_path=ACTIVES_PATH, decoys_path=DECOYS_PATH, out_path=OUT_PATH):
    DATA_PRO.mkdir(parents=True, exist_ok=True)
    actives = load_actives(actives_path)
    decoys  = load_decoys(decoys_path)
    df = pd.concat([actives, decoys], ignore_index=True)
    df["split"] = df["label"].map({1: "active", 0: "decoy"})
    df.to_csv(out_path, index=False)

    print(f"  Actives : {(df['label']==1).sum()}")
    print(f"  Decoys  : {(df['label']==0).sum()}")
    print(f"  Total   : {len(df)}")
    print(f"  Saved   : {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Parse HIVPR ISM files")
    p.add_argument("--actives", default=str(ACTIVES_PATH))
    p.add_argument("--decoys",  default=str(DECOYS_PATH))
    p.add_argument("--out",     default=str(OUT_PATH))
    args = p.parse_args()
    run(Path(args.actives), Path(args.decoys), Path(args.out))
