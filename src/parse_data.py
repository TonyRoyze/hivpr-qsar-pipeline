"""
parse_data.py
=============
Parses actives_nM_combined.ism and decoys_tabbed.ism into a unified DataFrame.

Actives format (space-separated):
  SMILES  ChEMBL_ID  assay_text  num1  num2  UniProt  protein_name
  e.g.: CC(C)... 489942 Ki = 0.0045 nM 191 8 Q72874 Human immunodeficiency...

Decoys format (tab-separated):
  SMILES  compound_id
"""

import re
import pandas as pd
from pathlib import Path

# ── regex to extract assay type and numeric value from assay text ──────────
_ASSAY_RE = re.compile(
    r"(Ki|Kd|IC50)\s*[=<>]+\s*([\d.]+(?:e[+-]?\d+)?)\s*nM",
    re.IGNORECASE,
)


def _parse_activity(raw: str) -> tuple[str | None, float | None]:
    """Return (assay_type, value_nM) from a raw assay string, or (None, None)."""
    m = _ASSAY_RE.search(raw)
    if m:
        return m.group(1), float(m.group(2))
    # Handle "Ki = 0 nM" edge-case (truly 0 → treat as < 0.001)
    if re.search(r"(Ki|Kd|IC50)\s*=\s*0\s*nM", raw, re.IGNORECASE):
        t = re.search(r"(Ki|Kd|IC50)", raw, re.IGNORECASE).group(1)
        return t, 0.001
    return None, None


def load_actives(path: str | Path) -> pd.DataFrame:
    """
    Load actives ISM file.

    The first token is SMILES; the remainder is parsed for the assay value.
    Columns returned:
      smiles, compound_id, assay_type, activity_nM, pIC50, label
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            smiles = parts[0]
            compound_id = parts[1] if len(parts) > 1 else None
            raw_assay = " ".join(parts[2:]) if len(parts) > 2 else ""
            assay_type, value_nM = _parse_activity(raw_assay)
            rows.append(
                {
                    "smiles": smiles,
                    "compound_id": compound_id,
                    "assay_type": assay_type,
                    "activity_nM": value_nM,
                    "label": 1,  # active
                }
            )
    df = pd.DataFrame(rows)
    # pIC50 = -log10(nM * 1e-9) = 9 - log10(nM)
    mask = df["activity_nM"].notna() & (df["activity_nM"] > 0)
    df.loc[mask, "pIC50"] = 9 - df.loc[mask, "activity_nM"].apply(
        lambda x: __import__("math").log10(x)
    )
    return df


def load_decoys(path: str | Path) -> pd.DataFrame:
    """
    Load decoys ISM file (tab-separated: SMILES<TAB>ID).

    Columns returned:
      smiles, compound_id, assay_type, activity_nM, pIC50, label
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            smiles = parts[0]
            compound_id = parts[1] if len(parts) > 1 else None
            rows.append(
                {
                    "smiles": smiles,
                    "compound_id": compound_id,
                    "assay_type": None,
                    "activity_nM": None,
                    "pIC50": None,
                    "label": 0,  # decoy
                }
            )
    return pd.DataFrame(rows)


def load_combined(
    actives_path: str | Path,
    decoys_path: str | Path,
    max_decoys: int | None = None,
) -> pd.DataFrame:
    """
    Load and merge actives + decoys into one DataFrame.

    Parameters
    ----------
    max_decoys : int | None
        Optionally subsample decoys to limit class imbalance for EDA.
        None = keep all.
    """
    actives = load_actives(actives_path)
    decoys = load_decoys(decoys_path)
    if max_decoys is not None:
        decoys = decoys.sample(n=min(max_decoys, len(decoys)), random_state=42)
    df = pd.concat([actives, decoys], ignore_index=True)
    df["split"] = df["label"].map({1: "active", 0: "decoy"})
    return df


if __name__ == "__main__":
    import sys
    BASE = Path(__file__).resolve().parent.parent / "data" / "raw"
    df = load_combined(
        BASE / "actives_nM_combined.ism",
        BASE / "decoys_tabbed.ism",
    )
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(df["split"].value_counts())
