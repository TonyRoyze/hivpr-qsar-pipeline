"""
featurize.py
============
Extracts the maximum possible features from SMILES strings.

Feature groups
--------------
1.  RDKit descriptors        — 217  scalar  (physicochemical, topological, electronic)
2.  RDKit fragment counts    — 92   scalar  (functional group counts)
3.  ECFP4 (Morgan r=2)       — 2048 binary  fingerprint
4.  ECFP6 (Morgan r=3)       — 2048 binary  fingerprint
5.  FCFP4 (feature-based)    — 2048 binary  fingerprint
6.  MACCS keys               — 167  binary  fingerprint
7.  AtomPair fingerprint     — 2048 binary
8.  Topological Torsion      — 2048 binary
9.  RDKit fingerprint        — 2048 binary
   ─────────────────────────────────────────
   Total fingerprint bits    : 14,529
   Total scalar descriptors  : 309
   ─────────────────────────────────────────
10. Mordred (2D only, optional, --mordred flag) — up to 1613 scalar
    WARNING: adds ~2 hours on a single CPU for 37k molecules.
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    Fragments,
    MACCSkeys,
    AllChem,
    DataStructs,
    rdMolDescriptors,
)

# ── feature group sizes ──────────────────────────────────────────────────────
RDKIT_DESC_NAMES  = [name for name, _ in Descriptors.descList]            # 217
RDKIT_FRAG_NAMES  = [x for x in dir(Fragments) if not x.startswith("_")] # 92
SCALAR_COLS       = RDKIT_DESC_NAMES + RDKIT_FRAG_NAMES                   # 309

FP_RADIUS_ECFP4   = 2
FP_RADIUS_ECFP6   = 3
FP_NBITS          = 2048

FP_GROUPS = {
    "ecfp4"   : {"type": "morgan",   "radius": 2, "nbits": 2048, "use_features": False},
    "ecfp6"   : {"type": "morgan",   "radius": 3, "nbits": 2048, "use_features": False},
    "fcfp4"   : {"type": "morgan",   "radius": 2, "nbits": 2048, "use_features": True},
    "maccs"   : {"type": "maccs",    "nbits": 167},
    "atompair": {"type": "atompair", "nbits": 2048},
    "torsion" : {"type": "torsion",  "nbits": 2048},
    "rdkit"   : {"type": "rdkit",    "nbits": 2048},
}
# Total FP bits: 2048*5 + 167 + 2048 = 12,455  (after deduplication of sizes)


# ── mol conversion ───────────────────────────────────────────────────────────
def smiles_to_mol(smiles: str):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        return mol
    except Exception:
        return None


# ── scalar descriptors ───────────────────────────────────────────────────────
_RDKIT_DESC_FNS = [(name, fn) for name, fn in Descriptors.descList]
_RDKIT_FRAG_FNS = [(name, getattr(Fragments, name)) for name in RDKIT_FRAG_NAMES]


def compute_scalars(mol) -> dict:
    """Return all 309 RDKit+fragment scalar descriptors for a Mol."""
    row = {}
    if mol is None:
        return {name: float("nan") for name in SCALAR_COLS}
    for name, fn in _RDKIT_DESC_FNS:
        try:
            row[name] = float(fn(mol))
        except Exception:
            row[name] = float("nan")
    for name, fn in _RDKIT_FRAG_FNS:
        try:
            row[name] = float(fn(mol))
        except Exception:
            row[name] = float("nan")
    return row


# ── fingerprint helpers ───────────────────────────────────────────────────────
def _fp_to_array(fp, nbits: int) -> np.ndarray:
    arr = np.zeros(nbits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_fingerprints(mol) -> dict[str, np.ndarray]:
    """
    Return dict of named fingerprint arrays.
    Keys: ecfp4, ecfp6, fcfp4, maccs, atompair, torsion, rdkit
    """
    result = {}
    if mol is None:
        for name, cfg in FP_GROUPS.items():
            result[name] = np.zeros(cfg["nbits"], dtype=np.uint8)
        return result

    # Morgan-based (ecfp4, ecfp6, fcfp4)
    for name, cfg in FP_GROUPS.items():
        if cfg["type"] == "morgan":
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, cfg["radius"], nBits=cfg["nbits"],
                useFeatures=cfg["use_features"],
            )
            result[name] = _fp_to_array(fp, cfg["nbits"])

        elif cfg["type"] == "maccs":
            fp = MACCSkeys.GenMACCSKeys(mol)
            result[name] = _fp_to_array(fp, cfg["nbits"])

        elif cfg["type"] == "atompair":
            fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, nBits=cfg["nbits"]
            )
            result[name] = _fp_to_array(fp, cfg["nbits"])

        elif cfg["type"] == "torsion":
            fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
                mol, nBits=cfg["nbits"]
            )
            result[name] = _fp_to_array(fp, cfg["nbits"])

        elif cfg["type"] == "rdkit":
            fp = Chem.RDKFingerprint(mol, fpSize=cfg["nbits"])
            result[name] = _fp_to_array(fp, cfg["nbits"])

    return result


# ── Mordred (optional) ───────────────────────────────────────────────────────
def compute_mordred(mols: list, verbose: bool = True) -> pd.DataFrame:
    """
    Compute 2D Mordred descriptors for a list of Mol objects.
    Returns a DataFrame; failed descriptors → NaN.
    """
    try:
        from mordred import Calculator, descriptors as mordred_descs
    except ImportError:
        raise ImportError("mordred is not installed. Run: pip install mordred")

    calc = Calculator(mordred_descs, ignore_3D=True)
    if verbose:
        print(f"  Computing Mordred descriptors for {len(mols)} molecules…")
        print(f"  (Expected time: ~{len(mols)/5/60:.0f} min on 1 CPU)")

    df = calc.pandas(mols, quiet=not verbose, nproc=1)

    # coerce errors → NaN
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # drop columns that are ALL NaN
    df = df.dropna(axis=1, how="all")

    if verbose:
        print(f"  Mordred: {df.shape[1]} descriptors computed")
    return df.reset_index(drop=True)


# ── main featurization ────────────────────────────────────────────────────────
def featurize_dataframe(
    df: pd.DataFrame,
    use_mordred: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Full featurization of a DataFrame with a 'smiles' column.

    Parameters
    ----------
    df           : DataFrame with at least a 'smiles' column
    use_mordred  : also compute 1613 Mordred descriptors (slow, ~2h for 37k mols)
    verbose      : print progress

    Returns
    -------
    df_out   : original DataFrame + all scalar descriptor columns
    fp_dict  : {fp_name: np.ndarray shape (n, nbits)}  for each fingerprint group
    """
    n = len(df)
    mols = [smiles_to_mol(s) for s in df["smiles"]]
    valid = [m is not None for m in mols]

    if verbose:
        print(f"\n[featurize] {sum(valid)}/{n} valid SMILES")
        print(f"  Computing 309 scalar descriptors (RDKit + fragments)…")

    # ── scalar descriptors ──────────────────────────────────────────────────
    scalar_rows = [compute_scalars(m) for m in mols]
    scalar_df = pd.DataFrame(scalar_rows, index=df.index)

    df_out = pd.concat([df.copy(), scalar_df], axis=1)
    df_out["valid_mol"] = valid

    if verbose:
        print(f"  Scalar descriptors done: {scalar_df.shape[1]} columns")

    # ── Mordred (optional) ──────────────────────────────────────────────────
    if use_mordred:
        mord_df = compute_mordred(mols, verbose=verbose)
        mord_df.index = df_out.index
        df_out = pd.concat([df_out, mord_df], axis=1)
        if verbose:
            print(f"  Mordred done: {mord_df.shape[1]} columns added")

    # ── fingerprints ────────────────────────────────────────────────────────
    if verbose:
        fp_total = sum(cfg["nbits"] for cfg in FP_GROUPS.values())
        print(f"  Computing {len(FP_GROUPS)} fingerprint types ({fp_total} total bits)…")

    fp_dict = {name: [] for name in FP_GROUPS}
    for mol in mols:
        fps = compute_fingerprints(mol)
        for name in FP_GROUPS:
            fp_dict[name].append(fps[name])

    fp_dict = {name: np.vstack(arrays) for name, arrays in fp_dict.items()}

    if verbose:
        print(f"  Fingerprints done:")
        for name, arr in fp_dict.items():
            on_bits = arr.sum(axis=1).mean()
            print(f"    {name:<12} {arr.shape[1]:>5} bits  (avg {on_bits:.0f} on/mol)")

    return df_out, fp_dict


# ── summary helper ────────────────────────────────────────────────────────────
def feature_summary(df_out: pd.DataFrame, fp_dict: dict) -> None:
    print("\n── Feature Summary ─────────────────────────────────────────")
    rdkit_valid = sum(c in df_out.columns for c in RDKIT_DESC_NAMES)
    frag_valid  = sum(c in df_out.columns for c in RDKIT_FRAG_NAMES)
    print(f"  RDKit descriptors  : {rdkit_valid:>5}")
    print(f"  Fragment counts    : {frag_valid:>5}")
    mordred_cols = [c for c in df_out.columns if c not in SCALAR_COLS
                    and c not in ("smiles","compound_id","assay_type",
                                  "activity_nM","pIC50","label","split","valid_mol")]
    if mordred_cols:
        print(f"  Mordred descriptors: {len(mordred_cols):>5}")
    print(f"  ─────────────────────────────")
    for name, arr in fp_dict.items():
        print(f"  {name:<12}       : {arr.shape[1]:>5} bits")
    total_fp = sum(a.shape[1] for a in fp_dict.values())
    total_sc = rdkit_valid + frag_valid + len(mordred_cols)
    print(f"  ─────────────────────────────")
    print(f"  Total scalar       : {total_sc:>5}")
    print(f"  Total FP bits      : {total_fp:>5}")
    print(f"  Grand total        : {total_sc + total_fp:>5}")
    print("─────────────────────────────────────────────────────────────")


if __name__ == "__main__":
    import argparse
    from parse_data import load_combined

    BASE = Path(__file__).resolve().parent.parent / "data" / "raw"
    p = argparse.ArgumentParser()
    p.add_argument("--mordred", action="store_true")
    args = p.parse_args()

    df = load_combined(
        BASE / "actives_nM_combined.ism",
        BASE / "decoys_tabbed.ism",
    )
    df_out, fp_dict = featurize_dataframe(df, use_mordred=args.mordred)
    feature_summary(df_out, fp_dict)
