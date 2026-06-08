"""
featurize_50.py
===============
Step 2 — Extract 50 distinct molecular features from SMILES.

Reads:
  data/processed/parsed.csv

Writes:
  data/processed/features_50.csv

Feature groups (50 total)
--------------------------
  Physicochemical (9)  : MW, ExactMW, logP, TPSA, HBD, HBA,
                         RotBonds, MolRefractivity, FractionCSP3
  Size & Shape    (5)  : NumHeavyAtoms, NumRings, NumAromaticRings,
                         NumAliphRings, RingFusion
  Electronic      (6)  : MaxPartialCharge, MinPartialCharge,
                         MaxAbsPartCharge, EStateMax, EStateMin,
                         NumRadicalElec
  Topological     (9)  : BalabanJ, BertzCT, Chi0v, Chi1v, Chi2v,
                         Kappa1, Kappa2, Kappa3, HallKierAlpha
  Surface Area    (6)  : LabuteASA, PEOE_VSA_pos, PEOE_VSA_neg,
                         SMR_VSA1, SlogP_VSA1, EState_VSA1
  Drug-likeness   (5)  : QED, LipinskiHBD, LipinskiHBA,
                         NumStereoCenters, NumSatRings
  Functional Groups(10): fr_amide, fr_NH0, fr_NH1, fr_NH2,
                         fr_C_O, fr_C_O_noCOO, fr_halogen,
                         fr_ArN, fr_Ar_OH, fr_sulfonamide

Run directly:
  python src/featurize_50.py
  python src/featurize_50.py --in data/processed/parsed.csv --out data/processed/features_50.csv
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import (
    Descriptors, Fragments, QED,
    rdMolDescriptors,
)
from rdkit.Chem.EState import EState

# ── project root ──────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
DATA_PRO = ROOT / "data" / "processed"

IN_PATH  = DATA_PRO / "parsed.csv"
OUT_PATH = DATA_PRO / "features_50.csv"

# ── identity columns kept alongside features ──────────────────────────────────
ID_COLS = ["smiles", "compound_id", "label", "split", "pIC50"]


# ── safe descriptor wrapper ───────────────────────────────────────────────────
def _s(fn, mol, default=float("nan")):
    try:
        v = fn(mol)
        return float(v) if v is not None else default
    except Exception:
        return default


# ── per-molecule feature computation ─────────────────────────────────────────
def compute_features(mol) -> dict:
    """Return dict of 50 features for one RDKit Mol; NaN-filled if mol is None."""
    nan = float("nan")
    if mol is None:
        return {k: nan for k in FEATURE_NAMES}

    # Physicochemical
    mw        = _s(Descriptors.MolWt,                      mol)
    exact_mw  = _s(Descriptors.ExactMolWt,                 mol)
    logp      = _s(Descriptors.MolLogP,                    mol)
    tpsa      = _s(rdMolDescriptors.CalcTPSA,              mol)
    hbd       = _s(rdMolDescriptors.CalcNumHBD,            mol)
    hba       = _s(rdMolDescriptors.CalcNumHBA,            mol)
    rot       = _s(rdMolDescriptors.CalcNumRotatableBonds, mol)
    mr        = _s(Descriptors.MolMR,                      mol)
    csp3      = _s(rdMolDescriptors.CalcFractionCSP3,      mol)

    # Size & Shape
    n_heavy   = float(mol.GetNumHeavyAtoms())
    n_rings   = _s(rdMolDescriptors.CalcNumRings,          mol)
    n_arom    = _s(rdMolDescriptors.CalcNumAromaticRings,  mol)
    n_aliph   = _s(rdMolDescriptors.CalcNumAliphaticRings, mol)
    try:
        rings = mol.GetRingInfo().AtomRings()
        fused = sum(
            1 for i in range(len(rings))
            for j in range(i + 1, len(rings))
            if len(set(rings[i]) & set(rings[j])) >= 2
        )
    except Exception:
        fused = nan

    # Electronic
    max_pc    = _s(Descriptors.MaxPartialCharge,           mol)
    min_pc    = _s(Descriptors.MinPartialCharge,           mol)
    abs_pc    = _s(Descriptors.MaxAbsPartialCharge,        mol)
    try:
        ev = EState.EStateIndices(mol)
        es_max, es_min = (float(max(ev)), float(min(ev))) if ev else (nan, nan)
    except Exception:
        es_max = es_min = nan
    n_rad     = _s(Descriptors.NumRadicalElectrons,        mol)

    # Topological
    balaban   = _s(Descriptors.BalabanJ,     mol)
    bertz     = _s(Descriptors.BertzCT,      mol)
    chi0v     = _s(Descriptors.Chi0v,        mol)
    chi1v     = _s(Descriptors.Chi1v,        mol)
    chi2v     = _s(Descriptors.Chi2v,        mol)
    kappa1    = _s(Descriptors.Kappa1,       mol)
    kappa2    = _s(Descriptors.Kappa2,       mol)
    kappa3    = _s(Descriptors.Kappa3,       mol)
    hka       = _s(Descriptors.HallKierAlpha,mol)

    # Surface Area
    labute    = _s(Descriptors.LabuteASA,    mol)
    try:
        vsa   = rdMolDescriptors.PEOE_VSA_(mol)
        peoe_pos = float(sum(v for v in vsa if v > 0))
        peoe_neg = float(sum(v for v in vsa if v < 0))
    except Exception:
        peoe_pos = peoe_neg = nan
    smr_vsa1  = _s(Descriptors.SMR_VSA1,    mol)
    slogp_vsa1= _s(Descriptors.SlogP_VSA1,  mol)
    es_vsa1   = _s(Descriptors.EState_VSA1, mol)

    # Drug-likeness
    qed_val   = _s(QED.qed,                                        mol)
    lip_hbd   = _s(rdMolDescriptors.CalcNumLipinskiHBD,           mol)
    lip_hba   = _s(rdMolDescriptors.CalcNumLipinskiHBA,           mol)
    n_stereo  = _s(rdMolDescriptors.CalcNumAtomStereoCenters,      mol)
    n_sat     = _s(rdMolDescriptors.CalcNumSaturatedRings,         mol)

    # Functional Groups
    fr_ami    = _s(Fragments.fr_amide,       mol)
    fr_nh0    = _s(Fragments.fr_NH0,         mol)
    fr_nh1    = _s(Fragments.fr_NH1,         mol)
    fr_nh2    = _s(Fragments.fr_NH2,         mol)
    fr_co     = _s(Fragments.fr_C_O,         mol)
    fr_co2    = _s(Fragments.fr_C_O_noCOO,  mol)
    fr_hal    = _s(Fragments.fr_halogen,     mol)
    fr_arn    = _s(Fragments.fr_ArN,         mol)
    fr_aroh   = _s(Fragments.fr_Ar_OH,       mol)
    fr_sulf   = _s(Fragments.fr_sulfonamd,   mol)

    return {
        "MW"              : mw,       "ExactMW"         : exact_mw,
        "logP"            : logp,     "TPSA"            : tpsa,
        "HBD"             : hbd,      "HBA"             : hba,
        "RotBonds"        : rot,      "MolRefractivity" : mr,
        "FractionCSP3"    : csp3,
        "NumHeavyAtoms"   : n_heavy,  "NumRings"        : n_rings,
        "NumAromaticRings": n_arom,   "NumAliphRings"   : n_aliph,
        "RingFusion"      : fused,
        "MaxPartialCharge": max_pc,   "MinPartialCharge": min_pc,
        "MaxAbsPartCharge": abs_pc,   "EStateMax"       : es_max,
        "EStateMin"       : es_min,   "NumRadicalElec"  : n_rad,
        "BalabanJ"        : balaban,  "BertzCT"         : bertz,
        "Chi0v"           : chi0v,    "Chi1v"           : chi1v,
        "Chi2v"           : chi2v,    "Kappa1"          : kappa1,
        "Kappa2"          : kappa2,   "Kappa3"          : kappa3,
        "HallKierAlpha"   : hka,
        "LabuteASA"       : labute,   "PEOE_VSA_pos"    : peoe_pos,
        "PEOE_VSA_neg"    : peoe_neg, "SMR_VSA1"        : smr_vsa1,
        "SlogP_VSA1"      : slogp_vsa1,"EState_VSA1"   : es_vsa1,
        "QED"             : qed_val,  "LipinskiHBD"     : lip_hbd,
        "LipinskiHBA"     : lip_hba,  "NumStereoCenters": n_stereo,
        "NumSatRings"     : n_sat,
        "fr_amide"        : fr_ami,   "fr_NH0"          : fr_nh0,
        "fr_NH1"          : fr_nh1,   "fr_NH2"          : fr_nh2,
        "fr_C_O"          : fr_co,    "fr_C_O_noCOO"    : fr_co2,
        "fr_halogen"      : fr_hal,   "fr_ArN"          : fr_arn,
        "fr_Ar_OH"        : fr_aroh,  "fr_sulfonamide"  : fr_sulf,
    }


# build feature name list from a dummy mol so it's always in sync
FEATURE_NAMES = list(compute_features(Chem.MolFromSmiles("C")).keys())


# ── main featurization ────────────────────────────────────────────────────────
def run(in_path=IN_PATH, out_path=OUT_PATH):
    DATA_PRO.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    print(f"  Loaded  : {len(df)} rows from {in_path}")

    mols  = [Chem.MolFromSmiles(str(s)) for s in df["smiles"]]
    valid = sum(m is not None for m in mols)
    print(f"  Valid   : {valid}/{len(df)} SMILES")
    print(f"  Computing {len(FEATURE_NAMES)} features…")

    rows   = [compute_features(m) for m in mols]
    feat   = pd.DataFrame(rows, index=df.index)

    keep   = [c for c in ID_COLS if c in df.columns]
    result = pd.concat([df[keep].reset_index(drop=True),
                        feat.reset_index(drop=True)], axis=1)

    nan_rate = feat.isna().mean().mean()
    if nan_rate > 0:
        bad = feat.columns[feat.isna().mean() > 0.05].tolist()
        if bad:
            print(f"  Warning : {len(bad)} features with >5% NaN: {bad}")

    result.to_csv(out_path, index=False)
    print(f"  Features: {len(FEATURE_NAMES)}")
    print(f"  Shape   : {result.shape}")
    print(f"  Saved   : {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Extract 50 molecular features")
    p.add_argument("--in",  dest="inp", default=str(IN_PATH),  help="input parsed.csv")
    p.add_argument("--out", dest="out", default=str(OUT_PATH), help="output features_50.csv")
    args = p.parse_args()
    run(Path(args.inp), Path(args.out))
