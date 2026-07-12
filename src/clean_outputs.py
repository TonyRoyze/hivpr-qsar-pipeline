"""
clean_outputs.py
================
Remove generated outputs so the pipeline can be regenerated cleanly.

By default this removes derived outputs only:
  data/clusters/
  plots/
  models/
  results/modeling/
  reports/
  reports/data_split/
  results/clustering/
  results/clusters/

It does not remove raw data or processed feature CSVs unless --processed is passed.

Run directly:
  python src/clean_outputs.py          # dry run
  python src/clean_outputs.py --yes    # delete generated outputs
  python src/clean_outputs.py --yes --processed
"""

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TARGETS = [
    ROOT / "data" / "clusters",
    ROOT / "models",
    ROOT / "plots",
    ROOT / "reports",
    ROOT / "results" / "modeling",
    ROOT / "results" / "clustering",
    ROOT / "results" / "clusters",
]

PROCESSED_TARGETS = [
    ROOT / "data" / "processed" / "parsed.csv",
    ROOT / "data" / "processed" / "parsed_train.csv",
    ROOT / "data" / "processed" / "parsed_test.csv",
    ROOT / "data" / "processed" / "features_50.csv",
    ROOT / "data" / "processed" / "features_50_train.csv",
    ROOT / "data" / "processed" / "features_50_test.csv",
]


def _safe_target(path: Path) -> Path:
    resolved = path.resolve()
    root = ROOT.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"Refusing to remove unsafe path: {path}")
    return resolved


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def run(include_processed: bool = False, yes: bool = False) -> list[Path]:
    targets = list(DEFAULT_TARGETS)
    if include_processed:
        targets.extend(PROCESSED_TARGETS)

    existing = [_safe_target(path) for path in targets if path.exists()]

    if not existing:
        print("No generated outputs found to clean.")
        return []

    action = "Removing" if yes else "Would remove"
    print(f"{action} generated output paths:")
    for path in existing:
        print(f"  {path}")

    if yes:
        for path in existing:
            _remove(path)
        print("Clean complete.")
    else:
        print("\nDry run only. Re-run with --yes to delete these paths.")

    return existing


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean generated pipeline outputs.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually delete files/directories. Without this, only prints a dry run.",
    )
    parser.add_argument(
        "--processed",
        action="store_true",
        help="Also remove parsed and feature CSVs under data/processed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(include_processed=args.processed, yes=args.yes)
