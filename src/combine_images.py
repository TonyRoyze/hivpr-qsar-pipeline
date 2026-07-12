"""
combine_images.py
=================
Combine selected PNG/JPG images into a single grid image.

Examples:
  python src/combine_images.py \
    --images plots/eda_set3/split_comparison/cluster_0_variance_ratio_by_variable.png plots/eda_set3/split_comparison/cluster_1_variance_ratio_by_variable.png \
    --output plots/combined/set2_answers.png \
    --cols 2

  python src/combine_images.py \
    --images plots/eda_set2/distributions/BalabanJ.png plots/eda_set2/distributions/BertzCT.png plots/eda_set2/distributions/Chi0v.png plots/eda_set2/distributions/Chi2v.png \
    plots/eda_set2/distributions/HallKierAlpha.png plots/eda_set2/distributions/Kappa1.png plots/eda_set2/distributions/Kappa2.png plots/eda_set2/distributions/Kappa3.png \
    plots/eda_set2/distributions/LabuteASA.png \
    --titles "BalabanJ" "BertzCT" "Chi0v" "Chi2v" "HallKierAlpha" "Kappa1" "Kappa2" "Kappa3" "LabuteASA" \
    --output plots/combined/set2_histograms.png \
    --cols 2
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "plots" / "combined" / "combined_images.png"


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def combine_images(
    image_paths: list[Path],
    output_path: Path = DEFAULT_OUT,
    cols: int = 2,
    titles: list[str] | None = None,
    dpi: int = 180,
    figure_width: float = 14,
    background: str = "white",
) -> Path:
    if not image_paths:
        raise ValueError("At least one image path is required.")
    if cols < 1:
        raise ValueError("--cols must be at least 1.")

    missing = [path for path in image_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Image file(s) not found: {missing}")

    if titles is not None and len(titles) != len(image_paths):
        raise ValueError("--titles must have the same count as --images.")

    images = [Image.open(path).convert("RGB") for path in image_paths]
    rows = math.ceil(len(images) / cols)
    max_width = max(image.width for image in images)
    max_height = max(image.height for image in images)
    figure_height = figure_width * (rows * max_height) / (cols * max_width)

    fig, axes = plt.subplots(rows, cols, figsize=(figure_width, figure_height), squeeze=False)
    fig.patch.set_facecolor(background)

    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= len(images):
            continue
        ax.imshow(images[idx])
        if titles:
            ax.set_title(titles[idx], fontsize=12, pad=8)

    fig.tight_layout(pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor=background, bbox_inches="tight")
    plt.close(fig)

    for image in images:
        image.close()

    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine multiple images into a single grid plot.")
    parser.add_argument("--images", nargs="+", required=True, help="Input image paths.")
    parser.add_argument("--output", default=str(DEFAULT_OUT), help="Output image path.")
    parser.add_argument("--cols", type=int, default=2, help="Number of columns in the grid.")
    parser.add_argument("--titles", nargs="+", default=None, help="Optional titles, one per image.")
    parser.add_argument("--dpi", type=int, default=180, help="Output DPI.")
    parser.add_argument("--figure-width", type=float, default=14, help="Output figure width in inches.")
    parser.add_argument("--background", default="white", help="Figure background color.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    output = combine_images(
        image_paths=[_resolve_path(path) for path in args.images],
        output_path=_resolve_path(args.output),
        cols=args.cols,
        titles=args.titles,
        dpi=args.dpi,
        figure_width=args.figure_width,
        background=args.background,
    )
    print(f"Saved combined image: {output}")
