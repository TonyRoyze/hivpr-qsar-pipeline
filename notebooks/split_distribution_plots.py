import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Strip and swarm plots by split

    This notebook plots each numeric molecular descriptor in
    `data/processed/features_50_train.csv` against the `split` column. Identifier,
    target, and train/test metadata columns are excluded, leaving the descriptor
    variables for comparison between active and decoy molecules in the training set.
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import seaborn as sns

    import sys

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from plot_split_distributions import (
        DEFAULT_EXCLUDE_COLS,
        DEFAULT_INPUT,
        DEFAULT_OUT_DIR,
        generate_plots,
    )

    sns.set_theme(style="whitegrid", context="notebook")
    DATA_PATH = DEFAULT_INPUT
    OUT_DIR = DEFAULT_OUT_DIR
    SPLIT_COL = "split"
    return (
        DATA_PATH,
        DEFAULT_EXCLUDE_COLS,
        OUT_DIR,
        SPLIT_COL,
        generate_plots,
        mo,
        pd,
    )


@app.cell
def _(DATA_PATH, pd):
    df = pd.read_csv(DATA_PATH)
    df.head()
    return (df,)


@app.cell
def _(DEFAULT_EXCLUDE_COLS, SPLIT_COL, df, mo, pd):
    descriptor_cols = [
        col
        for col in df.columns
        if col not in DEFAULT_EXCLUDE_COLS
        and col != SPLIT_COL
        and pd.api.types.is_numeric_dtype(df[col])
    ]
    split_counts = (
        df[SPLIT_COL]
        .value_counts(dropna=False)
        .rename_axis(SPLIT_COL)
        .reset_index(name="count")
    )
    mo.vstack(
        [
            mo.md(
                f"""
                **Rows:** {len(df):,}

                **Descriptor variables:** {len(descriptor_cols):,}
                """
            ),
            split_counts,
        ]
    )
    return (descriptor_cols,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Generate plot pages

    Strip plots use every row by default. Swarm plots are sampled to 250 rows
    per split because swarm placement is expensive on the full 37k-row dataset.
    Increase `swarm_sample_per_split` or set it to `None` if you need a denser
    swarm view.
    """)
    return


@app.cell
def _(OUT_DIR, SPLIT_COL, generate_plots):
    generated_outputs = generate_plots(
        out_dir=OUT_DIR,
        split_col=SPLIT_COL,
        kind="both",
        variables_per_page=12,
        col_wrap=4,
        swarm_sample_per_split=250,
    )
    generated_outputs
    return (generated_outputs,)


@app.cell
def _(generated_outputs, mo):
    image_outputs = [path for path in generated_outputs if path.suffix.lower() == ".png"]
    mo.vstack(
        [
            mo.md("## Generated files"),
            mo.md("\n".join(f"- `{path}`" for path in generated_outputs)),
            mo.md("## First plot page"),
            mo.image(src=str(image_outputs[0])) if image_outputs else mo.md("No plot images found."),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
