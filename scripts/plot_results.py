"""Plot NDCG@10 (mean ± s.d. over seeds) per variant and dataset for the README.

Reads results/summary/metrics_mean_std.csv (written by scripts/summarize.py) and
writes docs/figures/ndcg10_by_variant.png.

Usage:
    python scripts/plot_results.py [--csv PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO / "results" / "summary" / "metrics_mean_std.csv"
DEFAULT_OUT = REPO / "docs" / "figures" / "ndcg10_by_variant.png"

DATASETS = [("lfm1b-tracks", "LFM-1b tracks"), ("ml-1m", "MovieLens-1M"), ("steam", "Steam")]
# (run name, display label), top to bottom
VARIANTS = [
    ("trm_only", "Transformer only"),
    ("trm_only__legacy_last", "Transformer, thesis read-out (B4)"),
    ("simdcl_single", "Transformer + CL"),
    ("dualview_full", "Dual-view (TRM + GNN + CL)"),
    ("dualview_full__no_cl", "Dual-view without CL"),
    ("dualview_full__legacy", "Dual-view, thesis bugs (B1+B4)"),
    ("gnn_only", "GNN only"),
]
FOCAL = "trm_only"
FOCAL_COLOR = "#1f4e9e"
OTHER_COLOR = "#8c8c8c"
METRIC = "ndcg@10"


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    tag = df["tag"].fillna("").astype(str)
    df["run"] = df["variant"] + tag.where(tag == "", "__" + tag)
    return df


def plot(df: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    labels = [lab for _, lab in VARIANTS]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.2, 2.9), sharey=True)
    for ax, (ds, ds_label) in zip(axes, DATASETS):
        sub = df[df["dataset"] == ds].set_index("run")
        for i, (run, _) in enumerate(VARIANTS):
            y = len(VARIANTS) - 1 - i
            if run not in sub.index:
                ax.text(0.02, y, "n.d.", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=7, color=OTHER_COLOR)
                continue
            row = sub.loc[run]
            color = FOCAL_COLOR if run == FOCAL else OTHER_COLOR
            ax.errorbar(row[f"{METRIC}_mean"], y, xerr=row[f"{METRIC}_std"], fmt="o",
                        color=color, ms=5 if run == FOCAL else 4, capsize=2, lw=1, zorder=3)
            if run == FOCAL:
                ax.axvline(row[f"{METRIC}_mean"], color=FOCAL_COLOR, lw=0.6, ls=":", zorder=1)
        ax.set_title(ds_label, loc="left")
        ax.set_xlabel("NDCG@10")
        ax.margins(x=0.12)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(VARIANTS)))
    axes[0].set_yticklabels(labels[::-1])
    for t in axes[0].get_yticklabels():
        if t.get_text() == dict(VARIANTS)[FOCAL]:
            t.set_color(FOCAL_COLOR)
    fig.tight_layout(w_pad=1.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    plot(load(args.csv), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
