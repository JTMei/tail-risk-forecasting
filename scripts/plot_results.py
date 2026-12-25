"""Rebuild the README figure using the published aggregate scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "neighbors": "Nearest neighbors",
    "boosting": "Gradient boosting",
    "forest": "Quantile forest",
    "spline": "Additive splines",
    "linear": "Linear (L1)",
    "kernel": "RBF kernel",
    "neural": "Neural network",
    "median": "Median ensemble",
}
INK, MUTED = "#132F47", "#516677"
COLORS = {"sp500": "#00796F", "nasdaq": "#C44F1C"}


def effects(scores):
    keep = (
        scores.period.eq("2023-25")
        & scores.rule.eq("75_5")
        & scores.group.eq("all")
        & ~scores.omit2020
    )
    return (
        scores[keep]
        .pivot(index="method", columns="asset", values="relative_pct")
        .loc[list(LABELS)]
    )


def plot(table):
    fig = plt.figure(figsize=(10, 5.05), facecolor="white")
    ax = fig.add_axes([0.243, 0.103, 0.515, 0.705])
    fig.text(
        0.025,
        0.91,
        "How did past breaches change forecast loss?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.847,
        "2023–2025   /   Change in mean pinball loss relative to the same model with market features alone",
        fontsize=10,
        color=MUTED,
    )
    ax.set(xlim=(-1, 6.55), ylim=(-0.62, 7.72))
    ax.set_xticks(range(-1, 7), [f"{x}%" for x in range(-1, 7)])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=6, colors=MUTED, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#DFE7EA", lw=0.65)
    ax.axvline(0, color=INK, lw=1.1)
    tr = ax.get_yaxis_transform()
    for x, title, color in [
        (1.185, "S&P 500", COLORS["sp500"]),
        (1.405, "Nasdaq", COLORS["nasdaq"]),
    ]:
        ax.text(
            x,
            7.85,
            title,
            transform=tr,
            ha="right",
            fontsize=10,
            weight="bold",
            color=color,
        )
    for i, (method, row) in enumerate(table.iterrows()):
        y = 7 - i
        weight = "bold" if method == "median" else "normal"
        if method == "median":
            ax.axhspan(
                -0.51,
                0.48,
                xmin=-0.44,
                xmax=1.44,
                color="#EAF3F5",
                clip_on=False,
                zorder=-2,
            )
        ax.text(
            -0.425,
            y,
            LABELS[method],
            transform=tr,
            va="center",
            color=INK,
            fontsize=11,
            weight=weight,
        )
        ax.plot([row.sp500, row.nasdaq], [y, y], lw=1.8, color="#BACCD3")
        for key, x, marker in [("sp500", 1.185, "o"), ("nasdaq", 1.405, "D")]:
            v = row[key]
            ax.scatter(
                v,
                y,
                marker=marker,
                s=52,
                color=COLORS[key],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            ax.text(
                x,
                y,
                f"{v:+.2f}%" if v else "0.00%",
                transform=tr,
                va="center",
                ha="right",
                fontsize=10.5,
                weight=weight,
                color=COLORS[key],
            )
    fig.text(0.025, 0.041, "Lower is better", color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    scores = pd.read_csv(ROOT / "results" / "regime_scores.csv")
    plot(effects(scores)).savefig(ROOT / "report" / "feature-effect.png", dpi=145)
