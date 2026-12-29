"""Render the strict evaluation from saved CSVs without running the experiment."""

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"
BLUE = "#34678F"
INK = "#202933"
STRATEGIES = {
    "two": ("Two-option limit", "#D7DADD"),
    "script": ("Script-informed", "#C2C7CB"),
    "agent": ("Agent-informed", BLUE),
    "four": ("Four-option limit", "#ADB4BA"),
}


def strict_rows(filename: str) -> list[dict[str, str]]:
    with (RESULTS / filename).open(encoding="utf-8", newline="") as source:
        return [row for row in csv.DictReader(source) if row["mode"] == "strict"]


def format_axis(ax, labels: list[str]) -> None:
    """Use the same full percentage scale and row order on every axis."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.tick_params(axis="x", labelsize=10, colors="#515B64")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E6E9", linewidth=0.7)


def coverage() -> Figure:
    """Share strategy labels and preserve the CSV precision on both panels."""
    rows = {row["strategy"]: row for row in strict_rows("coverage.csv")}
    fig = Figure(figsize=(10, 3.1))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.195, right=0.97, top=0.83, bottom=0.16, wspace=0.22)
    panels = [("Invocation coverage", "coverage_pct"), ("Complete task coverage", "task_pct")]
    for ax, (title, field) in zip(axes, panels):
        format_axis(ax, [label for label, _ in STRATEGIES.values()])
        ax.set_title(title, pad=12, weight="bold")
        for i, (key, (_, color)) in enumerate(STRATEGIES.items()):
            value = rows[key][field]
            ax.barh(i, float(value), color=color, height=0.67)
            ax.annotate(value + "%", (float(value), i), xytext=(-7, 0),
                        textcoords="offset points", va="center", ha="right",
                        color="white" if key == "agent" else INK, weight="bold")
    axes[1].tick_params(labelleft=False)
    return fig


def recovery_by_repo() -> Figure:
    """Pool recovered calls over recoverable calls, omitting undefined bars."""
    folds = []
    for row in strict_rows("folds.csv"):
        two = int(row["two"])
        repo = row["repo"].split("__")[-1]
        folds.append((repo, int(row["agent"]) - two, int(row["four"]) - two))
    folds.sort(key=lambda item: (-item[2], item[0]))
    gained = sum(gain for _, gain, _ in folds)
    possible = sum(gap for _, _, gap in folds)

    fig = Figure(figsize=(10, 5.9))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.15, right=0.775, top=0.87, bottom=0.09)
    format_axis(ax, [repo for repo, _, _ in folds])
    ax.set_title("Agent-informed recovery by held-out repository", loc="left",
                 weight="bold", pad=30)
    for i, (_, gain, gap) in enumerate(folds):
        if gap:
            ax.barh(i, 100 * gain / gap, color=BLUE, height=0.61)
            label = f"{gain}/{gap}  ({gain / gap:.2%})"
        else:
            label = "N/A  (no gap)"
        ax.text(1.035, i, label, transform=ax.get_yaxis_transform(), va="center")
    if possible:
        pooled = 100 * gained / possible
        ax.axvline(pooled, color=INK, linestyle=(0, (4, 3)), linewidth=1.4)
        ax.annotate(f"Pooled {pooled:.2f}%", (pooled, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=10)
    return fig


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    with mpl.rc_context({"font.size": 11, "font.family": "DejaVu Sans", "text.color": INK,
                         "ytick.color": INK, "axes.titlesize": 12, "svg.hashsalt": "grep"}):
        for plot in (coverage, recovery_by_repo):
            fig = plot()
            path = FIGURES / plot.__name__
            fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
            fig.savefig(path.with_suffix(".png"), dpi=300)
            print(f"Saved {path}.svg and {path}.png")


if __name__ == "__main__":
    main()
