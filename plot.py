"""Render FP and FN as percentages of all answers, averaged over seeds and settings."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from study import STEPS

METHODS = {
    "vcd": ("Full VCD", "#11629A", "o", "-"),
    "noisy_only": ("Noisy-only", "#B94918", "s", (0, (4, 2))),
}


def draw(series, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#A8B4C1",
        "axes.labelcolor": "#324354", "text.color": "#162C3E",
        "xtick.color": "#384C5C", "ytick.color": "#384C5C",
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    fig.subplots_adjust(left=.069, right=.982, bottom=.225, top=.756, wspace=.23)
    fig.text(.019, .932, "POPE errors as image noise increases",
             fontsize=15, weight="bold", va="center")
    panels = [
        ("FN", "(a)  False negatives", (0, 40), range(0, 41, 10)),
        ("FP", "(b)  False positives", (6, 12), range(6, 13)),
    ]
    for ax, (error, title, limits, ticks) in zip(axes, panels):
        ax.set_title(title, loc="left", size=11.5, weight="bold", pad=10)
        ax.set_xlim(115, 1080)
        ax.set_ylim(limits)
        ax.set_xticks(STEPS)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(length=0, pad=6, labelsize=9.3)
        ax.set_xlabel("Noise step, $T$", labelpad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE4EA", lw=.75)
        for method, (label, color, marker, style) in METHODS.items():
            points = series[method, error]
            ax.plot(STEPS, points, color=color, marker=marker, linestyle=style,
                    lw=2.1, markersize=6.7, markeredgecolor="white",
                    markeredgewidth=.95, label=label, zorder=3)
            above = (method == "noisy_only") == (error == "FN")
            for step, value in zip(STEPS, points):
                ax.annotate(f"{value:.2f}", (step, value), ha="center",
                            va="bottom" if above else "top", color=color,
                            fontsize=9, weight="semibold", textcoords="offset points",
                            xytext=(0, 7 if above else -7),
                            bbox=dict(facecolor="white", alpha=.90, edgecolor="none", pad=.45))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.997, .932), ncol=2, frameon=False, fontsize=10,
               columnspacing=1.4, handlelength=2.7, handletextpad=.6)
    fig.text(.5, .039, "Share of all answers per point   ·   9 POPE settings × 3 seeds × 3,000 questions",
             ha="center", va="center", fontsize=9.2, color="#45596B")
    output.parent.mkdir(exist_ok=True, parents=True)
    for ext in (".png", ".pdf"):
        fig.savefig(output.with_suffix(ext), dpi=360, facecolor="white")
    plt.close(fig)
