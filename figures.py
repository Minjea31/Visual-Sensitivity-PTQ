"""Figures generated from measured scores. No external fonts or network access."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from compare import read, ROOT

NAVY = "#112940"
TEAL = "#008576"
BLUE = "#4866b0"
ORANGE = "#ce632d"
GRAY = "#637489"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.axisbelow": True,
        "font.size": 10,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, name):
    fig.savefig(
        Path("assets") / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.25
    )
    plt.close(fig)


def diagnostic():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for ax, dataset, title in zip(
        axs, ["pope", "vqa"], ["POPE   /   765 pairs", "VQAv2   /   500 pairs"]
    ):
        for tag, col in zip(["rtn8", "rtn4", "rtn3"], [BLUE, TEAL, ORANGE]):
            with np.load(ROOT / f"{dataset}_{tag}_metrics.npz") as f:
                curve = np.median(f["metrics"][:, :, 2, 1], axis=0)
            ax.plot(curve, color=col, lw=2.3, label=tag.upper())
            ax.scatter(21, curve[-1], s=25, color=col)
            ax.text(
                21.6,
                curve[-1],
                f"{curve[-1]:.3f}",
                color=col,
                va="center",
                weight="bold",
            )
        ax.set(
            xlim=(-0.3, 25),
            ylim=(0, 1.05),
            xticks=[0, 4, 8, 12, 16, 21],
            xlabel="Decoder block",
        )
        ax.grid(axis="y", color="#e2e8f0")
        ax.set_title(title, loc="left", pad=15)
        ax.legend(loc="lower left", ncol=3, frameon=False)
    axs[0].set_ylabel("Median cosine with FP16 image response")
    save(fig, "response")


def paired():
    pilot = read("pilot_comparison")
    x = pilot["methods"]
    fig, axs = plt.subplots(
        1, 2, figsize=(11, 3.5), layout="constrained", width_ratios=[1, 1.4]
    )
    ax = axs[0]
    for t, c, name in zip(
        ["gptq4", "shuffle4", "paired4"],
        [BLUE, GRAY, TEAL],
        ["GPTQ", "Shuffled", "Paired"],
    ):
        ax.plot(range(3), x[t]["score_mse"], label=name, color=c, marker="o", lw=2)
    ax.set(
        xticks=range(3),
        xticklabels=pilot["seeds"],
        xlabel="Calibration seed",
        ylim=(0, 0.305),
    )
    ax.grid(axis="y", color="#e2e8f0")
    ax.legend(frameon=False, ncol=3, loc="lower center", fontsize=9, columnspacing=1)
    ax.set_title("Score MSE   /   576 questions", loc="left", pad=14)
    ax = axs[1]
    for i, (t, c, name) in enumerate(
        zip(
            ["gptq4", "shuffle4", "paired4"],
            [BLUE, GRAY, TEAL],
            ["GPTQ", "Shuffled", "Paired"],
        )
    ):
        vals = [np.mean(x[t][k]) for k in ("center_mse", "contrast_mse")]
        bars = ax.bar(
            np.arange(2) + 0.25 * (i - 1), vals, width=0.225, color=c, label=name
        )
        ax.bar_label(bars, fmt="%.3f", color=c, padding=3, fontsize=9)
    ax.set(
        xticks=[0, 1], xticklabels=["Center error", "Contrast error"], ylim=(0, 0.195)
    )
    ax.grid(axis="y", color="#e2e8f0")
    ax.set_title("Pair decomposition   /   132 pairs", loc="left", pad=14)
    save(fig, "paired")


def replication():
    p = read("pilot_comparison")["paired_minus"]["gptq4"]
    q = read("extension_comparison")["paired_minus_gptq4"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.55), layout="constrained")
    for ax, key, title, digits in zip(
        axes,
        ["accuracy", "score_mse"],
        ["Accuracy change (pp)", "Score MSE change"],
        [2, 3],
    ):
        ax.axvline(0, c=GRAY, ls="--", lw=1)
        for j, r in enumerate([q, p]):
            m = r[key]["mean"]
            lo, hi = r[key]["ci95"]
            ax.errorbar(
                m,
                j,
                xerr=[[m - lo], [hi - m]],
                color=[TEAL, BLUE][j],
                marker="o",
                lw=2.5,
                capsize=5,
            )
            ax.text(
                m,
                j + 0.23,
                f"{m:+.{digits}f}  [{lo:+.{digits}f}, {hi:+.{digits}f}]",
                ha="center",
                fontsize=9,
            )
        ax.margins(x=0.28)
        ax.set(
            yticks=[0, 1], yticklabels=["356 images", "96 images"], ylim=(-0.45, 1.65)
        )
        ax.set_title(title, loc="left", pad=10)
    save(fig, "replication")


if __name__ == "__main__":
    paired()
    diagnostic()
    if (ROOT / "extension_comparison.json").exists():
        replication()
