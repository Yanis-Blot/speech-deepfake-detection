"""test EER vs memory and vs inference time, one figure each.

reads results/benchmark_cuda.csv (scripts.benchmark_models), run from the project root:
python -m scripts.plot_efficiency
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no screen on the server: only save files
import matplotlib.pyplot as plt

RESULTS = Path("results")

# test EER (%), from scripts.evaluate_model
TEST_EER = {"cnn2d": 18.76, "lstm": 16.90, "wav2vec2": 1.18}
NAMES = {"cnn2d": "CNN", "lstm": "BiLSTM", "wav2vec2": "wav2vec2"}

# one clip of 4 s
BATCH_SIZE = 1

# one figure per resource: benchmark column, axis label, ticks, title, file name
FIGURES = [
    ("gpu_peak_mb", "peak GPU memory for one clip (MB, log scale)", [10, 30, 100, 300, 1000],
     "detection error vs memory", "eer_vs_memory"),
    ("median_ms", "inference time for one clip (ms, log scale)", [1, 3, 10, 30, 100],
     "detection error vs inference time", "eer_vs_time"),
]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "figure.dpi": 300})


def plot(rows, column, x_label, x_ticks, title, file_name):
    fig, ax = plt.subplots(figsize=(3.4, 1.9), layout="constrained")

    # one point per model, name written next to it
    for r in rows:
        x, y = float(r[column]), TEST_EER[r["model"]]
        ax.scatter(x, y, s=14, color="black", zorder=3)
        ax.annotate(NAMES[r["model"]], (x, y), xytext=(4, 3), textcoords="offset points")

    # values span orders of magnitude: log scale; EER starts at 0 so the gaps stay honest
    ax.set_xscale("log")
    ax.set_xticks(x_ticks, [str(t) for t in x_ticks])
    ax.minorticks_off()
    ax.set_xlim(x_ticks[0], x_ticks[-1])
    ax.set_ylim(0, 22)
    ax.set_xlabel(x_label)
    ax.set_ylabel("test EER (%)")
    ax.set_title(title)
    ax.grid(True, color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    # vector pdf for latex, png for a quick look
    for ext in ("pdf", "png"):
        path = RESULTS / f"{file_name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        print("saved", path)
    plt.close(fig)


def main():
    with open(RESULTS / "benchmark_cuda.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["batch_size"]) == BATCH_SIZE and r["model"] in TEST_EER]

    for figure in FIGURES:
        plot(rows, *figure)


if __name__ == "__main__":
    main()
