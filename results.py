"""Export the task accuracy matrix after training, without further evaluation."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def save_accuracy(acc, dataset, seed):
    names = {"cifar100": "CIFAR-100", "miniimagenet": "MiniImageNet", "tinyimagenet": "Tiny ImageNet"}
    output = Path("results") / dataset / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    n = len(acc)
    labels = [f"T{i + 1}" for i in range(n)]

    # Unseen tasks are missing observations, not zero scores.
    with (output / "accuracy.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["after_task", *labels, "ACC"])
        for i, task in enumerate(labels):
            seen = acc[i, : i + 1]
            cells = [f"{value:.2f}" for value in seen] + [""] * (n - i - 1)
            writer.writerow([task, *cells, f"{seen.mean():.2f}"])

    side = max(6.5, n * 0.52)
    fig = Figure(figsize=(side + 1, side), layout="constrained")
    ax = fig.subplots()
    matrix = np.ma.array(acc, mask=np.triu(np.ones_like(acc, dtype=bool), k=1))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0, labelsize=9)
    ax.set_frame_on(False)
    ax.set_xlabel("Evaluated task", labelpad=10)
    ax.set_ylabel("After learning task", labelpad=10)
    ax.set_title(f"LAF   /   {names[dataset]}   /   Seed {seed}", loc="left", pad=14, weight="bold")
    ax.set_title(f"ACC  {acc[-1].mean():.2f}%", loc="right", pad=14, weight="bold", color="#134e83")
    for i, j in zip(*np.tril_indices(n)):
        value = acc[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if value >= 63 else "#081c35")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.035, label="Test accuracy (%)")
    fig.savefig(output / "accuracy.png", dpi=240, bbox_inches="tight", pad_inches=0.15)
    print(f"Saved {output / 'accuracy.csv'} and {output / 'accuracy.png'}")
