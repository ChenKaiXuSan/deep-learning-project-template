"""Write predictions and metrics to disk."""

import csv
from pathlib import Path

import numpy as np
import torch


def save_predictions(outputs: list[dict[str, torch.Tensor]], path: Path) -> None:
    """Save one row per test sample: index, label, pred and class probabilities."""
    index, label, prob = (
        torch.cat([batch[key] for batch in outputs]).cpu() for key in ("index", "label", "prob")
    )
    prob = prob.float().numpy()  # numpy has no bfloat16
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label", "pred"] + [f"prob_{c}" for c in range(prob.shape[1])])
        for i, y, p in zip(index.tolist(), label.tolist(), prob):
            writer.writerow([i, y, int(p.argmax())] + [f"{v:.6f}" for v in p])


def save_summary(
    results: dict[int, dict[str, float]], path: Path
) -> dict[str, tuple[float, float]]:
    """Save the test metrics of every fold, with their mean and standard deviation."""
    names = list(next(iter(results.values())))
    table = np.array([[metrics[name] for name in names] for metrics in results.values()])
    mean = table.mean(axis=0)
    std = table.std(axis=0, ddof=1) if len(table) > 1 else np.zeros(len(names))

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["fold"] + names)
        for fold, row in zip(results, table):
            writer.writerow([fold] + [f"{v:.4f}" for v in row])
        writer.writerow(["mean"] + [f"{v:.4f}" for v in mean])
        writer.writerow(["std"] + [f"{v:.4f}" for v in std])

    return {name: (float(m), float(s)) for name, m, s in zip(names, mean, std)}
