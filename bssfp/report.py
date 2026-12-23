"""Metrics, tables and image panels shared by all scripts."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VOID_FRACTION = 0.10        # signal void: below 10% of the ideal reference


def cov(values):
    return float(np.std(values) / np.mean(values))


def measure(magnitude, ideal):
    """Uniformity metrics of ROI magnitudes, relative to the ideal reference."""
    rel = np.asarray(magnitude) / ideal
    return {"CoV": cov(rel), "void_fraction": float(np.mean(rel < VOID_FRACTION)),
            "mean_rel_ideal": float(rel.mean()), "min_rel_ideal": float(rel.min())}


def sum_of_squares(a, b):
    return np.hypot(np.abs(a), np.abs(b))


def wrap(angle):
    return np.angle(np.exp(1j * np.asarray(angle)))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def save_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    keys = list(rows[0])
    text = [[f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys] for r in rows]
    width = [max(len(k), *(len(t[i]) for t in text)) for i, k in enumerate(keys)]
    for line in [keys] + text:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(line, width)))


def panel(ax, values, mask, title, cmap="gray", vmin=0.0, vmax=1.4, label=None):
    """Show ROI values as an image, blank outside the phantom."""
    image = np.full(mask.shape, np.nan)
    image[mask] = values
    handle = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if label:
        plt.colorbar(handle, ax=ax, fraction=0.046, pad=0.03, label=label)
    return handle


def save_figure(fig, path):
    fig.savefig(path, dpi=180)
    plt.close(fig)
