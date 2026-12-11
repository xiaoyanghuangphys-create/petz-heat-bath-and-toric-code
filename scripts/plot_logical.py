"""Logical sector spectra and Rayleigh quotients from deterministic data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rows = list(csv.DictReader(Path("data/logical.csv").open()))
    fig, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    def select(p, r):
        return sorted((z for z in rows if z["shifted"]=="X" and float(z["p_shift"])==p
                       and float(z["p_phase"])==r), key=lambda z:int(z["L"]))
    for pair, key, fmt, color, label in (
        ((.5, .5), "sector_min", "s-", "#815b94", "Sector minimum, (0.5, 0.5)"),
        ((.495,.02), "rayleigh", "^--", "#b15e21", "Dressed Pauli, (0.495, 0.02)"),
        ((.5,.02), "sector_min", "o-", "#146578", "Sector minimum, (0.5, 0.02)"),
    ):
        selected = select(*pair)
        ax.plot([int(z["L"]) for z in selected], [float(z[key]) for z in selected],
                fmt, color=color, linewidth=1.8, markersize=6, label=label)
    ax.set(xlabel="Linear size $L$", ylabel="Rate per unit time", xticks=[2,3,4], yscale="log")
    ax.grid(axis="y", which="major", alpha=.24)
    ax.legend(frameon=False, fontsize=8)
    for extension in ("pdf","png"):
        fig.savefig(Path("figures") / f"logical_sector.{extension}", dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
