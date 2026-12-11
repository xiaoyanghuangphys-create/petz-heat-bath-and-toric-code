"""Draw the time series of simultaneous global distance bounds for a single-edge Y rotation."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIZES = (8, 12, 16)
RATES = (0.02, 0.20)
RADII = (1, 2, 3, 4)
TIMES = (0, 0.5, 1, 2, 4, 8, 16)
COLORS = ("#146278", "#b15a19", "#754798")
TITLES = {
    "recovery": "Recovery error following a single-edge Y rotation",
    "drift": "Drift of the undisturbed target",
    "disturbance": "Distance between the perturbed and undisturbed evolutions",
}


def read_bounds(path):
    bounds = {}
    with path.open(newline="") as f:
        for v in csv.DictReader(f):
            if v["channel"] != "rotation":
                continue
            key = v["metric"], float(v["p"]), int(v["radius"]), int(v["L"]), float(v["t"])
            lo, hi = float(v["global_lower"]), float(v["global_upper"])
            if key in bounds or not (0 <= lo <= hi <= 1):
                raise ValueError(f"Invalid or duplicate bound at {key}: {lo}, {hi}")
            bounds[key] = lo, hi
    return bounds


def plot_metric(bounds, metric):
    fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(11.8,6.25))
    fig.subplots_adjust(left=.092, right=.987, top=.80, bottom=.15, hspace=.16, wspace=.10)
    for row,p in enumerate(RATES):
        for col,r in enumerate(RADII):
            ax = axes[row,col]
            ax.set_xscale("function", functions=(np.log1p, np.expm1))
            ax.set_xlim(-.22, 19.5)
            # Square-root spacing expands the interval around the requested tolerance.
            ax.set_yscale("function", functions=(lambda y: np.sqrt(np.maximum(y,0)), np.square))
            ax.set_ylim(0, 1.03)
            ax.set_xticks(TIMES, ["0", "0.5", "1", "2", "4", "8", "16"])
            yticks = (0, .05, .20, .50, 1.)
            ax.set_yticks(yticks, ["0", "0.05", "0.20", "0.50", "1"])
            ax.grid(axis="y", color=".89", lw=.7)
            ax.grid(axis="x", color=".94", lw=.65)
            ax.axhline(.05, color=".23", lw=1., ls=(0,(2,2)), zorder=2)
            if row == 0:
                ax.set_title(rf"$r = {r}$", fontsize=12, pad=7)
            if col == 0:
                ax.set_ylabel(rf"$p_X=p_Z={p:.2f}$" + "\nGlobal trace distance", fontsize=10)
            ax.tick_params(labelsize=8, length=2, color=".55")
            for i,(L,color) in enumerate(zip(SIZES,COLORS)):
                lo,hi = np.array([bounds[metric,p,r,L,t] for t in TIMES]).T
                # Move each size horizontally by a fixed display distance.
                # All three intervals refer to the same underlying observation time.
                shift = ScaledTranslation((i-1)*4.2/72, 0, fig.dpi_scale_trans)
                transform = ax.transData + shift
                ax.vlines(TIMES, lo, hi, lw=1.8, colors=color, transform=transform, zorder=3)
                for ends in (lo,hi):
                    ax.plot(TIMES, ends, ls="none", marker="_", ms=3.6, mew=1.25,
                            color=color, transform=transform, clip_on=False, zorder=4)
    handles = [Line2D([],[],color=c,marker="|",ls="none",ms=12,mew=2.5,
                      label=rf"$L={L}$") for c,L in zip(COLORS,SIZES)]
    handles.append(Line2D([],[],color=".23",lw=1.,ls=(0,(2,2)),label="Tolerance 0.05"))
    fig.suptitle(TITLES[metric], x=.092, y=.976, ha="left", fontsize=16, fontweight="semibold")
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.086,.925),frameon=False,
               ncols=4,columnspacing=1.6,handlelength=1.6,fontsize=10)
    fig.text(.54,.085,r"Time $t$ in updates per edge (logarithmic spacing in $1+t$)",
             ha="center", fontsize=10)
    fig.text(.54,.028,"Bars span simultaneous 95% limits on a square-root distance scale. "
             "Sizes are offset within each sampled time.", ha="center",fontsize=9,color=".25")
    for extension in ("pdf","png"):
        fig.savefig(ROOT/"figures"/f"buffer_time_{metric}.{extension}", dpi=210)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":".70","axes.linewidth":.7})
    bounds=read_bounds(ROOT/"data"/"buffer_distance_limits.csv")
    for metric in TITLES:
        plot_metric(bounds, metric)


if __name__=="__main__":
    main()
