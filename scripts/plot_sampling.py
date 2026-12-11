"""Rebuild the trajectory, replica, spatial drift and block-bias panels."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def data(stem):
    with open("data/"+stem+".csv") as f:
        return list(csv.DictReader(f))


def select(rows, **keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]


def series(ax, rows, label, color, marker, xkey="t"):
    x = np.array([float(r[xkey]) for r in rows])
    y = np.array([float(r["mean"]) for r in rows])
    err = np.array([float(r["se"]) for r in rows])
    ax.errorbar(x,y,yerr=1.96*err,color=color,marker=marker,markersize=4.5,
                linewidth=1.3,elinewidth=1,capsize=2.5,label=label)


def main():
    plt.rcParams.update({"pdf.fonttype":42,"font.size":9,"axes.labelsize":9,
                         "axes.titlesize":10,"legend.fontsize":8,"axes.spines.top":False,
                         "axes.spines.right":False})
    colors = ("#12618a","#c24c20","#426f43")
    f,axs=plt.subplots(2,2,figsize=(8.4,6),constrained_layout=True)
    base=data("sampling")
    large=data("sampling_large")
    drift=data("sampling_drift")
    nested=data("nested_trace")
    ax=axs[0,0]
    for L,source,c,m in zip((4,6),(base,large),colors,("o","s")):
        rows=select(source,L=L,px=.495,pz=.02,radius="exact",channel="reset",metric="edge_Z")
        series(ax,[r for r in rows if float(r["t"])<=1],f"$L={L}$",c,m)
    ax.set(title="A   Local reset, asymmetric exact bath",ylabel=r"Reset-edge $\langle Z_e\rangle$",xlabel="Time per edge")
    ax.legend(frameon=False)

    ax=axs[0,1]
    for r,c,m in zip(("exact","1"),colors,("o","s")):
        rows=select(base,L=4,px=.2,pz=.2,radius=r,channel="rotation",metric="E2_squared")
        series(ax,rows,"Exact, 2 walks" if r=="exact" else "$r=1$, 2 walks",c,m)
    high=select(data("sampling_replicas"),radius="exact",channel="rotation",metric="E2_squared")
    series(ax,high,"Exact, 16 walks",colors[2],"^")
    ax.axhline(0,color="0.45",ls=":",lw=.8)
    ax.set_yscale("symlog",linthresh=.006)
    ax.set_yticks([-.01,0,.01,.1],labels=["−0.01","0","0.01","0.1"])
    ax.set(title="B   Global replica estimates, $L=4$",ylabel=r"Signed estimate of $E_2^2$",
           xlabel="Time per edge")
    ax.legend(frameon=False,loc="upper right")

    ax=axs[1,0]
    for r,c,m in zip(("1","2"),colors,("o","s")):
        rows=select(drift,L=8,px=.02,radius=r,channel="identity",metric="mean_plaquette")
        series(ax,rows,f"$r={r}$",c,m)
    ax.axhline(.96**4,color="0.30",ls="--",lw=1,label="Target")
    ax.set(title="C   Stationary input, $L=8$ low noise",ylabel=r"Mean plaquette $\langle B_f\rangle$",
           xlabel="Time per edge")
    ax.legend(frameon=False,ncol=3,loc="center right")

    ax=axs[1,1]
    for L,c,m in zip((2,4),colors,("o","s")):
        rows=select(nested,L=L,radius="exact",channel="rotation")
        series(ax,rows,f"$L={L}$",c,m,"n_inner")
    true=float(select(nested,L=2,radius="exact",channel="rotation")[0]["deterministic"])
    ax.axhline(true,color=colors[0],ls="--",lw=1,label="$D$, exact $L=2$")
    ax.set_xscale("log",base=2)
    ax.set_xticks([4,16,64],labels=["4","16","64"])
    ax.set(title="D   Trace-norm bias, $t=0.5$",ylabel="Mean sampled block trace distance",
           xlabel="Inner walks per matrix entry")
    ax.legend(frameon=False)
    for i,ax in enumerate(axs.flat):
        ax.grid(axis="y",alpha=.14,lw=.7)
        ax.set_axisbelow(True)
        ax.title.set_ha("left")
        ax.title.set_x(0)
    for ext in ("pdf","png"):
        f.savefig(Path("figures")/("sampling."+ext),dpi=250)
    plt.close(f)


if __name__=="__main__":
    main()
