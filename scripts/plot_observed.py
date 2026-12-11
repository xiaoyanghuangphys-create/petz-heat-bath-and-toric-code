"""Global trace-distance witnesses and paired coupling upper bounds for the X-flip channel."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    data=Path("data")
    tests=load_csv(data/"observed.csv")
    upper=load_csv(data/"observed_paths.csv")
    confirmed=load_csv(data/"observed_confirm.csv")
    initial=load_csv(data/"observed_initial.csv")
    upper_index={(int(a["L"]),float(a["p"]),int(a["radius"]),float(a["time"])):float(a["upper_pointwise95"]) for a in upper}
    initial_index={(int(a["L"]),float(a["p"])):float(a["D"]) for a in initial}
    colors=["#2f436c","#18847d","#b16a14","#a33b71"]
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
    for metric,label in (("recovery","Perturbed input against target"),
                         ("drift","Stationary input against target"),
                         ("disturbance","Perturbed against stationary input")):
        fig,axes=plt.subplots(2,3,figsize=(10,5.55),sharex=True,sharey="row",layout="constrained")
        for ip,p in enumerate((.02,.2)):
            for j,L in enumerate((8,12,16)):
                ax=axes[ip,j]
                ax.set_title(f"$L={L}$,  $p={p:.2f}$",loc="left")
                for r,c in enumerate(colors,start=1):
                    rows=sorted((v for v in tests if v["metric"]==metric and
                                 (int(v["L"]),float(v["p"]),int(v["r"]))==(L,p,r)),
                                key=lambda v:float(v["t"]))
                    if len(rows)!=7: raise ValueError("incomplete observed data")
                    x=np.array([float(v["t"]) for v in rows])
                    gap=np.array([float(v["gap"]) for v in rows])
                    err=np.array([float(v["se"]) for v in rows])
                    ax.errorbar(x,gap,yerr=1.96*err,color=c,lw=1,ms=3,marker="o",label=f"$r={r}$")
                    if metric=="drift" and p==.2:
                        for probe in confirmed:
                            if int(probe["L"])==L and int(probe["r"])==r:
                                ax.errorbar(float(probe["t"]),float(probe["gap"]),
                                            yerr=1.96*float(probe["se"]),fmt="D",ms=5,
                                            markerfacecolor="white",markeredgecolor=c,
                                            color=c,capsize=2,zorder=4)
                    if metric=="disturbance":
                        cap=[upper_index[L,p,r,i] for i in x]
                        ax.plot(x,cap,"--",c=c,lw=1,alpha=.90)
                if metric!="drift":
                    ax.scatter([0],[initial_index[L,p]],s=33,marker="*",c="black",zorder=4)
                ax.axhline(0,color="0.55",lw=.6)
                ax.set_xscale("symlog",linthresh=.55,base=2)
                ax.set_xticks([0,1,2,4,8,16],[0,1,2,4,8,16])
                ax.grid(axis="y",alpha=.17)
                if j==0: ax.set_ylabel("Signed probability difference")
                if ip==1: ax.set_xlabel("Time (events per edge)")
        axes[0,0].legend(ncol=2,loc="best",fontsize=8,frameon=False)
        if metric=="disturbance":
            ax=axes[1,2]
            ax.legend(handles=[Line2D([],[],c=".25",label="Binary measurement"),
                               Line2D([],[],ls="--",c=".25",label="Coupling upper 95%")],
                      loc="upper right",frameon=False,fontsize=8)
        if metric=="drift":
            axes[1,0].legend(handles=[Line2D([],[],ls="",marker="D",markerfacecolor="white",
                                                 c=".25",label="16,384 paths at $t=8$")],
                             loc="upper left",frameon=False,fontsize=8)
        suffix="whole-label binary measurements" if metric=="drift" else "single-edge X-flip channel"
        fig.suptitle(label+"  ·  "+suffix,fontsize=13,fontweight="semibold")
        for ext in ("pdf","png"):fig.savefig(f"figures/observed_{metric}.{ext}",dpi=215)
        plt.close(fig)


if __name__=="__main__":
    main()
