"""Low-noise annular CMI; standard errors reflect observed physical samples."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rows=list(csv.DictReader(Path('data/cmi_stratified.csv').open()))
    fig,(ax,fx)=plt.subplots(1,2,figsize=(8.0,3.6),layout="constrained",gridspec_kw={"width_ratios":[1.4,1]})
    for L,style,clr in ((16,"o-","#165d72"),(24,"s--","#af6026")):
        radius=[]
        cmi=[]
        errs=[]
        concentration=[]
        for r in range(1,1+L//4):
            pair=[z for z in rows if int(z["L"])==L and int(z["radius"])==r]
            mean=sum(float(z["estimate"]) for z in pair)
            se=np.linalg.norm([float(z["standard_error"]) for z in pair])
            peak=max(float(z["largest_single_weighted_contribution"]) for z in pair)
            radius.append(r)
            cmi.append(mean)
            errs.append(se)
            concentration.append(100*peak/mean)
        ax.errorbar(radius,cmi,yerr=errs,fmt=style,capsize=3,label=f"$L={L}$",color=clr)
        fx.plot(radius,concentration,style,color=clr,label=f"$L={L}$")
    ax.set(yscale="log",ylabel="Conditional mutual information (nats)")
    fx.set(ylabel="Largest sample's share (%)",ylim=(0,None))
    for a in (ax,fx):
        a.set(xlabel="Buffer radius $r$", xticks=range(1,7))
        a.grid(axis='y',alpha=.22)
    ax.legend(frameon=False,fontsize=9)
    for ext in ("pdf","png"):
        fig.savefig(f"figures/cmi_stratified.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
