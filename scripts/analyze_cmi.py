"""Pointwise intervals and paired-radius fits. Reuse the stored disorder-level data."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {8:"#206779",12:"#8470aa",16:"#c36730",24:"#638344",32:"#444955"}
RATES = (.02,.06,.109,.2)
FLOOR = 1.e-20  # Conservative display cutoff for subtraction of extensive float64 log probabilities.


def write(name,fields,rows):
    with Path("data",name).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def load():
    data=defaultdict(dict)
    for v in csv.DictReader(open("data/cmi_outer.csv")):
        key=int(v["L"]),float(v["p"]),v["species"]
        data[key].setdefault(int(v["radius"]),[]).append(float(v["kl"]))
    return {k:np.array([v[r] for r in sorted(v)]).T for k,v in data.items()}


def fit(r,mu):
    log=np.log(mu)
    slope,intercept=np.polyfit(r,log,1)
    b,a=np.polyfit(np.log(r),log,1)
    return -1/slope,np.sqrt(np.mean((log-(slope*r+intercept))**2)),np.sqrt(np.mean((log-(b*np.log(r)+a))**2))


def main():
    data=load()
    rng=np.random.default_rng(277562)
    points={}
    fits=[]
    pairs=[]
    for L in sorted({k[0] for k in data}):
        for px,pz in [(p,p) for p in RATES+(.495,)]+[(.02,.495),(.495,.02),(.06,.2),(.2,.06)]:
            x,z=data[L,px,"X"],data[L,pz,"Z"]
            n=len(x)
            # Independent draws across species. Within a species each draw carries its whole radial profile.
            boot=sum(a[rng.integers(0,n,(1500,n))].mean(axis=1) for a in (x,z))
            mean=x.mean(axis=0)+z.mean(axis=0)
            low,high=np.quantile(boot,[.025,.975],axis=0)
            ess=np.minimum(*[(a.sum(axis=0)/np.maximum(1.e-300,np.linalg.norm(a,axis=0)))**2 for a in (x,z)])
            for i,m in enumerate(mean):
                pairs.append([L,px,pz,i+1,n,m,low[i],high[i],ess[i]])
            if px!=pz: continue
            points[L,px]=mean,low,high,ess
            for last in (4,6):
                if len(mean)<last or np.any(mean[:last]<FLOOR) or min(ess[:last])<8: continue
                r=np.arange(1,last+1)
                length,rmse_e,rmse_p=fit(r,mean[:last])
                slopes=np.polyfit(r,np.log(boot[:,:last]).T,1)[0]
                if np.quantile(slopes,.975)>=0: continue
                lo,hi=np.quantile(-1/slopes,[.025,.975])
                fits.append([L,px,1,last,length,lo,hi,rmse_e,rmse_p,min(ess[:last])])
    write("cmi_pairs.csv","L px pz radius n_per_species cmi lo95 hi95 min_species_ess",pairs)
    write("cmi_fits.csv","L p first last xi lo95 hi95 exp_log_rmse power_log_rmse min_species_ess",fits)
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"xtick.direction":"out","ytick.direction":"out"})
    for logx in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(8,5.8),sharex=True,layout="constrained")
        for ax,p in zip(axes.flat,RATES):
            for L,color in COLORS.items():
                mu,lo,hi,ess=points[L,p]
                r=np.arange(1,len(mu)+1)
                ax.plot(r,mu,c=color,lw=1,alpha=.85,label=f"$L={L}$")
                ax.vlines(r,np.maximum(lo,FLOOR),hi,color=color,lw=.85)
                for mask,face in ((ess>=8,color),(ess<8,"white")):
                    ax.scatter(r[mask],mu[mask],facecolors=face,edgecolors=color,s=21,zorder=3)
            ax.set_yscale("log")
            if logx: ax.set_xscale("log")
            ax.set_xticks(range(1,7),list(map(str,range(1,7))))
            ax.grid(axis="y",alpha=.18)
            ax.set_title(f"$p_X=p_Z={p:g}$",loc="left")
        for ax in axes[-1]: ax.set_xlabel("Buffer radius $r$ (edge steps)")
        for ax in axes[:,0]: ax.set_ylabel("Conditional mutual information (nats)")
        axes[0,0].legend(ncol=2,fontsize=8,frameon=False)
        name="cmi_loglog" if logx else "cmi"
        for ext in ("pdf","png"): fig.savefig(f"figures/{name}.{ext}",dpi=210)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.8,3.3),layout="constrained")
    with open("data/cmi_stratified_fits.csv") as rows:
        for v in csv.DictReader(rows):
            if v["family"] == "exponential" and (v["r_min"],v["r_max"]) == ("1","4"):
                xi, se = float(v["length_if_exp"]),float(v["length_se_if_exp"])
                fits.append([int(v["L"]),.02,1,4,xi,xi-1.96*se,xi+1.96*se])
    for L,color in COLORS.items():
        vals=sorted([v[:7] for v in fits if v[0]==L and v[3]==4],key=lambda v:v[1])
        if vals:
            p,mu,lo,hi=np.array(vals)[:,[1,4,5,6]].T
            ax.errorbar(p,mu,yerr=[mu-lo,hi-mu],c=color,marker="o",label=f"$L={L}$",capsize=3)
    ax.set(xlabel="Independent noise rate $p_X=p_Z$",ylabel="Effective length (edge steps)",
           title="Exponential slope over radii 1–4")
    ax.legend(frameon=False)
    for ext in ("pdf","png"): fig.savefig(f"figures/cmi_length.{ext}",dpi=210)
    plt.close(fig)


if __name__=="__main__":
    main()
