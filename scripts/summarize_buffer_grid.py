"""Combine finite-sample bounds on the three global distances without midpoint imputation."""
import csv
import gzip
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.stats import beta
from scripts.scalar_drift_confidence import upper_mean

LS=(8,12,16)
PS=(.02,.2)
RS=(1,2,3,4)
TS=(0,.5,1,2,4,8,16)
METRICS=("recovery","drift","disturbance")
# At most 10,000 one-sided method/level/cell statements used in the grid.
# Each bound accounts internally for selecting Hoeffding vs empirical Bernstein.
DELTA=.05/10000


def read(name):
    with open("data/"+name+".csv") as f: return list(csv.DictReader(f))


def betting_bounds(filename, scalar):
    """Use the largest inner count in each configured cell for bounded-score tests."""
    scores=defaultdict(lambda:defaultdict(list))
    with gzip.open("data/"+filename+"_raw.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            key=(int(row["L"]),float(row["p"]),int(row["radius"]),
                 float(row["time"] if scalar else row["t"]),row.get("metric","drift"))
            scores[key][int(row["histories"])].append((float(row["lower"]),float(row["upper"])))
    scale=1 if scalar else 1.5
    for key,levels in scores.items():
        lower,upper=np.array(levels[max(levels)]).T/scale
        yield key,scale*(1-2*upper_mean((1-lower)/2,DELTA)),scale*upper_mean(upper,DELTA)


def bounds():
    grid={key:[0.,1.] for key in product(("rotation","bitflip"),LS,PS,RS,TS,METRICS)}
    def add(key,lo=0,hi=1):
        v=grid[key]
        updated=[max(v[0],lo),min(v[1],hi)]
        changed=updated!=v
        v[:]=updated
        return changed
    def cell(a):
        return int(a['L']),float(a['p']),int(a.get('radius',a.get('r'))),float(a.get('time',a.get('t')))
    def pad(se,n,span):
        # Each of two one-sided failure probabilities is DELTA/2.
        return min(span*np.sqrt(np.log(2/DELTA)/(2*n)),
                   np.sqrt(2*np.log(4/DELTA))*float(se)+7*span*np.log(4/DELTA)/(3*(n-1)))
    def cp_lo(k,n,a):
        return beta.ppf(a,k,n-k+1) if k else 0.
    def cp_hi(k,n,a):
        return beta.ppf(1-a,k+1,n-k) if k<n else 1.

    for ch,filename,q in (("rotation","observed_rotation",.5),("bitflip","observed",.3)):
        for a in read(filename):
            k=cell(a); m=a['metric']; n=int(a['n_test'])
            lo=float(a['gap'])-pad(a['se'],n,2*q if m=='disturbance' else 2)
            add((ch,*k,m),lo)
            if m=='drift':
                for channel in ("rotation","bitflip"):
                    add((channel,*k,m),lo)
    for a in read("observed_confirm"):
        n=int(a['n'])
        lo=cp_lo(int(a['positive']),n,DELTA/2)-cp_hi(int(a['negative']),n,DELTA/2)
        for ch in ("rotation","bitflip"): add((ch,*cell(a),'drift'),lo)

    for ch,fn in (("rotation","coupling_rotation"),("bitflip","coupling")):
        for a in read(fn):
            L,p,r,t=cell(a); n=int(a['n'])
            k=int(a['unmerged_xy'] if ch=='rotation' else a['unmerged'])
            if not t:
                scale=.3 if ch=="bitflip" else 1/np.sqrt(2)
                lo=scale*cp_lo(k,n,DELTA)
                hi=scale*cp_hi(k,n,DELTA)
                for m in ('recovery','disturbance'): add((ch,L,p,r,t,m),lo,hi)
                add((ch,L,p,r,t,'drift'),0,0)
            else:
                if ch=="bitflip": hi=.3*cp_hi(k,n,DELTA)
                else:
                    hi=.5*(cp_hi(k,n,DELTA/2)+np.exp(-t)*cp_hi(int(a['initial_unmerged']),n,DELTA/2))
                add((ch,L,p,r,t,'disturbance'),hi=hi)
    for fn in ("global_paths","global_paths_extended"):
        for a in read(fn):
            key=cell(a);n=int(a['n']); m=a['metric']
            lo=float(a['lower'])-pad(a['se_lower'],n,3)
            hi=float(a['upper'])+pad(a['se_upper'],n,1.5)
            add(('rotation',*key,m),lo,hi)
            if m=='drift': add(('bitflip',*key,m),lo,hi)
    for fn in ("scalar_drift","scalar_drift_refine","scalar_radius_three"):
        for a in read(fn):
            k=cell(a);n=int(a['n'])
            lo=float(a['lower_mean'])-pad(a['lower_se'],n,2)
            hi=float(a['upper_mean'])+pad(a['upper_se'],n,1)
            for ch in ("rotation","bitflip"): add((ch,*k,'drift'),lo,hi)

        for key,lo,hi in betting_bounds(fn,True):
            for ch in ("rotation","bitflip"): add((ch,*key),lo,hi)

    for fn in ("rotation_refine","rotation_holding"):
        for key,lo,hi in betting_bounds(fn,False):
            L,p,r,t,metric=key
            if metric=="drift":
                for ch in ("rotation","bitflip"): add((ch,*key),lo,hi)
            else:
                # Dephasing gives a lower bound. The initial coherent contribution
                # is TV(q,q_Y)/2 = D_rotation(0)/sqrt(2). A core event kills it.
                initial=grid["rotation",L,p,r,0,"disturbance"][1]
                add(("rotation",*key),lo,hi+np.exp(-t)*initial/np.sqrt(2))

    # Both perturbations share the same undisturbed state. Carry any bound
    # obtained by a triangle inequality for one channel to the other channel.
    for L,p,r in product(LS,PS,RS):
        changed=True
        while changed:
            changed=False
            for t in TS:
                intervals=[grid[ch,L,p,r,t,'drift'] for ch in ('rotation','bitflip')]
                lower=max(v[0] for v in intervals)
                upper=min(v[1] for v in intervals)
                for ch in ('rotation','bitflip'):
                    changed |= add((ch,L,p,r,t,'drift'),lower,upper)
            for ch in ('rotation','bitflip'):
                for t in TS:
                    lo=max(grid[ch,L,p,r,u,'disturbance'][0] for u in TS if u>=t)
                    hi=min(grid[ch,L,p,r,u,'disturbance'][1] for u in TS if u<=t)
                    changed |= add((ch,L,p,r,t,'disturbance'),lo,hi)
                    for m in METRICS:
                        a,b=[grid[ch,L,p,r,t,j] for j in METRICS if j!=m]
                        changed |= add((ch,L,p,r,t,m),max(a[0]-b[1],b[0]-a[1]),a[1]+b[1])
    if any(lo>hi+1e-10 for lo,hi in grid.values()):
        raise ArithmeticError("inconsistent simultaneous limits; inspect data")
    return grid


def export(grid):
    with open("data/buffer_distance_limits.csv","w") as f:
        w=csv.writer(f);w.writerow("channel L p radius t metric global_lower global_upper".split())
        for k,v in grid.items():w.writerow([*k,*v])
    with open("data/buffer_radius_thresholds.csv","w") as f:
        w=csv.writer(f);w.writerow("channel p L tolerance times requirement radius_statuses least_not_excluded smallest_certified".split())
        for ch,p,L,eps,times,which in product(("rotation","bitflip"),PS,LS,(.05,.10,.20,.25),((4,8),(8,16),(4,8,16),(16,)),("target","disturbance","all")):
            metrics={"target":METRICS[:2],"disturbance":METRICS[2:],"all":METRICS}[which]
            statuses=[]
            for r in RS:
                ranges=[grid[ch,L,p,r,t,m] for t in times for m in metrics]
                statuses.append("fail" if max(v[0] for v in ranges)>eps else
                                "pass" if max(v[1] for v in ranges)<=eps else "open")
            first=next((r for r,status in zip(RS,statuses) if status!="fail"),">4")
            high=next((r for r,status in zip(RS,statuses) if status=="pass"),"")
            w.writerow([ch,p,L,eps," ".join(map(str,times)),which," ".join(statuses),first,high])
    # Simultaneous input limits also cover tolerances chosen after inspecting the grid.
    # For r>=2 the exact minimum is r throughout [peak_upper, smaller_peak_lower).
    with open("data/buffer_holding_peaks.csv","w") as f:
        w=csv.writer(f)
        w.writerow("channel p L radius peak_lower peak_upper smallest_lower_at_smaller_radius".split())
        for ch,p,L in product(("rotation","bitflip"),PS,LS):
            previous=[]
            for r in RS:
                pairs=[grid[ch,L,p,r,t,m] for t in (4,8) for m in ("recovery","drift")]
                lower=max(lo for lo,_ in pairs)
                upper=max(hi for _,hi in pairs)
                w.writerow([ch,p,L,r,lower,upper,min(previous) if previous else ""])
                previous.append(lower)


def figures(grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
    c=("#166269","#9b4d24","#594788")
    for m,title in zip(METRICS,("Recovery error","Stationary-input drift","Isolated disturbance")):
        fig,axes=plt.subplots(2,3,figsize=(9.2,5.6),sharex=True,sharey=True,layout="constrained")
        for i,p in enumerate(PS):
            for j,L in enumerate(LS):
                ax=axes[i,j]
                for k,t in enumerate((4,8,16)):
                    x=np.arange(1,5)+(k-1)*.21
                    lo,hi=np.array([grid['rotation',L,p,r,t,m] for r in RS]).T
                    ax.vlines(x,lo,hi,colors=c[k],lw=2.2,label=f"$t={t}$")
                    ax.scatter(x,hi,c=c[k],marker="_",s=46)
                    ax.scatter(x,lo,c=c[k],marker="_",s=46)
                ax.set_title(f"$L={L}$,  $p={p:g}$",loc='left')
                ax.axhline(.05,color=".45",ls=":",lw=1)
                ax.set_ylim(-.012,1.015 if m!='disturbance' else .62)
                ax.set_xticks(RS)
                ax.grid(axis='y',alpha=.15)
                if i==1:ax.set_xlabel("Buffer radius $r$")
                if j==0:ax.set_ylabel("Global trace distance")
        axes[0,0].legend(loc="best",fontsize=8,ncol=3,frameon=False,handlelength=.9)
        fig.suptitle(title+" after a single-edge Y rotation" if m!="drift" else "Stationary-input drift under the fixed buffered bath",
                     fontsize=14,fontweight="semibold")
        fig.supxlabel("Vertical intervals give simultaneous 95% lower and upper limits. Dotted line marks tolerance 0.05.",fontsize=9)
        for ext in ("pdf","png"):fig.savefig(f"figures/buffer_global_{m}.{ext}",dpi=210)
        plt.close(fig)
    # Radius classification at a shared tolerance and two holding-time checkpoints.
    fig,axes=plt.subplots(1,2,figsize=(7.7,3.0),layout="constrained")
    from matplotlib.colors import ListedColormap
    colors=ListedColormap(["#ad583e","#ecebe4","#21776c"])
    for j,p in enumerate(PS):
        ax=axes[j];code=np.empty((3,4),int)
        for a,L in enumerate(LS):
            for b,r in enumerate(RS):
                intervals=[grid["rotation",L,p,r,t,m] for t in (4,8) for m in ("recovery","drift")]
                code[a,b]=0 if max(x[0] for x in intervals)>.05 else 2 if max(x[1] for x in intervals)<=.05 else 1
        ax.imshow(code,cmap=colors,vmin=0,vmax=2,aspect="auto")
        ax.set(xticks=range(4),xticklabels=RS,yticks=range(3),yticklabels=LS,
               xlabel="Buffer radius $r$",ylabel="Lattice size $L$",title=f"$p_X=p_Z={p:g}$")
        for a,b in np.ndindex(code.shape):
            ax.text(b,a,["Fails","Open","Passes"][code[a,b]],ha="center",va="center",
                    color='black' if code[a,b]==1 else 'white',fontsize=9)
    fig.suptitle("Target accuracy at both $t=4$ and $t=8$, tolerance 0.05",fontsize=12)
    for ext in ('pdf','png'):fig.savefig(f"figures/buffer_radius_decisions.{ext}",dpi=210)
    plt.close(fig)


if __name__=="__main__":
    expected={"observed":504,"observed_rotation":504,"observed_confirm":9,
              "coupling":168,"coupling_rotation":168,"global_paths":576,
              "global_paths_extended":288,"scalar_drift":42,"scalar_drift_refine":18,
              "scalar_radius_three":6,"rotation_refine":60,"rotation_holding":24}
    for filename,count in expected.items():
        if len(read(filename))!=count:
            raise ValueError(f"{filename}.csv is incomplete (expected {count} rows)")
    g=bounds()
    export(g)
    figures(g)
