"""Stationary-input global drift upper bounds by path relative entropy and initial trace speed."""
import csv
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import logit
from scipy.stats import binom
from src.buffer_oracle import BufferOracle
from src.oracle import Lattice
from src.dynamics import ball
from src.path_kl import exact_keeps
from src.cmi import binary_kl
from src.pfaffian import log_probability
from scripts.run_stratified_cmi import sample_stratum


def run():
    cfg=json.loads(Path("configs/path_kl.json").read_text())
    raw=open("data/path_kl_outer.csv","w",newline="")
    outer=csv.writer(raw)
    outer.writerow("L p radius sample kl speed".split())
    f=open("data/path_kl_bounds.csv","w",newline="")
    wr=csv.writer(f)
    wr.writerow("L p radius n time cmi cmi_se speed speed_se pinsker_plugin speed_plugin best_plugin pinsker_upper_normal95 speed_upper_normal95 kl_empiricalbernstein_upper95 seconds".split())
    sf=open("data/path_kl_strata.csv","w",newline="")
    sw=csv.writer(sf)
    sw.writerow("L species p radius stratum weight n mean variance max_sample seed".split())
    for L0,n in cfg["sizes_samples"].items():
        L=int(L0)
        lat=Lattice(L)
        edges=np.arange(lat.N,dtype=np.int32)
        for p in cfg["rates"]:
            start=time.perf_counter()
            seed=cfg["seed"]+L*10000+round(p*1000)
            rng=np.random.default_rng(seed)
            reps=rng.random((n,2,lat.N))<p
            # Cache only measurements, rebuilding one physical patch plan at a time.
            keep=np.empty(reps.shape)
            for i in range(n):
                for j,sp in enumerate(("X","Z")):
                    keep[i,j]=exact_keeps(L,sp,reps[i,j],p)
            for r in cfg["radii"]:
                local=np.empty_like(keep)
                for j,sp in enumerate(("X","Z")):
                    plan=BufferOracle(lat,sp,p,r)
                    for i in range(n):
                        local[i,j]=plan.keep(edges,np.broadcast_to(reps[i,j],(lat.N,lat.N)))
                    del plan
                # Conditional KL summed over species and averaged over all edges.
                a=binary_kl(logit(keep),logit(local)).sum(axis=1).mean(axis=1)
                # q'(s)/q(s) under one buffered edge = product of conditional mass ratios.
                b=.5*np.abs(((local/keep).prod(axis=1)-1).sum(axis=1))
                for i in range(n): outer.writerow([L,p,r,i,a[i],b[i]])
                raw.flush()
                kl,se=a.mean(),a.std(ddof=1)/np.sqrt(n)
                speed,sse=b.mean(),b.std(ddof=1)/np.sqrt(n)
                K=(1-p)/p
                B=2*(1-2*p)*np.log(K)
                # Maurer-Pontil empirical Bernstein, 1-sided; a lies in [0, B].
                logd=np.log(2/.05)
                eb=min(B,kl+np.sqrt(2*logd)*se+7*B*logd/(3*(n-1)))
                for t in cfg["times"]:
                    pins=lambda x: min(1.,np.sqrt(lat.N*t*x/2))
                    fast=lambda x: min(1.,t*x)
                    wr.writerow([L,p,r,n,t,kl,se,speed,sse,pins(kl),fast(speed),min(pins(kl),fast(speed)),
                                 pins(kl+1.645*se),fast(speed+1.645*sse),pins(eb),time.perf_counter()-start])
                f.flush()
            print("all-edge",L,p,time.perf_counter()-start,flush=True)
        p=.02
        m=cfg["ll_per_stratum"][L0]
        core=lat.edge(L//2,L//2,0)
        near=np.array(sorted(set(ball(lat,core,2))-{core}))
        for j,sp in enumerate(("X","Z")):
            levels=[]
            for s in range(5):
                counts=np.arange(len(near)+1)
                selected=counts[counts>=4] if s==4 else counts[s:s+1]
                mass=binom.pmf(selected,len(near),p)
                seed=cfg["seed"]+L*1000+j*10+s
                rng=np.random.default_rng(seed)
                bs,_=sample_stratum(rng,lat,p,core,near,selected,mass/mass.sum(),m)
                logs=[]
                for b in bs:
                    alt=b.copy();alt[core]^=True
                    logs.append(log_probability(L,sp,b,p)-log_probability(L,sp,alt,p))
                levels.append((s,mass.sum(),bs,np.array(logs),seed))
            for r in cfg["radii"]:
                plan=BufferOracle(lat,sp,p,r)
                for s,weight,bs,logs,seed in levels:
                    q=plan.keep(np.full(m,core),bs)
                    a=binary_kl(logs,logit(q))
                    sw.writerow([L,sp,p,r,s,weight,m,a.mean(),a.var(ddof=1),a.max(),seed])
                del plan
                sf.flush()
        print("strata",L,flush=True)
    raw.close();f.close();sf.close()


if __name__=="__main__": run()
