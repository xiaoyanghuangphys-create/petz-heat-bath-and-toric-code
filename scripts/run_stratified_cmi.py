"""Bounded-core CMI from physical errors stratified by nearby fault count."""
import csv
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

from src.cmi import binary_kl, exact_cmi, patch_log_ratio
from src.dynamics import ball
from src.oracle import Lattice, table
from src.pfaffian import log_probability


def sample_stratum(rng, lat, p, edge, nearby, allowed, probabilities, n):
    b = rng.random((n,lat.N)) < p
    b[:,nearby] = False
    # KL on a binary orbit is independent of which of its two labels represents
    # that orbit. We may fix the central physical error without changing it.
    b[:,edge] = False
    k = rng.choice(allowed,size=n,p=probabilities)
    for i,count in enumerate(k):
        if count:
            b[i, rng.choice(nearby,size=count,replace=False)] = True
    return b, k


def sample_task(job):
    L, sp, p, radius, stratum, n, seed = job
    ts = time.perf_counter()
    lat = Lattice(L)
    edge = lat.edge(L//2,L//2,0)
    near = np.array(sorted(set(ball(lat,edge,2))-{edge}))
    counts = np.arange(len(near)+1)
    keep = (counts==stratum) if stratum < 4 else (counts>=4)
    allowed = counts[keep]
    mass = binom.pmf(allowed,len(near),p)
    w = mass.sum()
    rng = np.random.default_rng(seed)
    raw = []
    if L<=4:
        idx = np.arange(1<<lat.m)
        mate = idx ^ lat.columns[sp][edge]
        q = table(lat,sp,p)
        a = np.log(q/q[mate])
        local = []
        for r in range(1,radius+1):
            qlocal = table(lat,sp,p,ball(lat,edge,r))
            local.append(np.log(qlocal/qlocal[mate]))
    for j in range(0,n,16):
        b,k = sample_stratum(rng,lat,p,edge,near,allowed,mass/w,min(n-j,16))
        if L<=4:
            labels = [lat.label(sp,sum(1<<e for e in np.flatnonzero(row).tolist())) for row in b]
            full = a[labels]
        else:
            full = []
            for row in b:
                alt = row.copy()
                alt[edge] ^= True
                full.append(log_probability(L,sp,row,p)-log_probability(L,sp,alt,p))
            full = np.array(full)
        for r in range(1,radius+1):
            buf = local[r-1][labels] if L<=4 else patch_log_ratio(lat,sp,p,b,edge,r)
            kl = binary_kl(full,buf)
            raw.extend((r,j+i,k[i],val) for i,val in enumerate(kl))
    by_r = np.empty((radius,n))
    for r,j,_,v in raw:
        by_r[r-1,j] = v
    summary = []
    for r,a in enumerate(by_r,1):
        summary.append(dict(L=L,species=sp,p=p,radius=r,stratum=stratum,nearby=len(near),n=n,
                            mass=w,mean=a.mean(),variance=a.var(ddof=1),max_sample=a.max(),
                            contribution_ess=a.sum()**2/np.dot(a,a) if np.any(a) else 0,
                            seconds_task=time.perf_counter()-ts,seed=seed))
    return summary,raw


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    base = Path(cfg["out"])
    allstats = []
    jobs = [(int(L),sp,cfg["p"],min(int(L)//4,cfg["max_radius"]),s,n,
             cfg["seed"]+10000*int(L)+100*t+s)
            for L,n in cfg["samples_per_stratum"].items()
            for t,sp in enumerate(("X","Z")) for s in range(5)]
    with gzip.open(base/"cmi_stratified_outer.csv.gz","wt",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["L","species","p","stratum","radius","sample","count","kl"])
        with ProcessPoolExecutor(cfg["workers"]) as pool:
            for stats,raw in pool.map(sample_task,jobs):
                meta = stats[0]
                header = [meta[k] for k in ("L","species","p","stratum")]
                writer.writerows(header+list(row) for row in raw)
                allstats.extend(stats)
                print(header,round(meta["seconds_task"],2),flush=True)
    with (base/"cmi_strata.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=allstats[0])
        w.writeheader()
        w.writerows(allstats)
    with (base/"cmi_stratified.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["L","species","p","radius","n_total","estimate","standard_error",
                    "largest_single_weighted_contribution","exact_if_L4","z_score_if_L4"])
        groups = sorted({tuple(s[k] for k in ("L","species","p","radius")) for s in allstats})
        for L,sp,p,r in groups:
            vals = [s for s in allstats if (s["L"],s["species"],s["p"],s["radius"])==(L,sp,p,r)]
            est = sum(z["mass"]*z["mean"] for z in vals)
            se = np.sqrt(sum(z["mass"]**2*z["variance"]/z["n"] for z in vals))
            largest = max(z["mass"]*z["max_sample"]/z["n"] for z in vals)
            exact,zval = None,None
            if L==4:
                lat=Lattice(L)
                exact=exact_cmi(lat,sp,p,lat.edge(L//2,L//2,0),r)
                zval=(est-exact)/se
            w.writerow([L,sp,p,r,sum(z['n'] for z in vals),est,se,largest,exact,zval])


if __name__=="__main__":
    main()
