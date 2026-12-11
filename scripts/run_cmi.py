"""Execute exact small-size sums and paired-radius, independent-disorder CMI estimates."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from src.cmi import binary_kl, exact_cmi, patch_log_ratio
from src.oracle import Lattice
from src.pfaffian import log_probability


def run(job):
    L, n, p, species, seed, cap = job
    start=time.perf_counter()
    lat=Lattice(L)
    edge=lat.edge(L//2,L//2,0)
    radii=list(range(1,min(L//4,cap)+1))
    if n==0:
        out = []
        for r in range(1,min(cap,L)+1):
            value = exact_cmi(lat,species,p,edge,r)
            out.append((L,p,species,r,0,0,value,0.,value,value,"","",time.perf_counter()-start))
        return out, []
    rng=np.random.default_rng(seed)
    rows=[]
    for begin in range(0,n,16):
        b=rng.random((min(16,n-begin),lat.N))<p
        loga=np.empty(len(b))
        for i,v in enumerate(b):
            alt=v.copy()
            alt[edge]^=True
            loga[i]=log_probability(L,species,v,p)-log_probability(L,species,alt,p)
        for r in radii:
            est=patch_log_ratio(lat,species,p,b,edge,r)
            kl=binary_kl(loga,est)
            rows.extend((L,p,species,r,seed,begin+i,a,F,G) for i,(a,F,G) in enumerate(zip(kl,loga,est)))
    out=[]
    for r in radii:
        a=np.array([row[6] for row in rows if row[3]==r])
        rngboot=np.random.default_rng(seed+r)
        bs=a[rngboot.integers(0,n,(2000,n))].mean(axis=1)
        lo,hi=np.quantile(bs,[.025,.975])
        eff=(a.sum()/np.linalg.norm(a))**2 if np.any(a) else 0.
        out.append((L,p,species,r,seed,n,np.mean(a),a.std(ddof=1)/np.sqrt(n),lo,hi,eff,a.max(),
                    time.perf_counter()-start))
    return out,rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/cmi.json")
    parser.add_argument("--out",default="data")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    sizes={**{L:0 for L in cfg["exact_sizes"]},**{int(k):v for k,v in cfg["samples"].items()}}
    jobs=[(L,n,p,s,cfg["seed"]+100000*L+100*i+j,cfg["max_radius"])
          for L,n in sizes.items() for i,p in enumerate(cfg["rates"]) for j,s in enumerate(("X","Z"))]
    with (out/"cmi.csv").open("w") as f,(out/"cmi_outer.csv").open("w") as raw:
        w=csv.writer(f); wraw=csv.writer(raw)
        w.writerow("L p species radius seed n mean se bootstrap_lo bootstrap_hi contribution_ess max_sample seconds_per_job".split())
        wraw.writerow("L p species radius seed sample kl log_odds_exact log_odds_buffered".split())
        with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
            for summary,rows in pool.map(run,jobs):
                w.writerows(summary)
                wraw.writerows(rows)
                f.flush()
                raw.flush()
                print(summary[0][:6],round(summary[-1][-1],2),flush=True)


if __name__=="__main__":
    main()
