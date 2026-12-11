"""Upper trace-distance envelope after a pi/2 single-Y rotation, using coupled diagonal paths."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from src.oracle import Lattice
from src.coupling import y_initial,sample_y_survival,upper_confidence


def run(args):
    L,p,cfg=args
    n=cfg["samples"]
    times=cfg["times"]
    seed=cfg["seed"]+L*100000+round(1000*p)*100
    lat=Lattice(L)
    tick=perf_counter()
    start=y_initial(lat,p,0,n,seed)
    setup=perf_counter()-tick
    k0=start[2].sum()
    cells=len(cfg['rates'])*len(cfg['sizes'])*len(cfg['times'])*len(cfg['radii'])
    rows=[]
    for r in cfg["radii"]:
        s=perf_counter()
        v=sample_y_survival(lat,p,r,times,start,seed+r)
        sec=perf_counter()-s
        for t,ind in zip(times,v.T):
            k=np.count_nonzero(ind)
            def bound(alpha):
                if t==0: return upper_confidence(k0,n,alpha)/np.sqrt(2)
                return .5*(upper_confidence(k,n,alpha*.5)+np.exp(-t)*upper_confidence(k0,n,alpha*.5))
            est=(.5*(k+np.exp(-t)*k0)/n) if t else k0/n/np.sqrt(2)
            rows.append((L,p,r,t,n,k,k0,est,bound(cfg['alpha']),bound(cfg['alpha']/cells),
                         np.count_nonzero(ind&1),np.count_nonzero(ind&2),seed,seed+r,setup,sec))
        print((L,p,r),round(sec,2),np.count_nonzero(v,axis=0).tolist(),flush=True)
    return rows


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--config',default='configs/coupling_rotation.json')
    a.add_argument('--out',default='data/coupling_rotation.csv')
    opts=a.parse_args()
    cfg=json.loads(Path(opts.config).read_text())
    with ProcessPoolExecutor(cfg["workers"]) as pool,open(opts.out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow("L p radius time n unmerged_xy initial_unmerged upper_est upper_pointwise95 upper_simultaneous95 unmerged_x unmerged_z initial_seed path_seed init_seconds radius_seconds".split())
        for rows in pool.map(run,[(L,p,cfg) for L in cfg["sizes"] for p in cfg["rates"]]):
            w.writerows(rows);f.flush()


if __name__=='__main__':
    main()
