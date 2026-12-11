"""Generate auxiliary-register upper and Helstrom-witness lower estimates for a Y rotation."""
import argparse
import csv
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from src.oracle import Lattice
from src.buffer_oracle import BufferOracle
from src.path_distances import one_outer


def experiment(job):
    L,r,p,n,times,k,seed=job
    t0=time.perf_counter()
    lat=Lattice(L)
    oracles=[BufferOracle(lat,s,p,r) for s in ("X","Z")]
    raw=[];summary=[]
    for j,t in enumerate(times):
        start=time.perf_counter()
        rng=np.random.default_rng(seed+j)
        d=np.empty((n,2,3,2))
        failed=0
        for i in range(n):
            try:
                result=np.asarray(one_outer(L,p,t,k,oracles,rng)).reshape(2,3,2)
                if not np.all(np.isfinite(result)): raise ArithmeticError("nonfinite score")
            except ArithmeticError:
                # This observation is unavailable. Impute the most conservative bounds
                # on the individual scores instead of conditioning on oracle success.
                failed+=1
                result=np.empty((2,3,2));result[:]=[-1.5,1.5]
            d[i]=result
        for h,inner in enumerate((2,k)):
            for m,metric in enumerate(("recovery","drift","disturbance")):
                a=d[:,h,m,:]
                mu=a.mean(axis=0);se=a.std(axis=0,ddof=1)/np.sqrt(n)
                # Scores live in [-1.5,1.5] and [0,1.5], respectively.
                # Two one-sided Hoeffding limits jointly cover the physical D at >=95%.
                rad=np.sqrt(np.log(40)/(2*n))
                summary.append([L,r,p,t,inner,metric,n,seed+j,*mu,*se,
                                max(0,mu[0]-3*rad),min(1,mu[1]+1.5*rad),failed,time.perf_counter()-start])
                raw.extend([L,r,p,t,inner,metric,i,*v] for i,v in enumerate(a))
    print(L,r,p,"seconds",round(time.perf_counter()-t0,1),"failed",sum(v[-2] for v in summary[::6]),flush=True)
    return summary,raw


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/global_paths.json")
    parser.add_argument("--out",default="data/global_paths")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    jobs=[(int(L),r,p,n,cfg['times'],cfg['histories'],cfg['seed']+int(L)*100000+r*100+1000*j)
          for L,n in cfg['sizes'].items() for r in cfg['radii'] for j,p in enumerate(cfg['rates'])]
    with open(args.out+".csv","w") as f,gzip.open(args.out+"_raw.csv.gz","wt") as g:
        sw=csv.writer(f);rw=csv.writer(g)
        sw.writerow("L radius p t histories metric n seed lower upper se_lower se_upper hoeffding_lower95 hoeffding_upper95 failed seconds_time".split())
        rw.writerow("L radius p t histories metric sample lower upper".split())
        with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
            for summary,raw in pool.map(experiment,jobs):
                sw.writerows(summary);rw.writerows(raw)
                f.flush();g.flush()


if __name__=="__main__":
    main()
