"""All-edge stationarity defect and path-KL bounds on nonwrapping low-noise tori."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import logit
from src.cmi import binary_kl
from src.large_kl import AllEdgeTarget, StaticPatch
from scripts.scalar_drift_confidence import upper_mean

FIELDS = "L radius p seed sample kl positive negative".split()


@lru_cache(2)
def plans(L,p,radii):
    return AllEdgeTarget(L,p), [[StaticPatch(L,r,p,s) for s in ('X','Z')] for r in radii]


def job(params):
    L,p,radii,n,seed=params
    start=time.perf_counter()
    full,local=plans(L,p,radii)
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        reps=rng.random((2,2*L*L))<p
        true=np.stack([full.keep(rep,s) for rep,s in zip(reps,('X','Z'))])
        true_log=logit(true)
        for rr,oracles in zip(radii,local):
            small=np.stack([o.all_keeps(rep) for o,rep in zip(oracles,reps)])
            information=binary_kl(true_log,logit(small)).sum(axis=0).mean()
            # Global generator action divided by stationary target mass at this label.
            defect=np.sum(np.prod(small/true,axis=0)-1.)
            rows.append((L,rr,p,seed,i,information,max(defect,0.),max(-defect,0.)))
    return params,rows,time.perf_counter()-start


def summarize(raw,out,config):
    groups=defaultdict(list)
    with gzip.open(raw,'rt') as f:
        for a in csv.DictReader(f):
            groups[int(a['L']),int(a['radius'])].append([float(a[s]) for s in ('kl','positive','negative')])
    keys={(L,r):n for L,rs,n in config['jobs'] for r in rs}
    p=config['p']
    if set(keys)!=set(groups):
        raise ValueError("missing configured cells")
    with open(out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow("L radius p time n kl kl_se positive_speed positive_se negative_speed negative_se absolute_speed absolute_se kl_effective_samples speed_effective_samples positive_effective_samples negative_effective_samples drift_negative_plugin drift_negative_normal95_upper drift_speed_plugin drift_pinsker_plugin speed_normal95_upper kl_normal95_upper drift_finite_sim95_upper".split())
        for L,r in sorted(groups):
            a=np.array(groups[L,r])
            if len(a)!=keys[L,r]:raise ValueError("incomplete outer samples")
            N=2*L*L
            kl,pos,neg=a.T
            ab=(pos+neg)/2
            ess=lambda x: x.sum()**2/np.dot(x,x) if np.dot(x,x)>0 else len(x)
            se=lambda x:x.std(ddof=1)/np.sqrt(len(x))
            # Both means upper bound the drift through the path and speed identities.
            # Allocate exact bounded-mean error over both estimators and all cells.
            delta=.05/(2*len(keys))
            K=2*(1-2*p)*np.log((1-p)/p)
            kl_upper=K*upper_mean(kl/K,delta)
            speed_upper=N*upper_mean(neg/N,delta)
            for t in config['times']:
                pins=lambda x:min(1.,np.sqrt(t*N*x/2))
                fast=lambda x:min(1.,t*x)
                w.writerow([L,r,p,t,len(kl),kl.mean(),se(kl),pos.mean(),se(pos),neg.mean(),
                            se(neg),ab.mean(),se(ab),ess(kl),ess(ab),ess(pos),ess(neg),fast(neg.mean()),fast(neg.mean()+1.645*se(neg)),fast(ab.mean()),pins(kl.mean()),
                            fast(ab.mean()+1.645*se(ab)),pins(kl.mean()+1.645*se(kl)),
                            min(fast(speed_upper),pins(kl_upper))])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='configs/large_kl.json')
    ap.add_argument('--stem',default='data/large_kl')
    ap.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    raw=args.stem+'_outer.csv.gz'
    if not args.summarize:
        jobs=[]
        for L,radii,n in cfg['jobs']:
            for i in range(0,n,cfg['shard']):
                seed=cfg['seed']+100000*L+i
                jobs.append((L,cfg['p'],tuple(radii),min(cfg['shard'],n-i),seed))
        with ProcessPoolExecutor(cfg['workers']) as pool,gzip.open(raw,'wt',newline='') as f,open(args.stem+'_timings.csv','w',newline='') as meta:
            w,m=csv.writer(f),csv.writer(meta)
            w.writerow(FIELDS)
            m.writerow('L seed n seconds'.split())
            for future in as_completed([pool.submit(job,j) for j in jobs]):
                params,rows,seconds=future.result()
                L,p,rs,n,seed=params
                w.writerows(rows); f.flush()
                m.writerow([L,seed,n,seconds]);meta.flush()
                print(L,seed,'elapsed',round(seconds,1),flush=True)
    summarize(raw,args.stem+'_bounds.csv',cfg)


if __name__=='__main__':main()
