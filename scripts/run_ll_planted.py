"""Drift upper bounds on a planted stationary-target history and reverse siblings."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from scripts.run_ll_stationary import plans, target
from scripts.scalar_drift_confidence import upper_mean
from src.ll_stationary import walk_with_log_prefix


def positive_deficit(log_density):
    return -np.expm1(min(0.,float(log_density)))


def bounded_scores(log_mass, log_psi, end_mass):
    """Unknown masses receive worst-case contributions to each upper score."""
    log_mass=np.asarray(log_mass)
    log_psi=np.asarray(log_psi)
    known=np.isfinite(log_mass)
    drift=1.
    if np.all(known) and np.isfinite(end_mass):
        drift=positive_deficit(end_mass+np.log(len(log_mass))-logsumexp(log_mass))
    min_ratio=np.inf
    if np.any(known):
        min_ratio=logsumexp(log_mass[known]+log_psi[known])-logsumexp(log_mass[known])
    if not np.all(known):
        min_ratio=min(min_ratio,np.min(log_psi[~known]))
    return drift,positive_deficit(min_ratio)


def batch(args):
    L,r,t,b,n,cfg=args
    start=perf_counter()
    p=cfg['p']
    patch=plans(L,r,p)
    exact=target(L,p)
    seed=cfg['seed']+1000000*L+10000*r+1000*t+b
    rng=np.random.default_rng(seed)
    handles=[x.ptr for x in patch]

    def mass(bits):
        try:
            value=sum(exact.logq(x,sp) for x,sp in zip(bits,('X','Z')))
            return value if np.isfinite(value) else np.nan
        except ArithmeticError:
            return np.nan

    def draw(bits, reverse):
        return walk_with_log_prefix(patch[0].keep_address,handles,L,[t],
                                   int(rng.integers(2**63)),bits,r,reverse=reverse)
    rows=[]
    for i in range(n):
        initial=(rng.random((2,2*L*L))<p).astype(np.uint8)
        s,lr,lp=draw(initial,False)
        end=s[0]
        end_mass=mass(end)
        weights=[mass(initial)+lr[0]]
        psi=[lp[0]]
        for j in range(1,max(cfg['levels'])):
            u,lr,lp=draw(end,True)
            weights.append(mass(u[0])-lr[0])
            psi.append(lp[0])
        for k in cfg['levels']:
            w=np.array(weights[:k])
            h=np.array(psi[:k])
            drift,rotation=bounded_scores(w,h,end_mass)
            rows.append([L,r,t,b,i,k,drift,rotation,int((~np.isfinite(w)).sum()),
                         int(not np.isfinite(end_mass)),int(np.isneginf(h).sum()),
                         w[0]-end_mass,h[0]])
    return rows,[L,r,t,b,n,seed,perf_counter()-start]


def summarize(stem,alpha):
    groups={}
    with open(stem+'_raw.csv') as f:
        for row in csv.DictReader(f):
            key=tuple(int(row[k]) for k in ('L','r','t','histories'))
            groups.setdefault(key,[]).append([float(row[k]) for k in
                ('drift_score','disturbance_score','unresolved_weights','unresolved_endpoint',
                 'no_core','planted_log_weight')])
    with open(stem+'_summary.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('L r t histories n drift drift_se drift_high disturbance disturbance_se '
                         'disturbance_high unknown_weights unknown_end no_core affected_plants '
                         'max_drift_imputation_effect max_disturbance_imputation_effect').split())
        for (L,r,t,k),values in sorted(groups.items()):
            d,x,miss,me,nh,planted_weight=np.asarray(values).T
            se=lambda a: a.std(ddof=1)/np.sqrt(len(a))
            failed=(miss>0)|(me>0)
            imputation=np.ones(len(d))
            ok=np.isfinite(planted_weight)
            imputation[ok]=np.exp(np.minimum(0.,np.log(k)-planted_weight[ok]))
            writer.writerow([L,r,t,k,len(d),d.mean(),se(d),upper_mean(d,alpha),
                .5*(x.mean()+np.exp(-t)),.5*se(x),.5*(upper_mean(x,alpha)+np.exp(-t)),
                int(miss.sum()),int(me.sum()),int(nh.sum()),int(failed.sum()),
                np.mean(failed*imputation),.5*np.mean((miss>0)*x)])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/ll_planted.json')
    parser.add_argument('--out',default='data/ll_planted')
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if not args.summary_only:
        jobs=[]
        for b in range((max(n for _,_,n in cfg['jobs'])+cfg['batch']-1)//cfg['batch']):
            for L,r,total in cfg['jobs']:
                for t in cfg['times']:
                    n=min(cfg['batch'],total-b*cfg['batch'])
                    if n>0: jobs.append((L,r,t,b,n,cfg))
        with open(args.out+'_raw.csv','w',newline='') as f, open(args.out+'_timings.csv','w',newline='') as g, ProcessPoolExecutor(cfg['workers']) as pool:
            out=csv.writer(f);timing=csv.writer(g)
            out.writerow('L r t batch sample histories drift_score disturbance_score unresolved_weights unresolved_endpoint no_core planted_log_weight planted_log_psi'.split())
            timing.writerow('L r t batch n seed seconds'.split())
            for done in as_completed([pool.submit(batch,x) for x in jobs]):
                rows,meta=done.result()
                out.writerows(rows);timing.writerow(meta);f.flush();g.flush()
                print(*meta,flush=True)
    summarize(args.out,cfg['alpha'])


if __name__=='__main__': main()
