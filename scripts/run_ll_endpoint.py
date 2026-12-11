"""Upper-bound target drift by averaging reverse path likelihoods at a fixed target draw."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from scripts.run_ll_stationary import plans, target
from src.ll_stationary import walk, proposal_walk


def deficit(log_weights):
    """Compute the positive missing mass with stable near-zero arithmetic."""
    log_mean=logsumexp(log_weights,axis=0)-np.log(len(log_weights))
    return -np.expm1(np.minimum(log_mean,0.))


def one_batch(args):
    L,r,chunk,n,seed,cfg=args
    start=time.perf_counter();rng=np.random.default_rng(seed)
    p=cfg['p']; ts=cfg['times']; levels=cfg['inner']; k=max(levels)
    exact=target(L,p);patch=plans(L,r,p);address=patch[0].keep_address; pointers=[o.ptr for o in patch]
    def mass(rep):
        return sum(exact.logq(v,sp) for sp,v in zip(('X','Z'),rep))
    guides=None
    if 'proposal_radius' in cfg:
        guide=plans(L,cfg['proposal_radius'],p)
        guides=[o.ptr for o in guide]
    out=[];aux=[]
    for i in range(n):
        rep=(rng.random((2,2*L*L))<p).astype(np.uint8)
        try: initial=mass(rep)
        except ArithmeticError: initial=np.nan
        logs=np.full((k,len(ts)),-np.inf);missing=np.zeros(len(ts),int)
        for j in range(k):
            pathseed=int(rng.integers(2**63))
            if j==0 and cfg.get('prefix',False):
                from src.ll_stationary import walk_with_prefix
                states,ratio,signal=walk_with_prefix(address,pointers,L,ts,pathseed,rep,r)
                aux.extend([L,r,chunk,i,t,v] for t,v in zip(ts,signal))
            elif guides is not None:
                states,ratio=proposal_walk(address,guides,pointers,L,ts,pathseed,rep)
            else:
                states,ratio=walk(address,pointers,L,ts,pathseed,rep)
            for h,state in enumerate(states):
                try:
                    val=mass(state)-initial-ratio[h]
                    if not np.isfinite(val):raise ArithmeticError('unresolved likelihood')
                    logs[j,h]=val
                except ArithmeticError:
                    # Replacing an unknown nonnegative likelihood by zero can only
                    # increase the missing-mass score. The endpoint stays in the run.
                    missing[h]+=1
        for level in levels:
            out.extend([L,r,chunk,i,t,level,u,bad] for t,u,bad in zip(ts,deficit(logs[:level]),missing))
    return out,aux,[L,r,chunk,n,seed,time.perf_counter()-start]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    arg=parser.parse_args();cfg=json.loads(Path(arg.config).read_text())
    jobs=[]
    for chunk in range((max(row[2] for row in cfg['jobs'])+cfg['batch']-1)//cfg['batch']):
        for L,r,total in cfg['jobs']:
            n=min(cfg['batch'],total-chunk*cfg['batch'])
            if n>0:jobs.append((L,r,chunk,n,cfg['seed']+100000*L+r*1000+chunk,cfg))
    prefix_file=open(arg.out+'_prefix.csv','w',newline='') if cfg.get('prefix') else nullcontext(None)
    with open(arg.out+'_raw.csv','w',newline='') as data,open(arg.out+'_timings.csv','w',newline='') as clock,prefix_file as aux,ProcessPoolExecutor(cfg['workers']) as pool:
        w,c=csv.writer(data),csv.writer(clock)
        a=csv.writer(aux) if aux is not None else None
        w.writerow('L r batch sample t k deficit unresolved_at_max_k'.split());c.writerow('L r batch n seed seconds'.split())
        if a:a.writerow('L r batch sample t score'.split())
        for future in as_completed([pool.submit(one_batch,j) for j in jobs]):
            rows,obs,meta=future.result();w.writerows(rows);c.writerow(meta);data.flush();clock.flush()
            if a:
                a.writerows(obs);aux.flush()
            print(*meta,flush=True)

if __name__=='__main__':main()
