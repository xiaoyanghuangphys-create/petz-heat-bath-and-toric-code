"""Target-initialized dynamics on nonwrapping tori, with trajectory reversal upper bounds."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np

from src.large_kl import AllEdgeTarget, StaticPatch
from src.ll_stationary import walk, reversal_upper


@lru_cache(maxsize=2)
def target(L,p):
    return AllEdgeTarget(L,p)


@lru_cache(maxsize=1)
def plans(L,r,p):
    return [StaticPatch(L,r,p,sp) for sp in ('X','Z')]


def batch(args):
    L,r,b,n,seed,cfg,out=args
    start=time.perf_counter()
    p=cfg['p'];times=cfg['times']
    rng=np.random.default_rng(seed)
    patch=plans(L,r,p); exact=target(L,p)
    def log_mass(bits):
        return sum(exact.logq(v,sp) for v,sp in zip(bits,('X','Z')))
    scores=[];initial=[];states=[]
    for i in range(n):
        rep=(rng.random((2,2*L*L))<p).astype(np.uint8)
        path_seed=int(rng.integers(2**63))
        # Physical states are retained even if a rare global homology sum is ill-conditioned.
        end,log_transition=walk(patch[0].keep_address,[z.ptr for z in patch],L,times,path_seed,rep)
        initial.append(np.packbits(rep,axis=-1,bitorder='little'))
        states.append(np.packbits(end,axis=-1,bitorder='little'))
        try:
            start_mass=log_mass(rep)
        except ArithmeticError:
            start_mass=np.nan
        for j,t in enumerate(times):
            try:
                end_mass=log_mass(end[j]);logratio=start_mass-end_mass+log_transition[j]
                if not np.isfinite(logratio): raise ArithmeticError('nonfinite ratio')
                score=reversal_upper(start_mass,end_mass,log_transition[j])
            except ArithmeticError:
                logratio=float('nan');score=1.
            scores.append([L,r,b,i,t,logratio,score])
    np.savez_compressed(Path(out)/f'L{L}_r{r}_b{b:03d}.npz',initial=initial,states=states,times=times)
    return scores,[L,r,b,n,seed,time.perf_counter()-start]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/ll_stationary.json')
    ap.add_argument('--snapshots',required=True);ap.add_argument('--out',default='data/ll_stationary')
    args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());Path(args.snapshots).mkdir(parents=True,exist_ok=True)
    jobs=[]
    # Give all settings an initial batch, then deepen the sampling at every setting.
    for b in range((max(cfg['sizes'].values())+cfg['batch']-1)//cfg['batch']):
        for Ls,total in cfg['sizes'].items():
            L=int(Ls);n=min(cfg['batch'],total-b*cfg['batch'])
            if n<=0:continue
            for r in cfg['radii']:
                seed=cfg['seed']+L*10000+r*1000+b
                jobs.append((L,r,b,n,seed,cfg,args.snapshots))
    with open(args.out+'_raw.csv','w',newline='') as f, open(args.out+'_timings.csv','w',newline='') as log, ProcessPoolExecutor(cfg['workers']) as pool:
        writer=csv.writer(f);clock=csv.writer(log)
        writer.writerow('L r batch sample t log_forward_over_reverse upper_score'.split())
        clock.writerow('L r batch n seed seconds'.split())
        for task in as_completed([pool.submit(batch,j) for j in jobs]):
            rows,meta=task.result();writer.writerows(rows);clock.writerow(meta);f.flush();log.flush()
            print(*meta,flush=True)

if __name__=='__main__': main()
