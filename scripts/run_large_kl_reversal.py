"""Independent forward/time-reversed path laws for the r=8 stationary-input study."""
import argparse
import csv
import gzip
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
from src.large_kl import AllEdgeTarget,StaticPatch
from src.ll_stationary import walk
from scripts.scalar_drift_confidence import upper_mean


@lru_cache(2)
def models(L,r,p):
    return AllEdgeTarget(L,p),[StaticPatch(L,r,p,s) for s in ('X','Z')]


def run_job(params):
    L,r,p,times,n,seed,source=params
    target,plans=models(L,r,p)
    rng=np.random.default_rng(seed)
    results=[]
    def logq(reps):
        return sum(target.logq(b,s) for b,s in zip(reps,('X','Z')))
    start=time.perf_counter()
    for i in range(n):
        initial=(rng.random((2,2*L*L))<p).astype(np.uint8)
        path_seed=int(rng.integers(2**63))
        end,works=walk(plans[0].keep_address,[z.ptr for z in plans],L,times,path_seed,initial)
        try:
            q0=logq(initial)
        except ArithmeticError:
            q0=float('nan')
        for t,b,work in zip(times,end,works):
            try:
                qe=logq(b)
            except ArithmeticError:
                qe=float('nan')
            # A sample from R is a fresh forward sample with its whole record reversed.
            # Both forms use a common coordinate orientation for log(P/R).
            generated=q0-qe+work
            z=generated if source=="forward" else -generated
            failed=not np.isfinite(z)
            # Both scores are bounded by one. The sentinel gives a conservative
            # upper even if arithmetic failures concentrate on rare costly paths.
            sym=1. if failed else np.tanh(abs(z)/2)
            directional=1. if failed else -np.expm1(-max(0.,generated))
            results.append([L,r,p,t,source,seed,i,path_seed,q0,qe,work,z,sym,directional,int(failed)])
    return results,time.perf_counter()-start


def summarize(cfg,stem):
    groups=defaultdict(lambda:defaultdict(list))
    with gzip.open(stem+'_outer.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            groups[int(row["L"]),int(row["t"])][row["source"]].append(
                [float(row[k]) for k in ("sym","directional","logPoverR","failed")])
    expected={(L,t) for L in cfg['sizes'] for t in cfg['times']}
    if set(groups)!=expected:raise ValueError("incomplete grid")
    delta=.05/len(groups)
    with open(stem+'.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('L p radius t total_n sym_mean sym_se sym_upper_sim95 sym_ess sym_max forward_sym reverse_sym forward_directional reverse_directional forward_resolved_logPoverR reverse_resolved_logPoverR unresolved'.split())
        for (L,t),d in sorted(groups.items()):
            assert len(d['forward'])==len(d['reverse'])==cfg['samples']//2
            forward,reverse=(np.asarray(d[s]) for s in ('forward','reverse'))
            scores=np.r_[forward[:,0],reverse[:,0]]
            # Identical score laws by reversal symmetry. Each stream has iid endpoints.
            writer.writerow([L,cfg['p'],cfg['radius'],t,len(scores),scores.mean(),
                             scores.std(ddof=1)/np.sqrt(len(scores)),upper_mean(scores,delta),
                             scores.sum()**2/np.dot(scores,scores),scores.max(),
                             forward[:,0].mean(),reverse[:,0].mean(),forward[:,1].mean(),
                             reverse[:,1].mean(),np.nanmean(forward[:,2]),np.nanmean(reverse[:,2]),int(forward[:,3].sum()+reverse[:,3].sum())])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/large_kl_reversal.json')
    parser.add_argument('--stem',default='data/large_kl_reversal')
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    if not args.summarize:
        jobs=[]
        for start in range(0,cfg['samples']//2,cfg['shard']):
            for L in cfg['sizes']:
                for j,source in enumerate(('forward','reverse')):
                    n=min(cfg['shard'],cfg['samples']//2-start)
                    seed=cfg['seed']+L*100000+2*start+j
                    jobs.append((L,cfg['radius'],cfg['p'],cfg['times'],n,seed,source))
        with ProcessPoolExecutor(cfg['workers']) as pool,gzip.open(args.stem+'_outer.csv.gz','wt',newline='') as raw:
            writer=csv.writer(raw)
            writer.writerow("L radius p t source seed sample path_seed initial_logq final_logq forward_reverse_work logPoverR sym directional failed".split())
            for future in as_completed([pool.submit(run_job,params) for params in jobs]):
                records,seconds=future.result()
                writer.writerows(records);raw.flush()
                print(records[0][0:6], round(seconds,2),flush=True)
    summarize(cfg,args.stem)


if __name__=="__main__":main()
