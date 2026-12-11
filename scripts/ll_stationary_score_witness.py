"""Cross-size validation of whole-label tests using buffered versus full target conditionals."""
import argparse
import csv
import gzip
import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import LinAlgWarning
from src.large_kl import AllEdgeTarget, StaticPatch
from src.observed import events, train
from src.ll_contour_decoder import canonical_representative
from scripts.ll_contour_witness import binomial_limits


FEATURES=('source','positive','negative','largest','log_abs','weak','moderate','strong')


@lru_cache(2)
def full_oracle(L):
    return AllEdgeTarget(L,.02)


@lru_cache(2)
def patches(L,r):
    return [StaticPatch(L,r,.02,species) for species in ('X','Z')]


def score(L,r,rep):
    full=full_oracle(L)
    local=patches(L,r)
    factors=np.ones(2*L*L)
    for i,species in enumerate(('X','Z')):
        physical=canonical_representative(rep[i],L,species)
        a=full.keep(physical,species)
        b=local[i].all_keeps(physical)
        if not np.all(np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)):
            raise ArithmeticError('invalid full or buffered orbit mass')
        factors*=b/a
    g=factors-1
    # The training and evaluation tori have different areas. Sums use the
    # common per-edge normalization. The maximum remains a dimensionless ratio.
    return [g.mean(),np.maximum(g,0).mean(),np.maximum(-g,0).mean(),g.max(),
            np.log1p(abs(g)).mean(),(g>1e-4).mean(),(g>.1).mean(),(g>1).mean()]


def batch(job):
    L,r,index,path=job
    start=perf_counter()
    warnings.filterwarnings("error",category=LinAlgWarning)
    out=[]
    with np.load(path) as data:
        frames=[data['initial']]
        ts=[0]
        for j,t in enumerate(data['times']):
            if t in (4,8):
                frames.append(data['states'][:,j]);ts.append(int(t))
        for t,packed in zip(ts,frames):
            vals=np.unpackbits(packed,axis=-1,count=2*L*L,bitorder='little')
            for i,rep in enumerate(vals):
                try:
                    result=score(L,r,rep)
                    if not np.all(np.isfinite(result)):
                        raise ArithmeticError('nonfinite score')
                except (FloatingPointError,ArithmeticError,np.linalg.LinAlgError,LinAlgWarning):
                    result=[np.nan]*len(FEATURES)
                out.append([L,r,index,i,t,*result])
    return out,[L,r,index,len(frames[0]),perf_counter()-start]


def summarize(stem):
    from collections import defaultdict
    values=defaultdict(list)
    with gzip.open(stem+'_scores.csv.gz','rt') as f:
        for a in csv.DictReader(f):
            values[int(a['L']),int(a['r']),int(a['t'])].append((int(a['batch']),int(a['sample']),[float(a[k]) for k in FEATURES]))
    arrays={key:np.array([s for _,_,s in sorted(vals)]) for key,vals in values.items()}
    family=36   # ideal score, score-or-unresolved, and unresolved-category readout
    witness_specs=[]
    with open(stem+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('L radius t training_L n training_n n_invalid_target n_invalid_end n_invalid_pair feature training_gap threshold at_most positive negative conservative_gap se lower95 global_lower_sim95 alarm_positive alarm_negative alarm_gap alarm_global_lower_sim95 unresolved_positive unresolved_negative unresolved_global_lower_sim95 comparisons'.split())
        for (L,r,t), final in sorted(arrays.items()):
            if t==0:continue
            train_L=40 if L==32 else 32
            train0=arrays[train_L,r,0];train1=arrays[train_L,r,t]
            valid=np.all(np.isfinite(train0)&np.isfinite(train1),axis=1)
            fit=train([train0[valid],train1[valid]],(-1.,1.),FEATURES)
            initial=arrays[L,r,0]
            valid0=np.all(np.isfinite(initial),axis=1)
            valid1=np.all(np.isfinite(final),axis=1)
            bad=(~(valid0 & valid1)).sum()
            # For a lower bound, declare any unavailable initial outcome one and
            # any unavailable final outcome zero. This bounds the ideal label test
            # regardless of how a numerical failure depends on the representative.
            e0=np.ones(len(initial),dtype=int);e1=np.zeros(len(initial),dtype=int)
            e0[valid0]=events(fit,initial[valid0]);e1[valid1]=events(fit,final[valid1]);d=e1-e0
            n=len(d);plus=int((d>0).sum());minus=int((d<0).sum())
            bounds=[]
            for delta in (.05,.05/family):
                lp,_=binomial_limits(plus,n,delta/2);_,um=binomial_limits(minus,n,delta/2)
                bounds.append(max(0.,lp-um))
            # A separate, implementable label measurement flags an ill-conditioned
            # canonical solve as its own outcome. This does not estimate the
            # numerical value of the exact source on such a label.
            alarm0=e0.copy();alarm1=e1.copy()
            alarm0[~valid0]=1;alarm1[~valid1]=1
            alarm=alarm1-alarm0
            ap=int((alarm>0).sum());am=int((alarm<0).sum())
            al,_=binomial_limits(ap,n,.05/(2*family))
            _,au=binomial_limits(am,n,.05/(2*family))
            unresolved=(~valid1).astype(int)-(~valid0).astype(int)
            fp=int((unresolved>0).sum());fm=int((unresolved<0).sum())
            fl,_=binomial_limits(fp,n,.05/(2*family));_,fu=binomial_limits(fm,n,.05/(2*family))
            gap,name,coeff,le,threshold=fit
            w.writerow([L,r,t,train_L,n,valid.sum(),(~valid0).sum(),(~valid1).sum(),bad,name,gap,threshold,int(le),plus,minus,d.mean(),d.std(ddof=1)/np.sqrt(n),*bounds,ap,am,alarm.mean(),max(0.,al-au),fp,fm,max(0.,fl-fu),family]);witness_specs.append(dict(L=L,r=r,t=t,training_L=train_L,feature=name,coeff=coeff.tolist(),at_most=bool(le),threshold=threshold))
    Path(stem+'_tests.json').write_text(json.dumps({'features':FEATURES,'witnesses':witness_specs},indent=1)+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw-dir',type=Path);ap.add_argument('--out',default='data/ll_stationary_score_witness');ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    if not args.summarize:
        if args.raw_dir is None:ap.error('--raw-dir is required to evaluate endpoints')
        jobs=[]
        for path in sorted(args.raw_dir.glob('L*_r*_b*.npz')):
            L,r,b=map(int,re.fullmatch(r'L(\d+)_r(\d+)_b(\d+)\.npz',path.name).groups())
            if r in (6,7,8):jobs.append((L,r,b,path))
        if not jobs:raise ValueError('no endpoint files')
        with gzip.open(args.out+'_scores.csv.gz','wt',newline='') as f,open(args.out+'_timings.csv','w',newline='') as tm,ProcessPoolExecutor(2) as pool:
            w=csv.writer(f);w.writerow(['L','r','batch','sample','t',*FEATURES]);clk=csv.writer(tm);clk.writerow('L r batch n seconds'.split())
            for i,(rows,meta) in enumerate(pool.map(batch,jobs)):
                w.writerows(rows);clk.writerow(meta);f.flush();tm.flush()
                if (i+1)%8==0:print(i+1,len(jobs),*meta,flush=True)
    summarize(args.out)


if __name__=='__main__':
    main()
