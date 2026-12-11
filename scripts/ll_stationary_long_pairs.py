"""Fixed endpoint tests for the longest paired syndrome defects in an optimal correction."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from src.ll_contour_decoder import measure
from scripts.ll_contour_witness import binomial_limits


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw-dir',type=Path);ap.add_argument('--summarize',action='store_true')
    ap.add_argument('--out',default='data/ll_stationary_long_pairs.csv');a=ap.parse_args()
    cases=defaultdict(lambda:np.zeros(5,dtype=int))
    if a.summarize:
        with open(a.out) as f:
            for row in csv.DictReader(f):
                key=tuple(int(row[k]) for k in ('L','radius','t','minimum_pair_length'))
                cases[key]=np.array([int(row[k]) for k in ('n','target_positive','endpoint_positive','positive','negative')])
    elif a.raw_dir is None:
        ap.error('--raw-dir is required to evaluate endpoints')
    for file in ([] if a.summarize else sorted(a.raw_dir.glob('L*_r*_b*.npz'))):
        L,r,b=map(int,re.fullmatch(r'L(\d+)_r(\d+)_b(\d+)\.npz',file.name).groups())
        with np.load(file) as z:
            idx=[j for j,t in enumerate(z['times']) if t in (4,8)]
            raw=np.concatenate([z['initial'][:,None],z['states'][:,idx]],axis=1)
            summary=measure(raw,L,details=True)
            logical=summary[:,:,:,0].any(axis=2)
            longest=summary[:,:,:,2].max(axis=2)
            for k in (3,4,5,6,7,8):
                event=logical|(longest>=k)
                for j,h in enumerate(idx,1):
                    x,y=event[:,0],event[:,j]
                    cases[L,r,int(z['times'][h]),k]+=[len(x),x.sum(),y.sum(),(y&~x).sum(),(x&~y).sum()]
    # Each size/radius draws independent target starts. Use each once when
    # pooling the common initial probability for the same L and threshold.
    earliest=min(key[2] for key in cases)
    pooled=defaultdict(lambda:np.zeros(2,dtype=int))
    for (L,r,t,k),(n,initial,end,plus,minus) in cases.items():
        if t==earliest:pooled[L,k]+=[n,initial]
    statements=3*len(cases)+len(pooled)
    tail=.05/statements
    with open(a.out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow('L radius t minimum_pair_length n target_positive endpoint_positive positive negative gap se pooled_n pooled_target_positive paired_lower_sim95 marginal_lower_sim95 global_lower_sim95 comparisons one_sided_limits'.split())
        for key,values in sorted(cases.items()):
            L,r,t,k=key
            n,initial,end,plus,minus=values
            mean=(plus-minus)/n
            lo,_=binomial_limits(plus,n,tail);_,hi=binomial_limits(minus,n,tail)
            pool_n,pool_initial=pooled[L,k]
            el,_=binomial_limits(end,n,tail);_,ih=binomial_limits(pool_initial,pool_n,tail)
            a1=max(0.,lo-hi);a2=max(0.,el-ih)
            w.writerow([*key,*values,mean,np.sqrt(((plus+minus)/n-mean**2)/(n-1)),pool_n,pool_initial,a1,a2,max(a1,a2),len(cases),statements])



if __name__=='__main__':main()
