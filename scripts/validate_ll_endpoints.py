"""Cross-check terminal log probabilities on actual buffered paths against full Pfaffians."""
import argparse
import csv
from pathlib import Path

import numpy as np
from src.large_kl import AllEdgeTarget
from src.pfaffian import log_probability
from src.path_distances import native


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshots',type=Path,required=True);args=ap.parse_args()
    rows=[]
    for L in (32,40):
        exact=AllEdgeTarget(L,.02)
        for r in (5,8):
            with np.load(args.snapshots/f'L{L}_r{r}_b000.npz') as f:
                states=np.unpackbits(f['states'][:3,-1],axis=-1,bitorder='little')[:,:,:2*L*L]
            for i,state in enumerate(states):
                for v,sp in zip(state,('X','Z')):
                    try: first=exact.logq(v,sp)
                    except ArithmeticError:first=np.nan
                    try: second=log_probability(L,sp,v,.02);ref='full'
                    except ArithmeticError:
                        result=np.zeros(1)
                        rc=native().precise_probability(L,int(sp=='Z'),.02,np.ascontiguousarray(v),result)
                        second=np.nan if rc else result[0];ref='double_double'
                    if np.isfinite(first) and np.isfinite(second) and abs(first-second)>1.e-6:
                        raise ArithmeticError('direct and sparse probabilities disagree')
                    rows.append([L,r,8,i,sp,ref,first,second,abs(first-second)])
    with open('data/ll_endpoint_validation.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('L radius t sample species reference sparse_logq full_logq abs_error'.split());w.writerows(rows)

if __name__=='__main__':main()
