"""Read a fixed isolated-defect measurement from the saved stationary trajectories."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from scripts.ll_contour_witness import binomial_limits


def isolated_events(packed, L, shells=(2,3,4,5)):
    """Any defect in either species with no other same-species defect within k."""
    bits = np.unpackbits(packed,axis=-1,count=2*L*L,bitorder='little').reshape(-1,2,L,L,2)
    h, v = bits[:,:,:,:,0],bits[:,:,:,:,1]
    x = h[:,0] ^ v[:,0] ^ np.roll(h[:,0],-1,1) ^ np.roll(v[:,0],-1,2)
    z = h[:,1] ^ v[:,1] ^ np.roll(h[:,1],1,2) ^ np.roll(v[:,1],1,1)
    checks = np.stack([x,z],axis=1).astype(bool)
    alone = checks.copy()
    observations = []
    for k in range(1,max(shells)+1):
        for dy in range(-k,k+1):
            width=k-abs(dy)
            for dx in {width,-width}:
                alone &= ~np.roll(checks,(dy,dx),axis=(2,3))
        if k in shells:
            observations.append(np.any(alone,axis=(1,2,3)))
    return np.stack(observations,axis=-1).reshape(packed.shape[:-2]+(len(shells),))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',required=True,type=Path)
    parser.add_argument('--output',default='data/ll_stationary_geometry.csv',type=Path)
    args=parser.parse_args()
    counts=defaultdict(lambda:np.zeros(5,dtype=int))
    shells=(2,3,4,5)
    for path in sorted(args.raw_dir.glob('L*_r*_b*.npz')):
        match=re.fullmatch(r'L(\d+)_r(\d+)_b(\d+)\.npz',path.name)
        if not match:raise ValueError(path.name)
        L,r,_=map(int,match.groups())
        with np.load(path) as data:
            initial=isolated_events(data['initial'],L,shells)
            final=isolated_events(data['states'],L,shells)
            for j,t in enumerate(data['times']):
                for i,k in enumerate(shells):
                    a,b=initial[:,i],final[:,j,i]
                    counts[L,r,float(t),k]+=[len(a),a.sum(),b.sum(),(b & ~a).sum(),(a & ~b).sum()]
    if not counts:raise ValueError('no batches')
    with args.output.open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow('L radius time isolated_through n target_positive endpoint_positive positive negative gap se lower95 global_lower_sim95 comparisons'.split())
        for key,values in sorted(counts.items()):
            n,a,b,plus,minus=values
            gap=(plus-minus)/n
            se=np.sqrt(max(0.,((plus+minus)/n-gap**2)/(n-1)))
            bounds=[]
            for delta in (.05,.05/len(counts)):
                lp,up=binomial_limits(plus,n,delta/4)
                lm,um=binomial_limits(minus,n,delta/4)
                bounds.append(max(0.,lp-um,lm-up))
            w.writerow([*key,*values,gap,se,*bounds,len(counts)])


if __name__=='__main__':
    main()
