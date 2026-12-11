"""Correlated finite-window fits for the LL radius profiles."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    groups=defaultdict(list)
    with gzip.open('data/cmi_stratified_outer.csv.gz','rt') as raw:
        for row in csv.DictReader(raw):
            key=int(row['L']),row['species'],int(row['stratum'])
            groups[key].append((int(row['sample']),int(row['radius']),float(row['kl'])))
    strata=list(csv.DictReader(Path('data/cmi_strata.csv').open()))
    with Path('data/cmi_stratified_fits.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['L','r_min','r_max','family','amplitude','slope_parameter','slope_se',
                    'length_if_exp','length_se_if_exp','quadratic_residual','dof'])
        for L in (16,24):
            nrad=L//4
            total=np.zeros(nrad)
            cov=np.zeros((nrad,nrad))
            for (ell,sp,k),samples in groups.items():
                if ell!=L: continue
                n=len(samples)//nrad
                a=np.zeros((n,nrad))
                for i,r,x in samples: a[i,r-1]=x
                mass=next(float(z['mass']) for z in strata if int(z['L'])==L
                          and z['species']==sp and int(z['stratum'])==k)
                total+=mass*a.mean(axis=0)
                cov+=mass**2*np.cov(a.T)/n
            cov/=np.outer(total,total)
            for lo,hi in [(1,3),(1,4),(2,4)]:
                radii=np.arange(lo,hi+1)
                idx=radii-1
                y=np.log(total[idx])
                c=cov[np.ix_(idx,idx)]
                for name,t in [('exponential',radii),('power',np.log(radii))]:
                    X=np.column_stack([np.ones(hi-lo+1),-t])
                    cm=np.linalg.inv(X.T@np.linalg.solve(c,X))
                    par=cm@X.T@np.linalg.solve(c,y)
                    d=y-X@par
                    se=np.sqrt(cm[1,1])
                    xi=1/par[1] if name=='exponential' else None
                    w.writerow([L,lo,hi,name,np.exp(par[0]),par[1],se,xi,
                                se*xi**2 if xi is not None else None,d@np.linalg.solve(c,d),len(idx)-2])


if __name__=='__main__':
    main()
