"""Invert bounded-mean e-tests for the largest-history scalar drift brackets."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def upper_mean(x,delta):
    """Nonasymptotic, distribution-free, one-sided upper bound on E[x] in [0,1]."""
    x=np.asarray(x,dtype=float)
    if min(x)<-1e-12 or max(x)>1+1e-12:
        raise ValueError("out-of-range bounded score")
    x=np.clip(x,0,1)   # interval endpoints, including roundoff
    fractions=np.array([.1,.35,.65,.9,.99])
    target=np.log(1/delta)
    def crossing(u):
        factors=np.log1p(fractions[:,None]*(u-x[None,:])/(1-u)).sum(axis=1)
        return logsumexp(factors)-np.log(len(fractions))-target
    if crossing(1-1e-12)<0:
        return 1.
    return brentq(crossing,0.,1-1e-12)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stems",nargs="*",default=["data/scalar_drift","data/scalar_drift_refine"])
    parser.add_argument("--out",default="data/scalar_drift_confidence.csv")
    parser.add_argument("--family-size",type=int,default=None,
                        help="Number of preassigned largest-history cells (default: all input cells)")
    args=parser.parse_args()
    # Preassigned family consists of the largest k for each experiment and time.
    cases_data=[]
    for stem in args.stems:
        by_key=defaultdict(list)
        with gzip.open(stem+"_raw.csv.gz","rt") as f:
            for d in csv.DictReader(f):
                key=(int(d["L"]),float(d["p"]),int(d["radius"]),float(d["time"]))
                by_key[key,int(d["histories"])].append([float(d["lower"]),float(d["upper"])])
        cases=sorted({key for key,_ in by_key})
        for key in cases:
            k=max(k for x,k in by_key if x==key)
            a,b=np.array(by_key[key,k]).T
            cases_data.append((Path(stem).name,key,k,a,b))
    total=len(cases_data) if args.family_size is None else args.family_size
    if not cases_data or total<len(cases_data):
        parser.error("the family must contain every input cell")
    rows=[]
    for study,key,k,a,b in cases_data:
        upper=lambda alpha: upper_mean(b,alpha)
        lower=lambda alpha: max(0.,1-2*upper_mean((1-a)/2,alpha))
        rows.append([study,*key,len(a),k,a.mean(),b.mean(),lower(.025),upper(.025),
                     lower(.025/total),upper(.025/total)])
    with open(args.out,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow("study L p radius time n histories estimated_lower estimated_upper pointwise_lower95 pointwise_upper95 simultaneous_lower95 simultaneous_upper95".split())
        w.writerows(rows)


if __name__=="__main__":main()
