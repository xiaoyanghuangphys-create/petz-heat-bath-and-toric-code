"""Evaluate independent held-out witnesses on the matched coupling run."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from src.buffer_oracle import BufferOracle
from src.oracle import Lattice
from src.observed import features, feature_matrix, train, events, estimate, contrast


def read_cell(path,L,p,r,cfg):
    with np.load(path) as f:
        times,ix,iz,xu,xf,zu=[f[k] for k in ("times","initial_x","initial_z","x_ref","x_flip","z_ref")]
    lat=Lattice(L)
    # A finite-range posterior for the central edge is a bounded-basis
    # function of the full label. Its threshold is a binary POVM.
    oracle=BufferOracle(lat,"X",p,4)
    # Compare the simulated conditional to a reference on another radius.
    # At radius 4, use radius 3 as the comparison; either defines a fixed POVM.
    check=4 if r<4 else 3
    bank={(sp,k):BufferOracle(lat,sp,p,k) for sp in ("X","Z") for k in {r,check}
          if (sp,k)!=("X",4)}
    bank["X",4]=oracle
    X=lambda x:features(lat,x,"X",oracle,(bank["X",r],bank["X",check]))
    Z=lambda z:features(lat,z,"Z",None,(bank["Z",r],bank["Z",check]))
    initial,names=feature_matrix(X(ix),Z(iz))
    n=len(initial); split=int(cfg["training_fraction"]*n)
    stats=[]; simple=[]
    for j,t in enumerate(times):
        z=Z(zu[:,j])
        st,_=feature_matrix(X(xu[:,j]),z,names)
        forced,_=feature_matrix(X(xf[:,j]),z,names)
        states=[initial,st,forced]
        info=dict(L=L,p=p,r=r,t=float(t))
        for metric in ("recovery","drift","disturbance"):
            weights=contrast(metric,cfg["bitflip"])
            fitter=train([v[:split] for v in states],weights,names)
            bounds=estimate(fitter,[v[split:] for v in states],metric,cfg["bitflip"],cfg["alpha"])
            stats.append(dict(**info,metric=metric,n_train=split,n_test=n-split,
                              choice=fitter[1],train_gap=fitter[0],threshold=fitter[4],**bounds))
            for name,scale in [("both_defects",2*L*L),("X_adj_sum",2),("X_adj_both",1)]:
                # Normalized counts are [0,1]-valued tests. Their expected
                # differences also lower bound full trace distance.
                d=sum(w*v[:,names.index(name)]/scale for w,v in zip(weights,states))
                simple.append(dict(**info,metric=metric,statistic=name,n=n,mean=d.mean(),se=d.std(ddof=1)/np.sqrt(n)))
    return stats,simple


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-dir",required=True,type=Path)
    parser.add_argument("--config",default="configs/observed.json")
    parser.add_argument("--output",default="data")
    parser.add_argument("--wait",action="store_true",help="wait for concurrent raw path generation")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    todo=[(L,p,r) for L in cfg["sizes"] for p in cfg["rates"] for r in cfg["radii"]]
    if not args.wait:
        missing=[args.raw_dir/f"L{L}_p{p:g}_r{r}.npz" for L,p,r in todo if not (args.raw_dir/f"L{L}_p{p:g}_r{r}.npz").exists()]
        if missing: raise FileNotFoundError(missing[0])
    rows=[];signals=[]
    while todo:
        processed=False
        for L,p,r in list(todo):
            path=args.raw_dir/f"L{L}_p{p:g}_r{r}.npz"
            if not path.exists(): continue
            try:
                a,b=read_cell(path,L,p,r,cfg)
            except (__import__("zipfile").BadZipFile, EOFError):
                if not args.wait: raise
                continue
            rows.extend(a);signals.extend(b)
            print(L,p,r,"time 16 held-out",[(s["metric"],round(s["gap"],4),round(s["lower95"],4)) for s in a[-3:]],flush=True)
            todo.remove((L,p,r)); processed=True
            for file,data in (("observed.csv",rows),("observed_simple.csv",signals)):
                with (out/file).open("w",newline="") as f:
                    w=csv.DictWriter(f,data[0]);w.writeheader()
                    w.writerows(sorted(data,key=lambda v:(v["L"],v["p"],v["r"],v["t"],v["metric"])))
        if not processed and todo: time.sleep(2)


if __name__=="__main__":
    main()
