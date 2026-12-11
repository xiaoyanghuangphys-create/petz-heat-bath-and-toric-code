"""Diagonal X-label measurements of the coherent Y-rotation experiment."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from src.buffer_oracle import BufferOracle
from src.oracle import Lattice
from src.observed import features,train,contrast,estimate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-dir",type=Path,required=True)
    parser.add_argument("--output",default="data/observed_rotation.csv")
    parser.add_argument("--config",default="configs/observed.json")
    a=parser.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    rows=[]
    for L in cfg["sizes"]:
        lat=Lattice(L)
        for p in cfg["rates"]:
            oracle=BufferOracle(lat,"X",p,4)
            def make(reps):
                f=features(lat,reps,"X",oracle)
                names=sorted(f)
                return np.column_stack([f[k] for k in names]),names
            for r in cfg["radii"]:
                with np.load(a.raw_dir/f"L{L}_p{p:g}_r{r}.npz") as z:
                    target,names=make(z["initial_x"])
                    left,right,times=z["x_ref"],z["x_flip"],z["times"]
                split=int(len(target)*cfg["training_fraction"])
                for j,t in enumerate(times):
                    st=make(left[:,j])[0]
                    fx=make(right[:,j])[0]
                    states=[target,st,fx]
                    for metric in ("recovery","drift","disturbance"):
                        # X marginal of the diagonal of U_Y sigma U_Y† is a
                        # half mixture. Signed coherences cannot feed populations.
                        fit=train([v[:split] for v in states],contrast(metric,.5),names)
                        result=estimate(fit,[v[split:] for v in states],metric,.5,cfg["alpha"])
                        rows.append(dict(L=L,p=p,r=r,t=t,metric=metric,n_train=split,
                                         n_test=len(st)-split,choice=fit[1],**result))
                with open(a.output,"w",newline="") as f:
                    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
                print(L,p,r,flush=True)


if __name__=="__main__":
    main()
