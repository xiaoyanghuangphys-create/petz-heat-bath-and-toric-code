"""Independent higher-count HH evaluation of previously fitted binary drift measurements."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import csv
import json
import time

import numpy as np
from src.buffer_oracle import BufferOracle
from src.coupling import sample
from src.observed import features,feature_matrix,train,events,lower_paired
from src.oracle import Lattice


def confirm(job):
    cfg,base,L,r=job
    start=time.perf_counter()
    p,t=cfg["p"],cfg["t"]
    times=[t]
    lat=Lattice(L); chk=4 if r<4 else 3
    bank={(sp,k):BufferOracle(lat,sp,p,k) for sp in ("X","Z") for k in {4,r,chk}}
    def matrix(x,z):
        X=features(lat,x,"X",bank["X",4],(bank["X",r],bank["X",chk]))
        Z=features(lat,z,"Z",None,(bank["Z",r],bank["Z",chk]))
        return feature_matrix(X,Z)
    # Fit on the *same original* rows, features, weights and operators.
    nt=cfg["training_rows"]
    with np.load(Path(base)/f"L{L}_p{p:g}_r{r}.npz") as old:
        tpos=list(old["times"]).index(t)
        a,names=matrix(old["initial_x"][:nt],old["initial_z"][:nt])
        b,_=matrix(old["x_ref"][:nt,tpos],old["z_ref"][:nt,tpos])
    fitted=train((a,b),( -1.,1.),names)
    spec=dict(L=L,p=p,r=r,t=t,name=fitted[1],coefficients=fitted[2].tolist(),features=names,
              le=fitted[3],threshold=fitted[4],train_gap=fitted[0])
    # Each replication is stationary-input only. The two species share the edge
    # clock and extra forced branch starts identical. No burn-in or importance weights.
    seed=cfg["seed"]+100*L+r
    streams=np.random.SeedSequence(seed).spawn(cfg["n"]//512)
    changes=[]
    for stream in streams:
        aseed,bseed=stream.spawn(2)
        rng=np.random.default_rng(aseed)
        src=(rng.random((512,lat.N))<p).astype(np.uint8)
        anc=(rng.random((512,lat.N))<p).astype(np.uint8)
        states=sample(lat,p,r,512,times,bseed.generate_state(1)[0],plans=(bank["X",r],bank["Z",r]),
                      initial=(src,anc,np.zeros(512,np.uint8)))
        target,_=matrix(states["initial_x"],states["initial_z"])
        st,_=matrix(states["x_ref"][:,0],states["z_ref"][:,0])
        changes.append(events(fitted,st)-events(fitted,target))
    d=np.concatenate(changes)
    assert len(d)==cfg["n"]
    result=dict(L=L,p=p,r=r,t=t,n=len(d),seed=seed,choice=fitted[1],threshold=fitted[4],
                train_gap=fitted[0],gap=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)),
                positive=int((d>0).sum()),negative=int((d<0).sum()),
                lower95=lower_paired([d],[1.],cfg["alpha"]),
                lower_simultaneous=lower_paired([d],[1.],cfg["alpha"]/(len(cfg["sizes"])*len(cfg["radii"]))),
                seconds=time.perf_counter()-start)
    return result,spec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-dir",required=True)
    parser.add_argument("--config",default="configs/observed_confirm.json")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    jobs=[(cfg,args.raw_dir,L,r) for r in cfg["radii"] for L in cfg["sizes"]]
    rows=[];specs=[]
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for f in as_completed([pool.submit(confirm,j) for j in jobs]):
            row,sp=f.result()
            print(row,flush=True)
            rows.append(row);specs.append(sp)
            with open("data/observed_confirm.csv","w",newline="") as out:
                w=csv.DictWriter(out,rows[0]);w.writeheader()
                w.writerows(sorted(rows,key=lambda d:(d["L"],d["r"])))
            Path("data/observed_confirm_witnesses.json").write_text(json.dumps(sorted(specs,key=lambda d:(d["L"],d["r"])),indent=1)+"\n")


if __name__=="__main__":
    main()
