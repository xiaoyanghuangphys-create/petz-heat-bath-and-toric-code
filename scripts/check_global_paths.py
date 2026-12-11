"""Validate both history-register bounds against full exact density-matrix distances."""
import csv
import numpy as np
from src.buffer_oracle import BufferOracle
from src.dynamics import SectorModel
from src.oracle import Lattice,table
from src.path_distances import one_outer

def main():
    seed=185604
    rng=np.random.default_rng(seed)
    with open("data/global_paths_validation.csv","w") as f:
        w=csv.writer(f);w.writerow("L p r t histories n name exact lower upper lower_se upper_se seed".split())
        for L,p,t in [(2,.02,1),(2,.2,.5),(3,.2,1)]:
            r=1
            lat=Lattice(L)
            model=SectorModel(lat,p,p,r)
            K=24
            n=1200
            q={s:np.log(table(lat,s,p)) for s in ("X","Z")}
            def lookup(_,sp,b,__):
                mask=int.from_bytes(np.packbits(b,bitorder="little").tobytes(),"little")
                s=lat.label(sp,mask)
                return q[sp][[s,s^lat.columns[sp][0]]]
            stationary=model.evolve({0:model.q},t)
            rotation=model.evolve(model.initial(0,"rotation"),t)
            diff=dict(rotation);diff[0]=rotation[0]-stationary[0]+model.q
            true=[model.metrics(v,0)['D'] for v in [rotation,stationary,diff]]
            oracle=[BufferOracle(lat,s,p,r) for s in ("X","Z")]
            data=np.stack([one_outer(L,p,t,K,oracle,rng,lookup=lookup) for _ in range(n)]).reshape(n,2,3,2)
            for k,hist in enumerate((2,K)):
                for j,metric in enumerate(("recovery","drift","disturbance")):
                    a=data[:,k,j]
                    mean=a.mean(axis=0)
                    se=a.std(axis=0,ddof=1)/np.sqrt(n)
                    assert mean[0]-4*se[0] <= true[j]+1e-9 and true[j]-1e-9 <= mean[1]+4*se[1]
                    w.writerow([L,p,r,t,hist,n,metric,true[j],*mean,*se,seed])
            f.flush()

if __name__=="__main__": main()
