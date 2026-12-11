"""Local Pauli diagnostics after two independent resets or a four-body entangling rotation."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from src.dynamics import disturbance
from src.oracle import Lattice
from src.sampling import Bath, LocalChannel
from scripts.run_sampling import probes, stats


def sources(model):
    lat=model.lat
    face=(lat.edge(0,0,0),lat.edge(0,0,1),lat.edge(0,1,0),lat.edge(1,0,1))
    # Exhaust both pure-species images. A pure logical shift has no syndrome bits.
    for sp in ("X","Z"):
        for subset in itertools.chain.from_iterable(itertools.combinations(face,k) for k in range(5)):
            label=lat.label(sp,sum(1<<e for e in subset))
            assert label != 1<<(lat.m-1)
    rows=[]
    for ka,kb in itertools.product(disturbance("reset"),repeat=2):
        row=[]
        for (a,ca),(b,cb) in itertools.product(ka.items(),kb.items()):
            x=sum(1<<e for e,t in zip(face,(a,b)) if t in ("X","Y"))
            z=sum(1<<e for e,t in zip(face,(a,b)) if t in ("Z","Y"))
            row.append((ca*cb,model.basis.string(x,z)))
        rows.append(row)
    reset=LocalChannel(rows)
    angle=np.pi/4
    rotation=LocalChannel([[(np.cos(angle),model.basis.string(0,0)),
                             (-1j*np.sin(angle),model.basis.string(sum(1<<e for e in face),0))]])
    return [("adjacent_resets",reset),("plaquette_X_rotation",rotation)]


def main():
    cfg=json.loads(Path("configs/multiple_edges.json").read_text())
    lat=Lattice(cfg["L"])
    rows=[]
    for i,(px,pz) in enumerate(cfg["rates"]):
        model=Bath(lat,px,pz)
        obs=probes(model,0)
        # A neighboring face shares exactly one edge with the X string.
        near_face=lat.L-1
        obs["neighbor_B"]=(0,1<<near_face,1.)
        face=[lat.edge(0,0,0),lat.edge(0,0,1),lat.edge(0,1,0),lat.edge(1,0,1)]
        d,m,f=model.basis.string(sum(1<<e for e in face),0)
        obs["four_body_witness"]=(d,m^(1<<near_face),-1j*f)
        for j,(name,channel) in enumerate(sources(model)):
            rng=np.random.default_rng(cfg["seed"]+2*i+j)
            data=model.forward(rng,channel,cfg["n"],cfg["times"],obs)
            for t,values in zip(cfg["times"],data):
                for key,v in values.items():
                    rows.append(dict(L=lat.L,px=px,pz=pz,channel=name,t=t,metric=key,**stats(v)))
    with open("data/multiple_edges.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
