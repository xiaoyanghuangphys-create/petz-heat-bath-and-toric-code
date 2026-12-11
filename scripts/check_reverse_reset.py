"""Compare the bare reset-edge coherence witness to exact L=4 evolution."""
import csv

import numpy as np

from src.dynamics import vector_sign
from src.oracle import Lattice
from src.uniform_species import UniformSpeciesModel


def main():
    with open("data/sampling_reverse.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "edge_Z"]
    times = sorted({float(r["t"]) for r in rows})
    model = UniformSpeciesModel(Lattice(4), .02, .5, 0)
    h,mask,phase = model.terms["Z"]
    uniform_char, nonuniform_char = model.split(mask)
    assert uniform_char == model.characters[h]
    signs = phase * vector_sign(model.i,nonuniform_char)
    reference = {}
    for t,rho in zip(times,model.evolution(model.initial("reset"),times)):
        reference[t] = np.dot(signs,rho[h]).real
    out = []
    for r in rows:
        mean,se = float(r["mean"]),float(r["se"])
        ref = reference[float(r["t"])]
        out.append(dict(L=r["L"],n=r["n"],t=r["t"],Z=mean,se=se,
                        Z_ref_L4=ref,delta_from_L4=mean-ref))
    with open("data/reverse_check.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)


if __name__=="__main__":
    main()
