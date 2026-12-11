"""Numerical small-system cross-check for all saved L=2 Monte Carlo points."""
import csv
from functools import lru_cache

import numpy as np

from scripts.run_sampling import probes
from src.dynamics import SectorModel
from src.oracle import Lattice
from src.sampling import Bath, parity


def main():
    with open("data/sampling.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["L"] == "2"]

    @lru_cache(None)
    def models(px,pz,r):
        lat = Lattice(2)
        m = SectorModel(lat,px,pz,r)
        return m, probes(Bath(lat,px,pz,r),0)

    @lru_cache(None)
    def truth(px,pz,r,ch,t):
        model, obs = models(px,pz,r)
        rho = model.evolve(model.initial(0,ch),t)
        result = {}
        for name,(h,mask,phase) in obs.items():
            result[name] = (rho.get(h,0)*phase*parity(model.labels & mask)).sum().real
        d = model.metrics(rho,0)
        result.update(E2_squared=d["E2"]**2, population_squared=d["E2_pop"]**2,
                      coherence_squared=d["E2_coh"]**2)
        return result

    output = []
    for r in rows:
        radius = None if r["radius"] == "exact" else int(r["radius"])
        true = truth(float(r["px"]),float(r["pz"]),radius,r["channel"],float(r["t"]))[r["metric"]]
        mean,se = float(r["mean"]),float(r["se"])
        output.append(dict(**{k:r[k] for k in ("radius","channel","t","metric","mean","se","n")},
                           reference=true,pull=(mean-true)/se if se>1e-12 else ""))
    with open("data/sampling_validation.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    informative = [abs(r["pull"]) for r in output if r["pull"] != ""]
    print(f"{len(output)} measurements, {len(informative)} nondegenerate, max |pull| {max(informative):.3g}, "
          f"{sum(v>1.96 for v in informative)} outside nominal 95% interval")


if __name__ == "__main__":
    main()
