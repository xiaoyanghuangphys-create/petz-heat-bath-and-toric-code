"""Run exact full-offset and reduced single-species population experiments."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from src.dynamics import SectorModel, block_metrics, uniformize, vector_sign
from src.oracle import Lattice, table


FIELDS = ["L","px","pz","edge","channel","radius","t","D","E2","E2_pop","E2_coh",
          "D_rel","E2_rel","D_to_exact","star0_delta","far_star_delta","rotated_star_delta","Z_edge_delta"]


def observables(m,e,rho):
    L = m.lat.L
    x,y = (e//2)%L,(e//2)//L
    star = lambda x,y: sum(1 << i for i in (m.lat.edge(x,y,0),m.lat.edge(x,y,1),
                                  m.lat.edge(x-1,y,0),m.lat.edge(x,y-1,1)))
    def exp(mask_x,mask_z):
        shift,sign,phase = m.basis.string(mask_x,mask_z)
        if shift not in rho:
            return 0.
        v = rho[shift] if shift else rho[0]-m.q
        return np.real(np.sum(phase*vector_sign(m.labels,sign)*v))
    return dict(star0_delta=exp(star(x,y),0),
                far_star_delta=exp(star(x+L//2,y+L//2),0),
                rotated_star_delta=exp(star(x,y)^(1<<e),1<<e), Z_edge_delta=exp(0,1<<e))


def full(L,px,pz,edges,channels,radii,times):
    lat = Lattice(L)
    models = [SectorModel(lat,px,pz,r) for r in radii]
    for e in edges:
        for name in channels:
            rho = models[0].initial(e,name)
            mts0 = models[0].metrics(rho,e)
            shifts = [models[0].basis.pauli(e,p)[0] for p in ('I','X','Y','Z')]
            paths = zip(*(m.evolution(rho,times) for m in models))
            for t, states in zip(times,paths):
                for m, s in zip(models,states):
                    mts = m.metrics(s,e)
                    dcomp = 0
                    if m.radius is not None:
                        diff = {h:v-states[0][h] for h,v in s.items()}
                        diff[0] += m.q
                        dcomp = block_metrics(m.q, diff,m.labels,shifts)['D']
                    yield dict(L=L, px=px,pz=pz,edge=e,channel=name,
                               radius="exact" if m.radius is None else m.radius,t=t,
                               D_rel=mts['D']/mts0['D'] if mts0['D']>1e-13 else "",
                               E2_rel=mts['E2']/mts0['E2'] if mts0['E2']>1e-13 else "",
                               D_to_exact=dcomp,**mts,**observables(m,e,s))


def population(L,px,pz,edges,times):
    lat = Lattice(L)
    q = table(lat,"X",px)
    labels = np.arange(len(q))
    # Delta remains delta_X tensor q_Z since each Z conditional fixes q_Z.
    J = sparse.csr_matrix((len(q),len(q)))
    for shift in lat.columns["X"]:
        prob = q/(q+q[labels^shift])/lat.N
        J += sparse.diags(prob) + sparse.csr_matrix((prob,(labels,labels^shift)),shape=J.shape)
    for e in edges:
        d = .3*(q[labels ^ lat.columns['X'][e]] - q)
        d0, e20 = np.abs(d).sum()/2,np.sqrt(np.sum(d*d/q))
        tprev = 0
        for t in times:
            d = uniformize(J.dot,d,(t-tprev)*lat.N)
            tprev = t
            dist,err = np.abs(d).sum()/2, np.sqrt(np.sum(d*d/q))
            yield dict(L=L,px=px,pz=pz,edge=e,channel="bitflip",radius="exact",t=t,
                       D=dist,E2=err,E2_pop=err,E2_coh=0,D_rel=dist/d0 if d0>1e-13 else "",
                       E2_rel=err/e20 if e20>1e-13 else "",D_to_exact=0,star0_delta=0,
                       far_star_delta=0,rotated_star_delta=0,Z_edge_delta=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    dest = Path(config["output"])
    with dest.open('w') as file, dest.with_suffix(".timings.csv").open('w') as timing:
        writer = csv.DictWriter(file,FIELDS)
        writer.writeheader()
        ct = csv.writer(timing)
        ct.writerow(["L","px","pz","algorithm","seconds","rows"])
        for spec in config['runs']:
            for px,pz in spec['rates']:
                start = time.perf_counter()
                L,edges = spec["L"],spec["edges"]
                if spec['algorithm']=='full':
                    rows=full(L,px,pz,edges,spec['channels'],spec['radii'],spec['times'])
                else:
                    rows=population(L,px,pz,edges,spec['times'])
                count = 0
                for row in rows:
                    count += 1
                    writer.writerow(row)
                ct.writerow([L,px,pz,spec['algorithm'],time.perf_counter()-start,count])
                timing.flush()
                file.flush()


if __name__ == "__main__":
    main()
