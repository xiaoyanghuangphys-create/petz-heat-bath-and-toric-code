"""Exact one-species marginals of the full buffered population process."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from src.dynamics import ball, disturbance, uniformize
from src.oracle import Lattice, table


def flip_probability(channel, species):
    # Distinct single-edge Paulis have distinct label shifts, so only
    # absolute coefficient squares enter the post-channel diagonal.
    return sum(abs(a)**2 for k in disturbance(channel) for p,a in k.items()
               if p in (species,"Y"))


def measure(lat, species, p, r, times, edges, channels):
    q = table(lat,species,p)
    i = np.arange(len(q))
    J = sparse.csr_matrix((len(q),len(q)))
    for e,shift in enumerate(lat.columns[species]):
        qt = table(lat,species,p,ball(lat,e,r))
        cond = qt/(qt+qt[i ^ shift])/lat.N
        J += sparse.diags(cond) + sparse.csr_matrix((cond,(i,i ^ shift)),shape=J.shape)
    v = np.column_stack([q]+[q[i ^ lat.columns[species][e]]-q for e in edges])
    prev = 0
    for t in times:
        v = uniformize(J.dot,v,(t-prev)*lat.N)
        prev = t
        for j,e in enumerate(edges,1):
            for channel in channels:
                delta = (v[:,0]-q) + flip_probability(channel,species)*v[:,j]
                yield (species,p,r,t,e,channel), float(np.abs(delta).sum()/2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    cfg = json.loads(Path(parser.parse_args().config).read_text())
    rows = {}
    lat = Lattice(cfg['L'])
    output = Path(cfg['output'])
    with output.with_suffix('.timings.csv').open('w') as times:
        writer=csv.writer(times)
        writer.writerow(['species','p','r','seconds'])
        for r in cfg['radii']:
            for i,species in enumerate(('X','Z')):
                for p in sorted(set(pair[i] for pair in cfg['rates'])):
                    ts=time.perf_counter()
                    rows.update(measure(lat,species,p,r,cfg['times'],cfg['edges'],cfg['channels']))
                    writer.writerow((species,p,r,time.perf_counter()-ts))
                    times.flush()
    with output.open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['L','px','pz','radius','t','edge','channel','D_X','D_Z','D_lower_bound'])
        for px,pz in cfg['rates']:
            for r in cfg['radii']:
                for t in cfg['times']:
                    for e in cfg['edges']:
                        for ch in cfg['channels']:
                            k=r,t,e,ch
                            dx,dz=rows[('X',px)+k],rows[('Z',pz)+k]
                            writer.writerow([lat.L,px,pz,*k,dx,dz,max(dx,dz)])


if __name__=='__main__':
    main()
