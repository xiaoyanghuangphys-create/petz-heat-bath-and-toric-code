"""Time actual batched buffered-orbit queries and compare sampled answers to global marginal Pfaffians."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import expit

from src.buffer_oracle import BufferOracle
from src.dynamics import ball
from src.oracle import Lattice
from src.pfaffian import log_probability


def main():
    rng=np.random.default_rng(98163)
    rows=[]
    count=4096
    for L in (8,12,16):
        lat=Lattice(L)
        for p in (.02,.20):
            reps=rng.random((count,lat.N))<p
            edges=rng.integers(0,lat.N,count,dtype=np.int32)
            for r in (1,2,3,4):
                for species in ("X","Z"):
                    start=perf_counter()
                    plan=BufferOracle(lat,species,p,r)
                    build=perf_counter()-start
                    start=perf_counter()
                    got=plan.keep(edges,reps)
                    elapsed=perf_counter()-start
                    error=[]
                    for i in range(4):
                        e=edges[i]; region=ball(lat,e,r)
                        rates=np.full(lat.N,.5);rates[list(region)]=p
                        b=reps[i].copy()
                        first=log_probability(L,species,b,rates)
                        b[e]^=True
                        second=log_probability(L,species,b,rates)
                        error.append(abs(got[i]-expit(first-second)))
                    rows.append((L,p,r,species,count,build,elapsed,max(error),
                                 *(v['quotient_dim'] for v in plan.info),
                                 *(v['intersection_dim'] for v in plan.info),
                                 sum(v['table_bytes'] for v in plan.info)))
    path=Path("data/buffer_oracle_benchmark.csv")
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("L p r species batch init_seconds batch_seconds max_abs_error_4_refs dim_horizontal dim_vertical shared_horizontal shared_vertical table_bytes".split())
        w.writerows(rows)


if __name__=="__main__": main()
