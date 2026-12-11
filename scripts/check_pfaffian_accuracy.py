"""Cross-check double-precision Pfaffian probabilities against positive strip sums."""
import csv
import sys
import json
from pathlib import Path
import time

import numpy as np

from src.dynamics import ball
from src.oracle import Lattice, ProbabilityOracle
from src.pfaffian import log_probability


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    rng = np.random.default_rng(cfg['seed'])
    # First call may compile the kernel. Timings exclude compilation.
    log_probability(2, "Z", np.zeros(8,dtype=bool), 0.2)
    with Path(cfg['output']).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow("L species p sample region representation positive_logq pf_logq abs_error seconds_pf seconds_positive status".split())
        for L in cfg['sizes']:
            lat = Lattice(L)
            for species in ('X','Z'):
                for p in cfg['rates']:
                    oracle = ProbabilityOracle(lat,p,p,cache_size=0)
                    for i in range(cfg['samples']):
                        bits = rng.random(lat.N) < p
                        mask = sum(1 << e for e,v in enumerate(bits) if v)
                        s = lat.label(species,mask)
                        rep = lat.representative(species,s)
                        gf2 = np.asarray([rep >> e & 1 for e in range(lat.N)],bool)
                        for name, region in (('full',None), ('patch',ball(lat,0,1))):
                            rates = np.full(lat.N,p)
                            if region is not None:
                                rates = np.full(lat.N,0.5)
                                rates[list(region)] = p
                            start = time.perf_counter()
                            positive = oracle.logq(species,s,region)
                            ts = time.perf_counter()-start
                            for kind, example in (('sampled',bits),('gf2',gf2)):
                                start = time.perf_counter()
                                try:
                                    pf = log_probability(L,species,example,rates)
                                    status = 'ok'
                                except ArithmeticError as exc:
                                    pf = None
                                    status = str(exc)
                                tp = time.perf_counter()-start
                                w.writerow([L,species,p,i,name,kind,positive,pf,
                                            None if pf is None else abs(positive-pf),tp,ts,status])


if __name__=="__main__":
    main()
